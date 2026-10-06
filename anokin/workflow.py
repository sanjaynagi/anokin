"""AnoKin — ginkgo workflow for close-kin mark-recapture analysis."""

import ginkgo
from ginkgo import fig, file, flow, notebook, table, task

cfg = ginkgo.config("ginkgo.toml")

# ---------------------------------------------------------------------------
# Tasks — each wraps a notebook and declares its file outputs
# ---------------------------------------------------------------------------


@task("notebook")
def genomic_qc(*, snp_2: file, snp_3: file, metadata: file):
    return notebook(
        path="notebooks/02_genomic_qc.ipynb",
        output="data/geno_filtered.csv",
    )


@task("notebook")
def exploratory_analysis(*, geno_filtered: file, metadata: file):
    return notebook(
        path="notebooks/03_exploratory_analysis.ipynb",
        output=[
            fig("results/fig_pca.png", name="pca"),
            fig("results/fig_ibs.png", name="ibs"),
            fig("results/fig_spatial.png", name="spatial"),
        ],
    )


@task("notebook")
def dropout_filtering(
    *, geno_filtered: file, snp_2: file, snp_3: file, metadata: file
):
    return notebook(
        path="notebooks/04_dropout_filtering.ipynb",
        output="data/geno_dropout_filtered.csv",
    )


@task("notebook")
def kinship_inference(*, geno_dropout_filtered: file, metadata: file):
    return notebook(
        path="notebooks/05_kinship_inference.ipynb",
        output="data/kin_pairs.csv",
    )


@task("notebook")
def spatial_kinship(*, kin_pairs: file, metadata: file):
    return notebook(
        path="notebooks/06_spatial_kinship.ipynb",
        output=fig("results/fig_kin_spatial.png", name="kin_spatial"),
    )


@task("notebook")
def ckmr_estimation(*, kin_pairs: file, metadata: file):
    return notebook(
        path="notebooks/07_ckmr_estimation.ipynb",
        output=[
            table("results/ckmr_estimates.csv", name="ckmr_estimates"),
            fig("results/fig_ckmr_estimate.png", name="ckmr_estimate"),
        ],
    )


@task("notebook")
def halfsib_analysis(*, kin_pairs: file, geno_dropout_filtered: file, metadata: file):
    return notebook(
        path="notebooks/08_halfsib_analysis.ipynb",
        output=[
            table("results/halfsib_analysis.csv", name="halfsib_analysis"),
            fig("results/fig_halfsib_spatial.png", name="halfsib_spatial"),
            fig("results/fig_halfsib_mixture.png", name="halfsib_mixture"),
            fig("results/fig_halfsib_networks.png", name="halfsib_networks"),
            fig("results/fig_halfsib_ckmr.png", name="halfsib_ckmr"),
        ],
    )


# ---------------------------------------------------------------------------
# Flow — wires the DAG
# ---------------------------------------------------------------------------


@flow
def main():
    # Input files
    snp_2 = cfg["data"]["snp_2"]
    snp_3 = cfg["data"]["snp_3"]
    metadata = cfg["data"]["metadata"]

    # Phase 1: QC & exploration
    qc = genomic_qc(snp_2=snp_2, snp_3=snp_3, metadata=metadata)
    explore = exploratory_analysis(geno_filtered=qc, metadata=metadata)

    # Phase 2: Kinship & CKMR
    dropout = dropout_filtering(
        geno_filtered=qc,
        snp_2=snp_2,
        snp_3=snp_3,
        metadata=metadata,
    )
    kinship = kinship_inference(geno_dropout_filtered=dropout, metadata=metadata)
    spatial = spatial_kinship(kin_pairs=kinship, metadata=metadata)
    ckmr = ckmr_estimation(kin_pairs=kinship, metadata=metadata)
    halfsib = halfsib_analysis(kin_pairs=kinship, geno_dropout_filtered=dropout, metadata=metadata)

    return [explore, spatial, ckmr, halfsib]
