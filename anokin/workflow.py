"""AnoKin — ginkgo workflow for close-kin mark-recapture analysis."""

import ginkgo
from ginkgo import asset, fig, file, flow, notebook, table, task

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


@task("notebook")
def malariagen_integration(
    *, af1_files: list[file], published: list[file], geno_filtered: file, metadata: file
):
    """Af1 integration. ``af1_files`` are produced off-site by scripts/prep_af1_reference.py."""
    return notebook(
        path="notebooks/09_malariagen_integration.ipynb",
        output=[
            table("results/af1_locus_intersection_summary.csv", name="af1_locus_summary"),
            table("results/af1_diversity_fst.csv", name="af1_diversity_fst"),
            table("results/af1_fst_baseline.csv", name="af1_fst_baseline"),
            table("results/af1_species_check.csv", name="af1_species_check"),
            table("results/af1_local_pca.csv", name="af1_local_pca"),
            table("results/af1_inversion_candidates.csv", name="af1_inversion_candidates"),
            table("results/af1_inversion_karyotype_groups.csv", name="af1_inversion_karyotypes"),
            fig("results/fig_af1_pca.png", name="af1_pca"),
            fig("results/fig_af1_diversity.png", name="af1_diversity"),
            table("results/af1_published_cohort_assignment.csv", name="af1_published_cohorts"),
            table("results/af1_inversion_vs_published.csv", name="af1_inversion_vs_published"),
            table("results/af1_published_karyotype_concordance.csv", name="af1_karyotype_concordance"),
            table("results/af1_anokin_predicted_karyotypes.csv", name="af1_anokin_karyotypes"),
            fig("results/fig_af1_local_pca.png", name="af1_local_pca_fig"),
            fig("results/fig_af1_published_clusters.png", name="af1_published_clusters"),
        ],
    )


@task("notebook")
def kenyan_wgs_kinship(
    *, siaya_files: list[file], geno_dropout_filtered: file, af1_site_intersection: file
):
    """Kinship in Af1 Siaya WGS (outputs are plain file assets so downstream notebook tasks can take them as paths and be ordered after this one). ``siaya_files`` come from scripts/prep_af1_siaya_wgs.py (hyperion)."""
    return notebook(
        path="notebooks/10_kenyan_wgs_kinship.ipynb",
        output=[
            asset("results/wgs_kinship_summary.csv", name="wgs_kinship_summary"),
            asset("results/wgs_kin_pairs.csv", name="wgs_kin_pairs"),
            asset("results/wgs_kin_bands.csv", name="wgs_kin_bands"),
            asset("results/wgs_detection_at_dart_density.csv", name="wgs_detection"),
            asset("results/wgs_inversion_bias.csv", name="wgs_inversion_bias"),
            asset("results/anokin_kinship_scale_diagnostic.csv", name="anokin_kinship_scale"),
            asset("results/fig_wgs_kinship.png", name="wgs_kinship"),
            asset("results/fig_wgs_kin_pairs.png", name="wgs_kin_pairs_fig"),
        ],
    )


@task("notebook")
def dropout_correction_validation(
    *, siaya_files: list[file], af1_site_intersection: file, geno_dropout_filtered: file, kin_pairs: file
):
    """Simulate allelic dropout on Siaya WGS (known kinship) and validate kinship estimators."""
    return notebook(
        path="notebooks/10b_dropout_correction_validation.ipynb",
        output=[
            table("results/dropout_sim_realism.csv", name="dropout_sim_realism"),
            table("results/dropout_sim_dense_summary.csv", name="dropout_sim_dense"),
            table("results/dropout_sim_sparse_summary.csv", name="dropout_sim_sparse"),
            table("results/dropout_corrected_anokin.csv", name="dropout_corrected_anokin"),
            fig("results/fig_dropout_sim_dense.png", name="dropout_sim_dense_fig"),
        ],
    )


@task("notebook")
def pedigree_simulations(
    *, pedsim_files: list[file], geno_dropout_filtered: file, wgs_outputs: list[file]
):
    """ped-sim pedigree simulations. ``wgs_outputs`` orders this after notebook 10 (it reads results/wgs_kin_pairs.csv). ``pedsim_files`` come from scripts/pedsim_inputs.py and scripts/pedsim_run.py (ped-sim built by scripts/pedsim_build.sh)."""
    return notebook(
        path="notebooks/11_pedigree_simulations.ipynb",
        output=[
            table("results/pedsim_kinship_variance.csv", name="pedsim_kinship_variance"),
            table("results/pedsim_oracle_classification.csv", name="pedsim_oracle_classification"),
            table("results/pedsim_obuasi_crosscheck.csv", name="pedsim_obuasi_crosscheck"),
            table("results/pedsim_siaya_comparison.csv", name="pedsim_siaya_comparison"),
            table("results/pedsim_estimator_performance.csv", name="pedsim_estimator_performance"),
            table("results/pedsim_estimator_auc.csv", name="pedsim_estimator_auc"),
            table("results/pedsim_po_vs_fs_ibs0.csv", name="pedsim_po_vs_fs_ibs0"),
            table("results/pedsim_false_positives.csv", name="pedsim_false_positives"),
            fig("results/fig_pedsim_variance.png", name="pedsim_variance_fig"),
            fig("results/fig_pedsim_estimators.png", name="pedsim_estimators_fig"),
        ],
    )


@task("notebook")
def ckmr_power_simulations(*, metadata: file, geno_dropout_filtered: file, kin_pairs: file):
    """Sample-size and dispersal-kernel power simulations (uses the AnoKin household layout and FS pairs)."""
    return notebook(
        path="notebooks/12_ckmr_power_simulations.ipynb",
        output=[
            table("results/power_sample_size.csv", name="power_sample_size"),
            table("results/power_hs_contamination.csv", name="power_hs_contamination"),
            table("results/power_samples_needed.csv", name="power_samples_needed"),
            table("results/power_dispersal_frame.csv", name="power_dispersal_frame"),
            table("results/power_dispersal_recovery.csv", name="power_dispersal_recovery"),
            table("results/power_dispersal_frame_aware.csv", name="power_dispersal_frame_aware"),
            table("results/power_dispersal_shape.csv", name="power_dispersal_shape"),
            table("results/power_dispersal_false_pairs.csv", name="power_dispersal_false_pairs"),
            table("results/power_dispersal_anokin.csv", name="power_dispersal_anokin"),
            table("results/power_dispersal_pairs_extended.csv", name="power_dispersal_pairs_extended"),
            table("results/power_dispersal_shape_extended.csv", name="power_dispersal_shape_extended"),
            table("results/power_dispersal_pairs_needed.csv", name="power_dispersal_pairs_needed"),
            table("results/power_dispersal_samples_needed.csv", name="power_dispersal_samples_needed"),
            table("results/power_samples_needed_anokin_range.csv", name="power_samples_needed_anokin_range"),
            table("results/power_dispersal_distribution.csv", name="power_dispersal_distribution"),
            table("results/power_dispersal_distribution_needed.csv", name="power_dispersal_distribution_needed"),
            table("results/power_dispersal_distribution_samples.csv", name="power_dispersal_distribution_samples"),
            table("results/power_dispersal_frames.csv", name="power_dispersal_frames"),
            fig("results/fig_power_sample_size.png", name="power_sample_size_fig"),
            fig("results/fig_power_dispersal.png", name="power_dispersal_fig"),
        ],
    )


@task("notebook")
def relationship_classification(
    *, pedsim_train_files: list[file], pedsim_test_files: list[file], siaya_files: list[file], kin_pairs: file, geno_dropout_filtered: file
):
    """Likelihood-based relationship classification trained on ped-sim pedigrees with dropout (inputs from scripts/pedsim_build_training.py and pedsim_run.py)."""
    return notebook(
        path="notebooks/13_relationship_classification.ipynb",
        output=[
            table("results/relclass_performance.csv", name="relclass_performance"),
            table("results/relclass_fs_detection.csv", name="relclass_fs_detection"),
            table("results/relclass_anokin_pairs.csv", name="relclass_anokin_pairs"),
            table("results/relclass_anokin_ckmr.csv", name="relclass_anokin_ckmr"),
            table("results/relclass_prior_sensitivity.csv", name="relclass_prior_sensitivity"),
            table("results/relclass_inversion_masked.csv", name="relclass_inversion_masked"),
            table("results/relclass_trust_unrelated.csv", name="relclass_trust_unrelated"),
            table("results/relclass_trust_runs.csv", name="relclass_trust_runs"),
            table("results/relclass_trust_error.csv", name="relclass_trust_error"),
            table("results/relclass_learning_curve.csv", name="relclass_learning_curve"),
            table("results/relclass_siaya_concordance.csv", name="relclass_siaya_concordance"),
            fig("results/fig_relclass_tracks.png", name="relclass_tracks_fig"),
            table("results/relclass_anokin_inversion_masked.csv", name="relclass_anokin_inversion_masked"),
            fig("results/fig_relclass_features.png", name="relclass_features_fig"),
            fig("results/fig_relclass_performance.png", name="relclass_performance_fig"),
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

    # Phase 3: Population genomic context (Af1 genotypes extracted on hyperion)
    af1_files = [
        f"results/af1_{x}"
        for x in [
            "site_intersection.csv",
            "ref_samples.csv", "c38_samples.csv",
            "ref_geno_2RL.npz", "ref_geno_3RL.npz", "ref_geno_X.npz",
            "c38_geno_2RL.npz", "c38_geno_3RL.npz", "c38_geno_X.npz",
        ]
    ]
    published = [
        "data/science_adu3596_table_s1.xlsx",  # Science adu3596 Table S1: PCA_cohort, karyotypes
        "data/science_adu3596_table_s2.xlsx",  # Table S2: inversion breakpoints
    ]
    af1 = malariagen_integration(
        af1_files=af1_files, published=published, geno_filtered=qc, metadata=metadata
    )

    # Phase 4: Kinship in Af1 Kenyan (Siaya) WGS samples, platform comparison
    siaya_files = [
        "results/af1_siaya_samples.csv",
        "results/af1_siaya_wgs_2RL.npz", "results/af1_siaya_wgs_3RL.npz",
        "results/af1_siaya_dart_2RL.npz", "results/af1_siaya_dart_3RL.npz",
    ]
    wgs = kenyan_wgs_kinship(
        siaya_files=siaya_files,
        geno_dropout_filtered=dropout,
        af1_site_intersection="results/af1_site_intersection.csv",
    )

    dropout_val = dropout_correction_validation(
        siaya_files=siaya_files,
        af1_site_intersection="results/af1_site_intersection.csv",
        geno_dropout_filtered=dropout,
        kin_pairs=kinship,
    )

    # Phase 5: ped-sim pedigree simulations (inputs generated by scripts/pedsim_*.py)
    models = ["funestus_pois", "funestus_x0.5", "funestus_x2", "funestus_intf", "human_intf"]
    rels = ["po", "fs", "hs", "grandparent", "avuncular", "cousin1", "halfcousin1", "cousin2"]
    pedsim_files = (
        [f"results/pedsim/{m}_{r}.seg" for m in models for r in rels]
        + [f"results/pedsim/geno/funestus_pois_{r}.{e}" for r in rels for e in ("seg", "vcf.gz")]
        + ["results/pedsim/markers_funestus.csv", "results/pedsim/markers_human.csv"]
    )
    pedsim = pedigree_simulations(
        pedsim_files=pedsim_files,
        geno_dropout_filtered=dropout,
        wgs_outputs=wgs,
    )

    # Phase 6: power simulations (sample size for CKMR; dispersal kernel recovery)
    power = ckmr_power_simulations(metadata=metadata, geno_dropout_filtered=dropout, kin_pairs=kinship)

    # Phase 7: likelihood-based relationship classification (training pedigrees from scripts/pedsim_build_training.py)
    rels8 = ["po", "fs", "hs", "grandparent", "avuncular", "cousin1", "halfcousin1", "cousin2"]
    relclass = relationship_classification(
        pedsim_train_files=[f"results/pedsim/train/funestus_pois_{r}.{e}" for r in rels8 for e in ("seg", "vcf.gz")] + ["results/pedsim/markers.csv"],
        pedsim_test_files=[f"results/pedsim/geno/funestus_pois_{r}.{e}" for r in rels8 for e in ("seg", "vcf.gz")],
        siaya_files=[f"results/af1_siaya_{k}_{c}.npz" for k in ("wgs", "dart") for c in ("2RL", "3RL")] + ["results/af1_siaya_samples.csv", "results/af1_site_intersection.csv"],
        kin_pairs=kinship,
        geno_dropout_filtered=dropout,
    )

    return [explore, spatial, ckmr, halfsib, af1, wgs, dropout_val, pedsim, power, relclass]
