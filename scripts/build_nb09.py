"""Generate notebooks/09_malariagen_integration.ipynb (kept as a script for easy editing)."""
import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# 09 — MalariaGEN Af1 integration

Places the Lake Kanyaboli *An. funestus* in continental context using the MalariaGEN *An. funestus* (Af1) WGS resource.

1. **Locus intersection** — DArTseq markers vs Af1 variant calls (coordinates, strand, alleles, site filters)
2. **PCA projection** — fit on a balanced Af1 reference, project AnoKin and Af1 cluster 38 (C38) samples
3. **Diversity and differentiation** — He at shared loci, Hudson Fst vs Af1 regions
4. **Species confirmation** — nearest Af1 neighbours (including non-*funestus* taxa)
5. **Inversion candidates** — local PCA along the genome in Af1 to find karyotype-like blocks, and DArTseq marker overlap
6. **Agreement with the published Af1 clusters and inversions** (Science adu3596 Tables S1/S2)

**Data provenance.** Af1 genotypes at DArT marker positions were extracted on the LSTM `hyperion` server by
`scripts/af1_extract_genotypes.py` (the Af1 zarr is too large to stream in a notebook). That script writes the small
`results/af1_*` files read here. Af1 coordinates are AfunGA1, the same assembly as the DArTseq mapping.

**Caveat on comparisons.** The DArTseq marker set was ascertained in AnoKin (MAF >= 0.01 after QC) and is affected by
allelic dropout (excess homozygotes). Heterozygosity comparisons therefore favour AnoKin, and projected AnoKin samples are
pulled towards the centre of the Af1 PC space. Read the PCA for relative position and the diversity numbers as indicative.
""")

code("""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from sklearn.decomposition import PCA

sns.set_style("whitegrid"); plt.rcParams["figure.dpi"] = 120
DATA, RES = Path("data"), Path("results")
CHROMS = ["2RL", "3RL", "X"]
""")

md("## 1. Locus intersection")
code("""
ix = pd.read_csv(RES / "af1_site_intersection.csv")
ix["concordant"] = (ix.ref_g == ix.af1_ref) | (ix.alt_g == ix.af1_ref)
ix["usable"] = ix.af1_pass & ix.concordant

summary = (ix.groupby("chrom")
             .agg(mapped=("AlleleID", "size"), pass_filter=("af1_pass", "sum"),
                  allele_concordant=("concordant", "sum"), usable=("usable", "sum")))
summary.loc["total"] = summary.sum()
summary["pct_usable"] = (100 * summary.usable / summary.mapped).round(1)
display(summary)
print("Minus-strand markers:", (ix.strand == "Minus").sum(),
      "| raw ref==Af1 ref (minus):", round((ix[ix.strand=="Minus"].ref == ix[ix.strand=="Minus"].af1_ref).mean(), 3),
      "-> after complement:", round((ix[ix.strand=="Minus"].ref_g == ix[ix.strand=="Minus"].af1_ref).mean(), 3))
summary.to_csv(RES / "af1_locus_intersection_summary.csv")
""")

md("## 2. Load Af1 genotypes at DArT loci and align with AnoKin")
code("""
def load_af1(mode):
    parts = []
    for c in CHROMS:
        z = np.load(RES / f"af1_{mode}_geno_{c}.npz", allow_pickle=True)
        df = pd.DataFrame(z["geno"].astype(float), index=z["alleleid"], columns=z["samples"])
        df[df < 0] = np.nan
        parts.append(df)
    g = pd.concat(parts)
    s = pd.read_csv(RES / f"af1_{mode}_samples.csv").set_index("sample_id").loc[g.columns]
    return g, s

ref_g, ref_s = load_af1("ref")
c38_g, c38_s = load_af1("c38")
ano = pd.read_csv(DATA / "geno_filtered.csv", index_col=0)
meta = pd.read_csv(DATA / "master_metadata.csv").drop_duplicates("sample_id").set_index("sample_id")
meta = meta.loc[ano.columns.intersection(meta.index)]; ano = ano[meta.index]

markers = ref_g.index.intersection(ano.index).intersection(c38_g.index)
ref_g, c38_g, ano = ref_g.loc[markers], c38_g.loc[markers], ano.loc[markers]
print(f"shared markers: {len(markers)} | Af1 ref samples: {ref_g.shape[1]} | C38: {c38_g.shape[1]} | AnoKin: {ano.shape[1]}")
print(ref_s.region.value_counts().head(8).to_string())
""")

md("""
## 3. PCA projection

Fit on the Af1 reference only. Genotypes are centred and scaled with Af1 reference allele frequencies, with missing calls set to the
reference mean. AnoKin and C38 samples are transformed with the same loadings.
""")
code("""
p = ref_g.mean(axis=1) / 2
keep = (p > 0.05) & (p < 0.95) & (ano.isna().mean(axis=1) < 0.2) & (ref_g.isna().mean(axis=1) < 0.2)
print("markers used for PCA:", keep.sum())

def standardise(g):
    X = g.loc[keep].T.values.astype(float)
    pk = p[keep].values
    X = (X - 2 * pk) / np.sqrt(2 * pk * (1 - pk))
    return np.nan_to_num(X, nan=0.0)

pca = PCA(n_components=10, random_state=42)
ref_pc = pca.fit_transform(standardise(ref_g))
c38_pc = pca.transform(standardise(c38_g))
ano_pc = pca.transform(standardise(ano))
print("variance explained (%):", (100 * pca.explained_variance_ratio_).round(2))

ref_pcdf = pd.DataFrame(ref_pc, index=ref_g.columns).join(ref_s[["country", "region", "taxon"]])
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
countries = sorted(ref_pcdf.country.unique())
pal = dict(zip(countries, sns.color_palette("tab20", len(countries))))
for ax, (a, b) in zip(axes, [(0, 1), (2, 3), (4, 5)]):
    for ctry, d in ref_pcdf.groupby("country"):
        ax.scatter(d[a], d[b], s=14, color=pal[ctry], alpha=0.7, label=ctry)
    ax.scatter(c38_pc[:, a], c38_pc[:, b], s=45, marker="D", facecolor="yellow", edgecolor="k", linewidth=0.8, label="Af1 C38", zorder=4)
    ax.scatter(ano_pc[:, a], ano_pc[:, b], s=10, marker="x", color="k", alpha=0.45, linewidth=0.7, label="AnoKin (DArTseq)", zorder=3)
    ax.set_xlabel(f"PC{a+1} ({100*pca.explained_variance_ratio_[a]:.1f}%)"); ax.set_ylabel(f"PC{b+1} ({100*pca.explained_variance_ratio_[b]:.1f}%)")
axes[0].legend(fontsize=7, ncol=2, loc="best")
fig.suptitle("PCA fitted on balanced Af1 reference; AnoKin and C38 projected")
plt.tight_layout(); plt.savefig(RES / "fig_af1_pca.png", dpi=150, bbox_inches="tight"); plt.show()
""")
code("""
# Where does AnoKin sit? nearest Af1 reference neighbours in the top-5 PC space
from sklearn.neighbors import NearestNeighbors
k = 5
nn = NearestNeighbors(n_neighbors=k).fit(ref_pc[:, :5])
_, nbr = nn.kneighbors(ano_pc[:, :5])
nbr_region = ref_pcdf.region.to_numpy(dtype=object)[nbr]
top = pd.Series(nbr_region.ravel()).value_counts(normalize=True).head(8).round(3)
print("Regions of the 5 nearest Af1 neighbours (all AnoKin samples):"); print(top.to_string())

centroid = lambda m: m[:, :5].mean(0)
d_c38 = np.linalg.norm(centroid(ano_pc) - centroid(c38_pc))
spread = ano_pc[:, :5].std(0).mean()
print(f"AnoKin-to-C38 centroid distance (PC1-5): {d_c38:.2f} vs AnoKin within-group SD {spread:.2f}")
""")

md("""
## 4. Diversity and differentiation

Unbiased expected heterozygosity per marker (`2p(1-p) * n/(n-1)`, n = called alleles) averaged over the shared loci, and
Hudson's Fst between AnoKin and each Af1 group with at least 10 samples. See the ascertainment caveat above.
""")
code("""
def freq_n(g):
    called = g.notna().sum(axis=1).values * 2          # alleles
    p_ = (g.sum(axis=1, skipna=True).values) / np.where(called == 0, np.nan, called)
    return p_, called

def he(g):
    p_, n_ = freq_n(g)
    return np.nanmean(2 * p_ * (1 - p_) * n_ / (n_ - 1))

def hudson_fst(g1, g2):
    p1, n1 = freq_n(g1); p2, n2 = freq_n(g2)
    num = (p1 - p2) ** 2 - p1 * (1 - p1) / (n1 - 1) - p2 * (1 - p2) / (n2 - 1)
    den = p1 * (1 - p2) + p2 * (1 - p1)
    ok = np.isfinite(num) & np.isfinite(den) & (n1 > 2) & (n2 > 2)
    return num[ok].sum() / den[ok].sum()

rows = [dict(group="AnoKin (DArTseq)", n=ano.shape[1], He=he(ano), Fst_vs_AnoKin=0.0),
        dict(group="Af1 C38", n=c38_g.shape[1], He=he(c38_g), Fst_vs_AnoKin=hudson_fst(ano, c38_g))]
for r, d in ref_s.groupby("region"):
    if len(d) >= 10:
        g = ref_g[d.index]
        rows.append(dict(group=r, n=len(d), He=he(g), Fst_vs_AnoKin=hudson_fst(ano, g)))
div = pd.DataFrame(rows).sort_values("Fst_vs_AnoKin").reset_index(drop=True)
div.round(4).to_csv(RES / "af1_diversity_fst.csv", index=False)
display(div.round(4))
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
d = div.copy(); d["col"] = np.where(d.group.str.startswith(("AnoKin", "Af1 C38")), "tab:red", "tab:blue")
ax[0].barh(d.group, d.Fst_vs_AnoKin, color=d.col); ax[0].set_xlabel("Hudson Fst vs AnoKin"); ax[0].invert_yaxis()
ax[1].barh(d.group, d.He, color=d.col); ax[1].set_xlabel("Expected heterozygosity at shared loci"); ax[1].invert_yaxis()
ax[1].set_yticklabels([])
plt.tight_layout(); plt.savefig(RES / "fig_af1_diversity.png", dpi=150, bbox_inches="tight"); plt.show()

pa, _ = freq_n(ano); pc, _ = freq_n(c38_g)
ok = np.isfinite(pa) & np.isfinite(pc)
print(f"Allele-frequency correlation AnoKin vs C38 across {ok.sum()} loci: r = {np.corrcoef(pa[ok], pc[ok])[0,1]:.3f}")
""")

md("""
### Cross-platform baseline

AnoKin and C38 come from the same trial cluster, so Fst between them should be near zero. Compare it with an Af1-vs-Af1 contrast
(same platform) and check heterozygote deficit per platform, to separate real differentiation from platform artefacts.
""")
code("""
def ho(g):  # observed heterozygosity per marker
    return (g == 1).sum(axis=1) / g.notna().sum(axis=1)

kenya = ref_s.index[ref_s.region.isin(["Kenya|Siaya"])]
kisumu = ref_s.index[ref_s.region.isin(["Kenya|Kisumu"])]
base = pd.DataFrame([
    dict(contrast="AnoKin vs Af1 C38 (cross-platform, same area)", fst=hudson_fst(ano, c38_g)),
    dict(contrast="Af1 Siaya vs Af1 C38 (WGS vs WGS, same county)", fst=hudson_fst(ref_g[kenya], c38_g)),
    dict(contrast="Af1 Siaya vs Af1 Kisumu (WGS vs WGS)", fst=hudson_fst(ref_g[kenya], ref_g[kisumu])),
])
display(base.round(4))
pa_, _ = freq_n(ano); pc_, _ = freq_n(c38_g)
for name, g in [("AnoKin", ano), ("Af1 C38", c38_g)]:
    p_, n_ = freq_n(g); H = 2 * p_ * (1 - p_)
    print(f"{name}: mean Ho = {np.nanmean(ho(g)):.4f}, mean He = {np.nanmean(H):.4f}, F_IS = {1 - np.nanmean(ho(g)) / np.nanmean(H):.3f}")
base.to_csv(RES / "af1_fst_baseline.csv", index=False)
""")

md("""
## 5. Species confirmation

Every AnoKin sample is assigned to its nearest Af1 reference neighbours in PC space. Af1 includes a few non-*funestus*
taxa (*parensis*, *vaneedeni*, *longipalpis*). Samples whose neighbours are mostly non-*funestus*, or that are far from all
Af1 samples, are flagged. This is a neighbour-based check, not a diagnostic-marker assay.
""")
code("""
ref_taxon = ref_pcdf.taxon.to_numpy(dtype=object)
nbr_taxon = ref_taxon[nbr]
frac_funestus = (nbr_taxon == "funestus").mean(axis=1)
dist_nn = nn.kneighbors(ano_pc[:, :5], n_neighbors=1)[0].ravel()
ref_nn = NearestNeighbors(n_neighbors=2).fit(ref_pc[:, :5]).kneighbors(ref_pc[:, :5])[0][:, 1]
thr = np.percentile(ref_nn, 99)
sp = pd.DataFrame({"morph_id": meta.morph_id.values, "frac_funestus_nbrs": frac_funestus, "nn_dist": dist_nn}, index=ano.columns)
sp["flag"] = (sp.frac_funestus_nbrs < 0.6) | (sp.nn_dist > thr)
print(sp.groupby("morph_id").agg(n=("flag", "size"), flagged=("flag", "sum"), mean_frac_funestus=("frac_funestus_nbrs", "mean")).round(3))
print("flagged samples:", sp.flag.sum(), "| 99th pct Af1 NN distance:", round(thr, 2))
sp.to_csv(RES / "af1_species_check.csv")
print("Non-funestus reference taxa present:", pd.Series(ref_taxon).value_counts().to_dict())
""")

md("""
## 6. Inversion candidates (local PCA)

Chromosomal inversions appear as genomic blocks where PC1 of the Af1 reference explains unusually much variance and splits samples
into discrete karyotype groups (two homokaryotypes and the heterokaryote). We run PCA in sliding windows of
Af1 markers along each contig, flag blocks where PC1 variance is elevated, test that the windows in a block share one sample partition, and count DArT markers inside. These are
**candidate** regions: they need confirming against published *An. funestus* karyotype work before being used as
masking regions in notebooks 05 and 10.
""")
code("""
pos = pd.read_csv(RES / "af1_site_intersection.csv").set_index("AlleleID").loc[ref_g.index, ["chrom", "pos"]]
W, STEP = 150, 50          # markers per window, step
fp = ref_g.sub(2 * p, axis=0).div(np.sqrt(2 * p * (1 - p)), axis=0)
fp = fp.where(fp.notna(), 0.0)
okm = ((p > 0.05) & (p < 0.95)).values
fp, pos = fp.loc[okm], pos.loc[okm]

recs, pc1_scores = [], []
for c in CHROMS:
    idx = np.where(pos.chrom.values == c)[0]
    for s in range(0, max(len(idx) - W, 1), STEP):
        sel = idx[s:s + W]
        X = fp.iloc[sel].T.values
        m_ = PCA(1, random_state=0).fit(X)
        sc = m_.transform(X).ravel()
        recs.append(dict(chrom=c, start=pos.pos.values[sel].min(), end=pos.pos.values[sel].max(),
                         mid=pos.pos.values[sel].mean(), pc1_var=m_.explained_variance_ratio_[0]))
        pc1_scores.append(sc / np.std(sc))
loc = pd.DataFrame(recs)
pc1_scores = np.array(pc1_scores)
loc.to_csv(RES / "af1_local_pca.csv", index=False)
print(loc.groupby("chrom").pc1_var.describe().round(3))
""")
code("""
fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharey=True)
for ax, c in zip(axes, ["2RL", "3RL"]):
    d = loc[loc.chrom == c]
    ax.plot(d.mid / 1e6, d.pc1_var, lw=1, marker="o", ms=3); ax.set_ylabel(f"{c}\\nPC1 var. expl.")
axes[-1].set_xlabel("Position (Mb)")
fig.suptitle("Local PCA in Af1 reference: variance explained by PC1 per window of 150 markers (X has too few markers for windows and is omitted)")
plt.tight_layout(); plt.savefig(RES / "fig_af1_local_pca.png", dpi=150, bbox_inches="tight"); plt.show()
""")
code("""
# Candidate blocks: runs (>= 3 windows) with PC1 variance above median + k MAD of autosomal windows.
# Reported at k = 2 (strict) and k = 1.5 (relaxed) so the call does not hinge on one cut-off.
auto = loc[loc.chrom != "X"].pc1_var
mad = (auto - auto.median()).abs().median() * 1.4826
loc["win"] = np.arange(len(loc))
dart_pos = ix[ix.concordant][["AlleleID", "chrom", "pos"]]
allb = []
for k_mad, level in [(2.0, "strict"), (1.5, "relaxed")]:
    thr = auto.median() + k_mad * mad
    hi = (loc.pc1_var >= thr) & (loc.chrom != "X")
    for c, d in loc.groupby("chrom"):
        h = hi[d.index]
        run = (h != h.shift()).cumsum()
        for _, g in d[h].groupby(run[h]):
            if len(g) >= 3:
                w = g.win.values
                cm = np.abs(np.corrcoef(pc1_scores[w]))
                allb.append(dict(level=level, threshold=round(thr, 3), chrom=c, start=int(g.start.min()), end=int(g.end.max()),
                                 n_windows=len(g), mean_pc1_var=round(g.pc1_var.mean(), 3),
                                 coherence=round(cm[np.triu_indices(len(w), 1)].mean(), 3)))
blocks = pd.DataFrame(allb)
bg = np.abs(np.corrcoef(pc1_scores[(loc.pc1_var < auto.median() + 1.0 * mad).values & (loc.chrom != "X").values]))
print(f"background window-to-window |corr| (non-elevated windows): {bg[np.triu_indices(bg.shape[0], 1)].mean():.3f}")
blocks["length_mb"] = ((blocks.end - blocks.start) / 1e6).round(2)
blocks["dart_markers"] = [((dart_pos.chrom == b.chrom) & dart_pos.pos.between(b.start, b.end)).sum() for b in blocks.itertuples()]
blocks.to_csv(RES / "af1_inversion_candidates.csv", index=False)
display(blocks)
relaxed = blocks[blocks.level == "relaxed"]
print("DArT markers (mapped, allele-concordant) inside relaxed candidate blocks:", int(relaxed.dart_markers.sum()), "of", len(dart_pos))
""")
code("""
# Karyotype-like groups per block: k=3 on the block-mean PC1 sample score, and AnoKin projection onto the block
from sklearn.cluster import KMeans
rows = []
for i, b in blocks.iterrows():
    mask = ((pos.chrom == b.chrom) & pos.pos.between(b.start, b.end)).values
    Xb = fp.loc[mask].T.values
    mb = PCA(1, random_state=0).fit(Xb)
    sc = mb.transform(Xb).ravel()
    km = KMeans(3, n_init=10, random_state=0).fit(sc.reshape(-1, 1))
    order = np.argsort(km.cluster_centers_.ravel())
    sizes = np.bincount(km.labels_, minlength=3)[order]
    ids = fp.index[mask]
    Xa = ((ano.loc[ids].sub(2 * p[ids], axis=0)).div(np.sqrt(2 * p[ids] * (1 - p[ids])), axis=0)).fillna(0).T.values
    sa = mb.transform(Xa).ravel()
    lab = km.predict(sa.reshape(-1, 1)); lab = np.argsort(order)[lab]
    rows.append(dict(level=b.level, block=f"{b.chrom}:{b.start/1e6:.1f}-{b.end/1e6:.1f} Mb", af1_group_sizes=list(sizes),
                     anokin_group_counts=list(np.bincount(lab, minlength=3)), markers_used=int(mask.sum())))
kar = pd.DataFrame(rows); display(kar); kar.to_csv(RES / "af1_inversion_karyotype_groups.csv", index=False)
""")

md("""
## 7. Agreement with the published Af1 clusters and inversions

Source: Science (adu3596) supplementary Table S1 (per-sample `PCA_cohort` and inversion karyotypes, 656 modern samples) and Table S2
(inversion breakpoints, AfunGA1). Only reference samples that are in that table carry published labels; C38 (2023) and the AnoKin
samples are not in it. A kNN classifier is trained on the labelled reference samples in our PC space, its accuracy is checked by
cross-validation against the published labels, and it is then applied to AnoKin and C38.
""")
code("""
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import adjusted_rand_score

pub = pd.read_excel(DATA / "science_adu3596_table_s1.xlsx", sheet_name="TAB2 Sample,Seq,CohortInfo")
pub = pub[["VBS_sample_id", "PCA_cohort", "geographic_cohort", "FILTER_pca"] + [c for c in pub.columns if c.startswith("karyotype_")]].set_index("VBS_sample_id")
lab = ref_s.join(pub, how="left")
lab_ok = lab.PCA_cohort.notna().to_numpy()
print(f"reference samples with published cohort: {lab_ok.sum()} of {len(lab)}; C38 in table: {c38_s.index.isin(pub.index).sum()} of {len(c38_s)}")
print(lab.loc[lab_ok].PCA_cohort.value_counts().to_string())

NPC = 5
clf = KNeighborsClassifier(n_neighbors=7)
Xl, yl = ref_pc[lab_ok, :NPC], lab.PCA_cohort.to_numpy(dtype=object)[lab_ok]
cv_pred = cross_val_predict(clf, Xl, yl, cv=5)
print(f"5-fold agreement with published PCA_cohort (PC1-{NPC}): {(cv_pred == yl).mean():.3f}")
display(pd.crosstab(pd.Series(yl, name="published"), pd.Series(cv_pred, name="predicted")))

clf.fit(Xl, yl)
def cohort_table(pc, name):
    pr = clf.predict(pc[:, :NPC]); pp = clf.predict_proba(pc[:, :NPC])
    d = clf.kneighbors(pc[:, :NPC], n_neighbors=1)[0].ravel()
    return pd.Series(pr).value_counts().rename(name), pd.Series(pp.mean(0), index=clf.classes_, name=name), np.median(d)
t_ano, p_ano, d_ano = cohort_table(ano_pc, "AnoKin"); t_c38, p_c38, d_c38_ = cohort_table(c38_pc, "C38")
coh = pd.concat([t_ano, t_c38], axis=1).fillna(0).astype(int)
coh_p = pd.concat([p_ano, p_c38], axis=1).round(3)
print("Predicted published cohort (counts):"); display(coh)
print("Mean class probability:"); display(coh_p)
print(f"median distance to nearest labelled reference sample (PC1-{NPC}): AnoKin {d_ano:.2f}, C38 {d_c38_:.2f}")
coh.to_csv(RES / "af1_published_cohort_assignment.csv")
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
cpal = dict(zip(sorted(set(yl)), sns.color_palette("tab10", len(set(yl)))))
for ax, (a, b) in zip(axes, [(0, 1), (2, 3)]):
    ax.scatter(ref_pc[~lab_ok, a], ref_pc[~lab_ok, b], s=8, color="lightgrey", label="Af1 ref (no published label)")
    for k_, c_ in cpal.items():
        m_ = lab_ok.copy(); m_[lab_ok] = yl == k_
        ax.scatter(ref_pc[m_, a], ref_pc[m_, b], s=16, color=c_, label=k_)
    ax.scatter(c38_pc[:, a], c38_pc[:, b], s=45, marker="D", facecolor="yellow", edgecolor="k", linewidth=0.8, label="Af1 C38", zorder=4)
    ax.scatter(ano_pc[:, a], ano_pc[:, b], s=10, marker="x", color="k", alpha=0.4, linewidth=0.7, label="AnoKin", zorder=3)
    ax.set_xlabel(f"PC{a+1}"); ax.set_ylabel(f"PC{b+1}")
axes[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(RES / "fig_af1_published_clusters.png", dpi=150, bbox_inches="tight"); plt.show()
""")
code("""
# Published inversion breakpoints (Table S2, 'Genomic Coordinates'). 2Ra has a second interval listed (34.94-39.36 Mb) that we do not use;
# 2Rt is only seen heterozygous in Cameroon and is skipped.
INV = {"2Ra": ("2RL", 25458000, 29454000), "2Rh": ("2RL", 29517507, 39362207),
       "3Ra": ("3RL", 2219305, 12234590), "3Rb": ("3RL", 21361107, 34095918), "3La": ("3RL", 57224763, 76882000)}

# (a) our blind blocks vs published breakpoints
rows = []
for b in blocks[blocks.level == "relaxed"].itertuples():
    best = max(((n, max(0, min(b.end, e) - max(b.start, s)) / (b.end - b.start), max(0, min(b.end, e) - max(b.start, s)) / (e - s))
                for n, (c, s, e) in INV.items() if c == b.chrom), key=lambda x: x[1] * x[2])
    rows.append(dict(our_block=f"{b.chrom}:{b.start/1e6:.1f}-{b.end/1e6:.1f} Mb", best_published=best[0],
                     frac_of_ours_inside=round(best[1], 2), frac_of_published_covered=round(best[2], 2)))
ovl = pd.DataFrame(rows); display(ovl); ovl.to_csv(RES / "af1_inversion_vs_published.csv", index=False)
""")
code("""
# (b) per published inversion: do windowed-PCA groups in our DArT-marker space reproduce the published karyotypes, and what are AnoKin's?
res, ano_kar = [], {}
for name, (c, s, e) in INV.items():
    mask = ((pos.chrom == c) & pos.pos.between(s, e)).values
    ids = fp.index[mask]
    mb = PCA(1, random_state=0).fit(fp.loc[ids].T.values)
    sc_ref = mb.transform(fp.loc[ids].T.values).ravel()
    y = lab[f"karyotype_{name}"].to_numpy(dtype=object)
    ok = lab_ok & pd.notna(y).astype(bool)
    kn = KNeighborsClassifier(n_neighbors=7)
    cvp = cross_val_predict(kn, sc_ref[ok].reshape(-1, 1), y[ok].astype(str), cv=5)
    acc = (cvp == y[ok].astype(str)).mean()
    base = pd.Series(y[ok].astype(str)).value_counts(normalize=True).max()
    kn.fit(sc_ref[ok].reshape(-1, 1), y[ok].astype(str))
    Xa = ano.loc[ids].sub(2 * p[ids], axis=0).div(np.sqrt(2 * p[ids] * (1 - p[ids])), axis=0).fillna(0).T.values
    pa = kn.predict(mb.transform(Xa).ravel().reshape(-1, 1))
    ano_kar[name] = pd.Series(pa).value_counts()
    res.append(dict(inversion=name, markers=int(mask.sum()), n_labelled=int(ok.sum()), cv_accuracy=round(acc, 3), majority_baseline=round(base, 3)))
kres = pd.DataFrame(res); display(kres)
akar = pd.DataFrame(ano_kar).fillna(0).astype(int); akar.index.name = "AnoKin predicted karyotype"
display(akar)
kres.to_csv(RES / "af1_published_karyotype_concordance.csv", index=False); akar.to_csv(RES / "af1_anokin_predicted_karyotypes.csv")
""")

md("""
## Summary
""")
code("""
nearest = top.index[0] if len(top) else "NA"
print(f"- {summary.loc['total','usable']:.0f} of {summary.loc['total','mapped']:.0f} mapped DArTseq markers are usable against Af1 ({summary.loc['total','pct_usable']}%).")
print(f"- PCA: nearest Af1 neighbours of AnoKin are mostly '{nearest}' ({top.iloc[0]:.0%} of neighbour slots).")
print(f"- Fst vs C38 = {div.loc[div.group=='Af1 C38','Fst_vs_AnoKin'].iloc[0]:.4f}; closest Af1 region by Fst: {div[~div.group.str.startswith(('AnoKin','Af1 C38'))].iloc[0].group}.")
print(f"- Species check: {int(sp.flag.sum())} of {len(sp)} AnoKin samples flagged.")
print("- Published-cohort agreement (CV): " + f"{(cv_pred == yl).mean():.0%}" + "; AnoKin assigned: " + ", ".join(f"{k}={v}" for k, v in coh.AnoKin.items() if v) + ".")
print("- Candidate inversion blocks:", "; ".join(f"{r.level}: {r.block}" for r in kar.itertuples()))
""")

nb = nbf.v4.new_notebook(cells=C)
nb.metadata = {"kernelspec": {"display_name": "AnoKin", "language": "python", "name": "anokin"},
               "language_info": {"name": "python"}}
nbf.write(nb, "notebooks/09_malariagen_integration.ipynb")
print("wrote notebook with", len(C), "cells")
