"""Generate notebooks/11_pedigree_simulations.ipynb."""
import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# 11 — Pedigree simulations (ped-sim)

How well can close kin be detected and classified in an *Anopheles* genome, and does the GRM estimator work? Pedigrees are simulated with
[ped-sim](https://github.com/williamslab/ped-sim) (v1.4.7, built locally: `scripts/build_pedsim.sh`), which also writes the exact IBD segments of every simulated pair, so
the **realised kinship** (the fraction of the genome actually inherited identical by descent) is known for each pair. Inputs are built by `scripts/pedsim_inputs.py` and run by `scripts/pedsim_run.py`.

**Genome models**
- `funestus_pois`: the real AnoKin autosomal marker positions (9,346 markers on 2RL and 3RL), genetic map from the published linkage map (Wondji et al. 2005: chromosome 2 = 158 cM, chromosome 3 = 90.9 + 89.1 = 180 cM, about 3.4 Morgans in total), uniform over euchromatin with no recombination in the
  heterochromatin intervals of Science adu3596 Table S2, Poisson (no-interference) crossovers.
- `funestus_x0.5`, `funestus_x2`: the same with the map length halved or doubled (the published map rests on only 42 markers).
- `funestus_intf`: the published map with crossover interference. *An. funestus* interference is not characterised, so representative human parameters (nu 7.5, p 0.06) are a stand-in.
- `human_intf`: a stylised 22-chromosome genome (approximate GRCh38 sizes, uniform 1.2 cM/Mb, about 34.5 Morgans) with the same number of markers and the human sex-averaged interference parameters (Campbell et al. 2015). A comparator, not a real map.

**Founders** are synthetic: independent haplotypes drawn from the AnoKin allele frequencies at each marker (Hardy-Weinberg, no LD). Pedigrees: parent-offspring (PO), full siblings (FS), half siblings (HS), grandparent-grandchild, avuncular, first cousins, half-first cousins, second cousins.
Unrelated pairs are drawn from different replicates and have realised kinship 0 by construction.

**Questions:** (1) how variable is realised kinship within each relationship, and how does that compare with a human-like genome? (2) what limit does that put on classification, even with a perfect estimator?
(3) can the unexplained Siaya WGS kinship values above 0.25 (notebook 10) be ordinary full siblings? (4) with dropout added, does the GRM (and raw KING-robust) recover the true kinship, and how well can it separate relationship classes?
""")

code("""
import gzip, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from scipy.stats import rankdata

sns.set_style("whitegrid"); plt.rcParams["figure.dpi"] = 120
RES = Path("results"); PED = RES / "pedsim"; DATA = Path("data")
T1, T2, T3 = 0.177, 0.0884, 0.0442
RELS = ["po", "fs", "hs", "grandparent", "avuncular", "cousin1", "halfcousin1", "cousin2"]
EXPECTED = {"po": 0.25, "fs": 0.25, "hs": 0.125, "grandparent": 0.125, "avuncular": 0.125, "cousin1": 0.0625, "halfcousin1": 0.03125, "cousin2": 0.015625}
LABEL = {"po": "parent-offspring", "fs": "full sibling", "hs": "half sibling", "grandparent": "grandparent", "avuncular": "avuncular",
         "cousin1": "1st cousin", "halfcousin1": "half 1st cousin", "cousin2": "2nd cousin"}
MODELS = ["funestus_pois", "funestus_x0.5", "funestus_x2", "funestus_intf", "human_intf"]

def pairs_for(rel, n):
    \"\"\"Sample-id pairs per replicate, as named by ped-sim ('<def><copy>_g<generation>-b<branch>-i<index>').\"\"\"
    L = []
    for c in range(1, n + 1):
        if rel == "po": L.append((f"po{c}_g1-b1-i1", f"po{c}_g2-b1-i1"))
        elif rel == "fs": L.append((f"fs{c}_g2-b1-i1", f"fs{c}_g2-b1-i2"))
        elif rel == "hs": L.append((f"hs{c}_g2-b1-i1", f"hs{c}_g2-b2-i1"))
        elif rel == "grandparent": L.append((f"gp{c}_g1-b1-i1", f"gp{c}_g3-b1-i1"))
        elif rel == "avuncular": L.append((f"av{c}_g2-b2-i1", f"av{c}_g3-b1-i1"))
        elif rel == "cousin1": L.append((f"c1{c}_g3-b1-i1", f"c1{c}_g3-b2-i1"))
        elif rel == "halfcousin1": L.append((f"hc1{c}_g3-b1-i1", f"hc1{c}_g3-b2-i1"))
        elif rel == "cousin2": L += [(f"c2{c}_g4-b{a}-i1", f"c2{c}_g4-b{b}-i1") for a, b in [(1, 3), (1, 4), (2, 3), (2, 4)]]
    return L

def load_markers(genome):
    mk = pd.read_csv(PED / f"markers_{genome}.csv")
    return {c: np.sort(g.pos.values) for c, g in mk.groupby("chrom", sort=False)}

def realised_kinship(seg_path, markers, pairs):
    \"\"\"Realised kinship per pair: marker-weighted IBD1 (x 1/4) + IBD2 (x 1/2) over all markers; pairs sharing no segment get 0.\"\"\"
    s = pd.read_csv(seg_path, sep="\\t", header=None, names=["s1", "s2", "chrom", "start", "end", "type", "gs", "ge", "gl"])
    nm = np.zeros(len(s))
    for c, pos in markers.items():
        m = (s.chrom == c).values
        nm[m] = np.searchsorted(pos, s.end[m], side="right") - np.searchsorted(pos, s.start[m], side="left")
    M = sum(len(v) for v in markers.values())
    s["v"] = nm * np.where(s["type"] == "IBD2", 0.5, 0.25)
    s["key"] = [tuple(sorted(x)) for x in zip(s.s1, s.s2)]
    tot = s.groupby("key").v.sum() / M
    return np.array([tot.get(tuple(sorted(p)), 0.0) for p in pairs])
""")

md("## 1. Realised kinship by relationship and genome model")
code("""
mk = {"funestus": load_markers("funestus"), "human": load_markers("human")}
rows, PHI = [], {}
for model in MODELS:
    g = "human" if model.startswith("human") else "funestus"
    for rel in RELS:
        pairs = pairs_for(rel, 400)
        v = realised_kinship(PED / f"{model}_{rel}.seg", mk[g], pairs)
        PHI[(model, rel)] = v
        rows.append(dict(model=model, relationship=rel, pairs=len(v), expected=EXPECTED[rel], mean=v.mean(), sd=v.std(), p2_5=np.percentile(v, 2.5), p97_5=np.percentile(v, 97.5), min=v.min(), max=v.max()))
var = pd.DataFrame(rows)
var.round(4).to_csv(RES / "pedsim_kinship_variance.csv", index=False)
piv = var.pivot(index="relationship", columns="model", values="sd").loc[RELS, MODELS]
print("SD of realised kinship (400 replicates; 1,600 for 2nd cousins):"); display(piv.round(4))
print("mean realised kinship vs expectation (funestus_pois):"); display(var[var.model == "funestus_pois"].set_index("relationship").loc[RELS, ["expected", "mean", "sd", "p2_5", "p97_5", "min", "max"]].round(4))
print("ratio of SD, funestus (Poisson) / human:"); display((piv.funestus_pois / piv.human_intf).round(2).to_frame("ratio"))
""")
code("""
fig, ax = plt.subplots(figsize=(7.2, 4.1), layout="constrained")
relationships = {
    "fs": "Full siblings",
    "hs": "Half-siblings",
    "grandparent": "Grandparent–grandchild",
    "avuncular": "Aunt/uncle–niece/nephew",
    "cousin1": "First cousins",
    "halfcousin1": "Half-first cousins",
    "cousin2": "Second cousins",
}
genomes = {
    "funestus_pois": r"$\it{An.\ funestus}$",
    "human_intf": "Human genome model",
}
colours = ["#287b8e", "#d48344"]
data = pd.concat([
    pd.DataFrame({
        "Genome": genome_label,
        "Relationship": relationship_label,
        "Realised kinship": PHI[(genome, relationship)],
    })
    for genome, genome_label in genomes.items()
    for relationship, relationship_label in relationships.items()
], ignore_index=True)

ax.grid(False)
for threshold in (T1, T2, T3):
    ax.axvline(threshold, color="#8a949d", lw=0.8, ls=(0, (4, 4)), zorder=0)
sns.violinplot(
    data=data, x="Realised kinship", y="Relationship", hue="Genome",
    order=list(relationships.values()), hue_order=list(genomes.values()),
    split=True, inner=None, cut=0, density_norm="width",
    palette=colours, linewidth=0.7, saturation=1, ax=ax,
)
for row, relationship in enumerate(relationships):
    ax.vlines(EXPECTED[relationship], row - 0.34, row + 0.34,
              color="#18212a", lw=1.05, linestyles="dotted", zorder=4)

ax.set(xlim=(-0.006, 0.43), xticks=np.arange(0, 0.41, 0.05),
       xlabel="Realised kinship coefficient", ylabel="")
ax.tick_params(axis="both", labelsize=9)
ax.tick_params(axis="y", length=0)
ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.11), ncol=2,
          frameon=False, fontsize=9, title=None, borderaxespad=0)
sns.despine(ax=ax, left=True)
fig.savefig(RES / "fig_pedsim_variance.png", dpi=450, facecolor="white")
plt.show()
""")

md("""
## 2. Limits on classification even with a perfect estimator

Classify each pair by its true realised kinship with the standard thresholds (first degree > 0.177, second 0.0884-0.177, third 0.0442-0.0884, unrelated below).
This is the best any estimator could do from genetic data alone; unrelated pairs (kinship 0) always fall in the last class.
""")
code("""
def cls(v): return np.select([v > T1, v > T2, v > T3], ["first (>0.177)", "second", "third"], "unrelated (<0.0442)")
CL = ["first (>0.177)", "second", "third", "unrelated (<0.0442)"]
rows = []
for model in MODELS:
    for rel in RELS:
        c = pd.Series(cls(PHI[(model, rel)])).value_counts(normalize=True).reindex(CL).fillna(0)
        rows.append(dict(model=model, relationship=rel, **c.to_dict()))
orc = pd.DataFrame(rows); orc.round(4).to_csv(RES / "pedsim_oracle_classification.csv", index=False)
for model in ["funestus_pois", "human_intf"]:
    print(model); display(orc[orc.model == model].set_index("relationship").loc[RELS, CL].round(3))
fs_first = orc[orc.relationship == "fs"].set_index("model")["first (>0.177)"]
hs_un = orc[orc.relationship == "hs"].set_index("model")["unrelated (<0.0442)"]; hs_sec = orc[orc.relationship == "hs"].set_index("model")["second"]
print("Full siblings with true kinship above 0.177:", fs_first.round(3).to_dict())
print("Half siblings with true kinship below 0.0442 (indistinguishable from unrelated):", hs_un.round(3).to_dict())
print("Half siblings in the 0.0884-0.177 'second' class:", hs_sec.round(3).to_dict())
""")

md("""
### Cross-check against the Obuasi (*An. gambiae*) simulations

The user's own paper (`../obuasi-revisions`, analysis A14 in `results/A13-A15_kinship_results.md`) ran the same kind of ped-sim experiment for *An. gambiae* (387 cM, Poisson crossovers, published maps)
and humans (3,346 cM, Bherer et al. 2017 map): 760 full-sibling pairs per species, realised kinship from IBD segments, classified with the KING-robust first-degree band 0.177-0.354.
The values below are quoted from that file as external reference points; the pedigree structure and the map differ from this notebook, so agreement is a consistency check.
""")
code("""
OBUASI = {"An. gambiae (Obuasi paper)": dict(map_cM=387, n=760, sd=0.059, lo=0.063, hi=0.438, first=0.843, below=0.122, above=0.034),
          "Human (Obuasi paper)": dict(map_cM=3346, n=760, sd=0.020, lo=0.195, hi=0.318, first=1.0, below=0.0, above=0.0)}
MAPCM = {"funestus_pois": 338, "funestus_x0.5": 169, "funestus_x2": 676, "funestus_intf": 338, "human_intf": 3450}
rows = [dict(source=k, **v) for k, v in OBUASI.items()]
for model in MODELS:
    v = PHI[(model, "fs")]
    rows.append(dict(source=f"this notebook: {model}", map_cM=MAPCM[model], n=len(v), sd=v.std(), lo=v.min(), hi=v.max(), first=((v > T1) & (v <= 0.354)).mean(), below=(v <= T1).mean(), above=(v > 0.354).mean()))
xc = pd.DataFrame(rows); xc["misclassified"] = xc.below + xc.above
display(xc.round(3)); xc.round(4).to_csv(RES / "pedsim_obuasi_crosscheck.csv", index=False)
""")

md("""
## 3. Can the unexplained Siaya kinship values (notebook 10) be ordinary full siblings?

Siaya WGS pairs above 0.177 form a continuum up to 0.47, with identity 0.92-0.97 for the highest. For full siblings, realised kinship has mean 0.25 but can be well above it. Compare the
fraction of first-degree-level Siaya pairs above 0.30, 0.35 and 0.40 with the same fractions for simulated full siblings (conditional on > 0.177) under each map model. Siaya pairs may also include
parent-offspring (exactly 0.25) and other relatives, so this is a consistency check, not a fit.
""")
code("""
sia = pd.read_csv(RES / "wgs_kin_pairs.csv")
sv = sia.kinship.values; sv = sv[sv > T1]
rows = [dict(source=f"Siaya WGS pairs > 0.177 (n={len(sv)})", **{f">{t}": (sv > t).mean() for t in (0.30, 0.35, 0.40, 0.45)}, max=sv.max())]
for model in MODELS:
    v = PHI[(model, "fs")]; v = v[v > T1]
    rows.append(dict(source=f"simulated FS, {model} (n={len(v)})", **{f">{t}": (v > t).mean() for t in (0.30, 0.35, 0.40, 0.45)}, max=v.max()))
cmp_ = pd.DataFrame(rows); display(cmp_.round(3)); cmp_.round(4).to_csv(RES / "pedsim_siaya_comparison.csv", index=False)
""")

md("""
## 4. Estimators under allelic dropout on pedigree-simulated genotypes

`funestus_pois` pedigrees with genotypes (150 replicates of each type, 3,000+ individuals) at the 9,346 AnoKin marker positions. The dropout model of notebook 10b is applied at the
severity that reproduced AnoKin's background shift (Dbar = 0.09; per-sample dropout from AnoKin's relative heterozygosity spread; random missingness 1.75%). Estimators: raw KING-robust, KING-robust
with a per-sample offset correction, and the GRM kinship. Truth is each pair's realised kinship; unrelated pairs are random pairs from different replicates (kinship 0).
""")
code("""
def read_vcf(path):
    names, rows = None, []
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("##"): continue
            if line.startswith("#CHROM"): names = line.rstrip("\\n").split("\\t")[9:]; continue
            rows.append(line.rstrip("\\n").split("\\t")[9:])
    return names, np.char.count(np.array(rows, dtype="U3"), "1").astype(np.int8)       # markers x samples, alt dosage

GENO = PED / "geno"
cols, blocks, truth, col_rel = [], [], {}, []
for rel in RELS:
    names, G = read_vcf(GENO / f"funestus_pois_{rel}.vcf.gz")
    cols += names; blocks.append(G); col_rel += [rel] * len(names)
    pairs = pairs_for(rel, 150)
    truth[rel] = (pairs, realised_kinship(GENO / f"funestus_pois_{rel}.seg", mk["funestus"], pairs))
G0 = np.concatenate(blocks, axis=1)
idx = {n: i for i, n in enumerate(cols)}
print(f"cohort: {G0.shape[1]} individuals x {G0.shape[0]} markers; mean het {(G0 == 1).mean():.4f}")
# Unrelated pairs: individuals from DIFFERENT replicates of the SAME pedigree type descend from different founders.
# (Each ped-sim run draws founders from the same input pool, so individuals from different pedigree types can share founder genomes and are not guaranteed unrelated.)
rng = np.random.default_rng(11)
col_rel = np.array(col_rel); copy_id = np.array([n.split("_")[0] for n in cols])
unr = []
while len(unr) < 3000:
    r = rng.choice(RELS); pool = np.where(col_rel == r)[0]
    i, j = rng.choice(pool, 2, replace=False)
    if copy_id[i] != copy_id[j]: unr.append((cols[i], cols[j]))
truth["unrelated"] = (unr, np.zeros(len(unr)))
PAIR_IDX = {rel: np.array([(idx[a], idx[b]) for a, b in p]) for rel, (p, v) in truth.items()}
PHI_T = {rel: v for rel, (p, v) in truth.items()}
print({r: len(v) for r, v in PHI_T.items()})
""")
code("""
geno_a = pd.read_csv(DATA / "geno_dropout_filtered.csv", index_col=0)
Ga = np.nan_to_num(geno_a.values.astype(float), nan=-1)
het_a = ((Ga == 1).sum(0) / np.maximum((Ga >= 0).sum(0), 1)); miss_a = (Ga < 0).mean(); del Ga

def simulate_dropout(G, rng, Dbar=0.09):
    h = rng.choice(het_a, size=G.shape[1], replace=True)
    d = np.clip(1 - (1 - Dbar) * h / het_a.mean(), 0, 0.95)
    drop = (G == 1) & (rng.random(G.shape) < d[None, :])
    out = G.copy(); out[drop] = np.where(rng.random(drop.sum()) < 0.5, 2, 0)
    out[rng.random(G.shape) < miss_a] = -1
    return out

def king_robust(G, min_shared=100):
    g = G.T; called = (g >= 0).astype(np.float32); het = (g == 1).astype(np.float32)
    h0 = (g == 0).astype(np.float32); h2 = (g == 2).astype(np.float32)
    both = called @ called.T; hh = het @ het.T; x = h0 @ h2.T; ibs0 = x + x.T; nhet = het.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = (hh - 2 * ibs0) / (nhet[:, None] + nhet[None, :])
    np.fill_diagonal(k, 0.5); k[both < min_shared] = np.nan
    return k, ibs0

def offset_correct(k):
    kk = k.copy(); np.fill_diagonal(kk, np.nan)
    m = np.nanmedian(kk, axis=1); a = m - np.nanmedian(m) / 2
    out = kk - a[:, None] - a[None, :]; np.fill_diagonal(out, 0.5); return out

def grm_kinship(G, maf_min=0.01):
    g = np.where(G >= 0, G, np.nan).astype(float)
    p = np.nanmean(g, axis=1) / 2; ok = (p > maf_min) & (p < 1 - maf_min)
    z = np.nan_to_num((g[ok] - 2 * p[ok, None]) / np.sqrt(2 * p[ok, None] * (1 - p[ok, None])), nan=0.0)
    return (z.T @ z) / ok.sum() / 2

def all_estimates(G):
    k, ibs0 = king_robust(G)
    return {"KING raw": k, "KING offset-corrected": offset_correct(k), "GRM kinship": grm_kinship(G)}, ibs0

conds = {"clean (no dropout)": G0, "dropout (Dbar 0.09)": simulate_dropout(G0, np.random.default_rng(5))}
EST, IBS0 = {}, {}
for cname, G in conds.items():
    EST[cname], IBS0[cname] = all_estimates(G)
    print(cname, "done")
""")
code("""
def pair_vals(M, rel):
    ij = PAIR_IDX[rel]; return M[ij[:, 0], ij[:, 1]]

def auc(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    r = rankdata(np.concatenate([a, b])); return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))

rows = []
EXPS = ["po", "fs", "hs", "grandparent", "avuncular", "cousin1", "halfcousin1", "cousin2", "unrelated"]
for cname in conds:
    for est, M in EST[cname].items():
        for rel in EXPS:
            v = pair_vals(M, rel); t = PHI_T[rel]; ok = np.isfinite(v)
            rows.append(dict(condition=cname, estimator=est, relationship=rel, n=int(ok.sum()), true_mean=t[ok].mean(), est_mean=v[ok].mean(), bias=(v - t)[ok].mean(), resid_sd=(v - t)[ok].std(),
                             corr=np.corrcoef(v[ok], t[ok])[0, 1] if t[ok].std() > 0 else np.nan, call_gt_0_177=(v[ok] > T1).mean(), call_gt_0_0884=(v[ok] > T2).mean(), call_gt_0_0442=(v[ok] > T3).mean()))
perf = pd.DataFrame(rows)
# oracle: calling by true kinship
orc_rows = [dict(condition="oracle (true kinship)", estimator="oracle", relationship=rel, n=len(PHI_T[rel]), true_mean=PHI_T[rel].mean(), est_mean=PHI_T[rel].mean(), bias=0.0, resid_sd=0.0, corr=1.0,
                 call_gt_0_177=(PHI_T[rel] > T1).mean(), call_gt_0_0884=(PHI_T[rel] > T2).mean(), call_gt_0_0442=(PHI_T[rel] > T3).mean()) for rel in EXPS]
perf = pd.concat([perf, pd.DataFrame(orc_rows)], ignore_index=True)
perf.round(4).to_csv(RES / "pedsim_estimator_performance.csv", index=False)
for cname in conds:
    print(cname); d = perf[perf.condition == cname]
    display(d.pivot(index="relationship", columns="estimator", values="bias").loc[EXPS].round(3).rename_axis("bias (estimate - true)"))
""")
code("""
print("Share of pairs called above each threshold (true kinship in the 'oracle' rows):")
for rel in ["po", "fs", "hs", "cousin1", "unrelated"]:
    d = perf[(perf.relationship == rel)].set_index(["condition", "estimator"])[["call_gt_0_177", "call_gt_0_0884", "call_gt_0_0442"]]
    print(f"-- {LABEL.get(rel, rel)}"); display(d.round(3))
""")
code("""
# Discrimination: AUC for separating classes with each estimator (1.0 = perfect, 0.5 = chance)
rows = []
for cname in conds:
    for est, M in EST[cname].items():
        v = {rel: pair_vals(M, rel) for rel in EXPS}
        first = np.concatenate([v["po"], v["fs"]])
        rows.append(dict(condition=cname, estimator=est, **{"FS vs unrelated": auc(v["fs"], v["unrelated"]), "HS vs unrelated": auc(v["hs"], v["unrelated"]), "FS vs HS": auc(v["fs"], v["hs"]),
                         "1st cousin vs unrelated": auc(v["cousin1"], v["unrelated"]), "PO+FS vs HS": auc(first, v["hs"])}))
v = PHI_T
rows.append(dict(condition="oracle (true kinship)", estimator="oracle", **{"FS vs unrelated": auc(v["fs"], v["unrelated"]), "HS vs unrelated": auc(v["hs"], v["unrelated"]), "FS vs HS": auc(v["fs"], v["hs"]),
                 "1st cousin vs unrelated": auc(v["cousin1"], v["unrelated"]), "PO+FS vs HS": auc(np.concatenate([v["po"], v["fs"]]), v["hs"])}))
auc_df = pd.DataFrame(rows); display(auc_df.round(3)); auc_df.round(4).to_csv(RES / "pedsim_estimator_auc.csv", index=False)
""")
code("""
# Parent-offspring vs full sibling from IBS0 (opposite homozygote count): PO should have almost none, FS many more
rows = []
for cname in conds:
    I = IBS0[cname]
    po, fs = pair_vals(I, "po"), pair_vals(I, "fs")
    for thr in (10, 30):
        rows.append(dict(condition=cname, ibs0_rule=f"IBS0 < {thr} -> PO", PO_correct=(po < thr).mean(), FS_correct=(fs >= thr).mean(), PO_ibs0_median=np.median(po), FS_ibs0_median=np.median(fs), FS_ibs0_5th_pct=np.percentile(fs, 5)))
po_fs = pd.DataFrame(rows); display(po_fs.round(3)); po_fs.round(4).to_csv(RES / "pedsim_po_vs_fs_ibs0.csv", index=False)
""")
code("""
# False positives among ALL unrelated pairs: every pair of individuals from different replicates of the same pedigree type (independent founders, true kinship 0)
iu_all = np.triu_indices(len(cols), 1)
cross = (col_rel[iu_all[0]] == col_rel[iu_all[1]]) & (copy_id[iu_all[0]] != copy_id[iu_all[1]])
rows = []
for cname in conds:
    for est, M in EST[cname].items():
        v = M[iu_all][cross]; v = v[np.isfinite(v)]
        rows.append(dict(condition=cname, estimator=est, unrelated_pairs=len(v), bg_mean=v.mean(), bg_robust_sd=1.4826 * np.median(np.abs(v - np.median(v))),
                         **{f"false pairs > {t}": int((v > t).sum()) for t in (T1, T2, 0.0625, T3)}))
fp = pd.DataFrame(rows); display(fp.round(4)); fp.round(5).to_csv(RES / "pedsim_false_positives.csv", index=False)
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
for a, (est, c) in zip(ax, [("KING raw", "C3"), ("KING offset-corrected", "C0"), ("GRM kinship", "C2")]):
    M = EST["dropout (Dbar 0.09)"][est]
    for rel, col in [("unrelated", "grey"), ("hs", "C1"), ("fs", "C2" if est == "GRM kinship" else "C4"), ("cousin1", "C5")]:
        a.scatter(PHI_T[rel], pair_vals(M, rel), s=8, alpha=0.5, color=col, label=LABEL.get(rel, rel))
    a.plot([0, 0.45], [0, 0.45], "k:", lw=0.8); a.axhline(T1, color="grey", lw=0.5, ls="--"); a.axhline(T2, color="grey", lw=0.5, ls="--")
    a.set_xlabel("True realised kinship (ped-sim IBD)"); a.set_ylabel(f"{est} estimate under dropout"); a.set_title(est)
ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(RES / "fig_pedsim_estimators.png", dpi=150, bbox_inches="tight"); plt.show()
""")

md("## Summary")
code("""
fsv = var[(var.relationship == "fs")].set_index("model")["sd"]; hsv = var[(var.relationship == "hs")].set_index("model")["sd"]
print(f"- Realised kinship SD, full siblings: funestus {fsv['funestus_pois']:.3f} (map x0.5 {fsv['funestus_x0.5']:.3f}, x2 {fsv['funestus_x2']:.3f}, interference {fsv['funestus_intf']:.3f}) vs human {fsv['human_intf']:.3f}; half siblings {hsv['funestus_pois']:.3f} vs {hsv['human_intf']:.3f}.")
print(f"- Oracle recall of full siblings above 0.177: funestus {fs_first['funestus_pois']:.2f}, human {fs_first['human_intf']:.2f}; half siblings below 0.0442: funestus {hs_un['funestus_pois']:.3f}, human {hs_un['human_intf']:.3f}.")
g = perf[(perf.condition == "dropout (Dbar 0.09)") & (perf.relationship == "fs")].set_index("estimator")
print("- Full siblings called above 0.177 with dropout: " + ", ".join(f"{e} {g.loc[e,'call_gt_0_177']:.2f}" for e in ["KING raw", "KING offset-corrected", "GRM kinship"]) + f" (oracle {perf[(perf.condition=='oracle (true kinship)') & (perf.relationship=='fs')].call_gt_0_177.iloc[0]:.2f}).")
""")

nb = nbf.v4.new_notebook(cells=C)
nb.metadata = {"kernelspec": {"display_name": "AnoKin", "language": "python", "name": "anokin"}, "language_info": {"name": "python"}}
nbf.write(nb, "notebooks/11_pedigree_simulations.ipynb")
print("wrote notebook with", len(C), "cells")
