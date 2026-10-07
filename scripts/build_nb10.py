"""Generate notebooks/10_kenyan_wgs_kinship.ipynb."""
import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# 10 — Kinship in Kenyan Af1 WGS samples

Platform comparison: does the kin signal seen with DArTseq show up in whole-genome data, and how much is lost at DArTseq-like density?

**Samples.** The 466 Af1 *An. funestus* from Siaya County (2023, ATSB trial clusters C20, C36, C38), the same county as AnoKin.
Af1 genotypes were streamed on hyperion by `scripts/af1_extract_siaya_wgs.py` (autosomes 2RL and 3RL only; the X is haploid in males).

**Marker sets.**
- **WGS**: every common (MAF >= 0.05), biallelic, filter-passing SNP with call rate >= 0.9 in these samples.
- **WGS, inversions masked**: as above without the published 2Rt/2Ra/2Rh/3Ra/3Rb/3La regions (Science adu3596 Table S2).
- **DArT-equivalent**: the Af1 genotypes at the DArTseq marker positions that survive our F_IS dropout filter (same loci as the AnoKin kinship analysis).
- **Random subsamples of the WGS set** at the DArT-equivalent number of markers, to separate marker *number* from marker *choice*.

**Estimator.** KING-robust, identical to notebook 05. Thresholds: 0.177 (1st degree), 0.0884 (2nd), 0.0442 (3rd).
""")

code("""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path

sns.set_style("whitegrid"); plt.rcParams["figure.dpi"] = 120
DATA, RES = Path("data"), Path("results")
CONTIGS = ["2RL", "3RL"]
T1, T2, T3 = 0.177, 0.0884, 0.0442
rng = np.random.default_rng(42)

# Published inversion breakpoints (Science adu3596 Table S2, AfunGA1). 2Rt spans 2Ra/2Rh; 2Ra second interval 34.94-39.36 Mb lies inside 2Rh.
INV = {"2Rt": ("2RL", 18120000, 29460000), "2Ra": ("2RL", 25458000, 29454000), "2Rh": ("2RL", 29517507, 39362207),
       "3Ra": ("3RL", 2219305, 12234590), "3Rb": ("3RL", 21361107, 34095918), "3La": ("3RL", 57224763, 76882000)}
def in_inversion(chrom, pos):
    m = np.zeros(len(pos), bool)
    for c, s, e in INV.values():
        if c == chrom: m |= (pos >= s) & (pos <= e)
    return m
""")

code("""
def king_robust(G, block=200_000, min_shared=100):
    \"\"\"KING-robust kinship for all sample pairs. G: (markers x samples) alt-allele dosage 0/1/2, -1 = missing.
    Same estimator as notebook 05, accumulated in marker blocks so millions of markers fit in memory.\"\"\"
    n = G.shape[1]
    both = np.zeros((n, n), np.float64); hh = np.zeros((n, n), np.float64); ibs0 = np.zeros((n, n), np.float64)
    nhet = np.zeros(n)
    for a in range(0, G.shape[0], block):
        g = G[a:a + block].T                                         # (samples, markers)
        called = (g >= 0).astype(np.float32); het = (g == 1).astype(np.float32)
        h0 = (g == 0).astype(np.float32); h2 = (g == 2).astype(np.float32)
        both += called @ called.T; hh += het @ het.T
        x = h0 @ h2.T; ibs0 += x + x.T
        nhet += het.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = (hh - 2 * ibs0) / (nhet[:, None] + nhet[None, :])
    np.fill_diagonal(k, 0.5); k[both < min_shared] = np.nan
    return k, ibs0, both

def pair_values(k):
    iu = np.triu_indices(k.shape[0], 1); return k[iu], iu
""")

md("## 1. Load")
code("""
samples = pd.read_csv(RES / "af1_siaya_samples.csv").set_index("sample_id")
def load(kind):
    parts = []
    for c in CONTIGS:
        z = np.load(RES / f"af1_siaya_{kind}_{c}.npz", allow_pickle=True)
        parts.append((c, z))
    return parts
w = load("wgs"); d = load("dart")
ids = w[0][1]["samples"].astype(str)
Gw = np.concatenate([z["geno"] for _, z in w]); chr_w = np.concatenate([[c] * len(z["geno"]) for c, z in w])
pos_w = np.concatenate([z["pos"] for _, z in w])
Gd = np.concatenate([z["geno"] for _, z in d]); aid_d = np.concatenate([z["alleleid"] for _, z in d]).astype(str)
ix = pd.read_csv(RES / "af1_site_intersection.csv").set_index("AlleleID")
dart_meta = ix.loc[aid_d, ["chrom", "pos", "dropout_filtered"]]
print(f"samples {len(ids)} | WGS sites {Gw.shape[0]:,} | DArT-equivalent autosomal sites {Gd.shape[0]:,} "
      f"(of which dropout-filtered set {int(dart_meta.dropout_filtered.sum()):,})")
sm = samples.loc[ids]
print(sm[["mean_cov", "contam_pct", "frac_gen_cov"]].describe().round(2).to_string())
print(sm.location.value_counts().to_dict(), sm.month.value_counts().to_dict())
""")

md("""
## 2. Sample QC

Samples with very low coverage or high contamination give unreliable kinship. Report the distribution and exclude only clear outliers
(coverage < 10x or contamination > 3%).
""")
code("""
keep = ((sm.mean_cov >= 10) & (sm.contam_pct <= 3)).values
print(f"keeping {keep.sum()} of {len(keep)} samples")
ids, sm = ids[keep], sm[keep]
Gw, Gd = Gw[:, keep], Gd[:, keep]
mis_w = (Gw < 0).mean(); mis_d = (Gd < 0).mean()
print(f"missingness: WGS {mis_w:.3%}, DArT-equivalent {mis_d:.3%}")
""")

md("""
## 3. Kinship at four marker sets

WGS (all markers), WGS with inversions masked, the DArT-equivalent set, and random subsamples of the (masked) WGS set at the
DArT-equivalent number of markers.
""")
code("""
mask_inv = np.zeros(len(pos_w), bool)
for c in CONTIGS:
    s = chr_w == c; mask_inv[s] = in_inversion(c, pos_w[s])
print(f"WGS sites in inversions: {mask_inv.sum():,} ({mask_inv.mean():.1%}); outside: {(~mask_inv).sum():,}")

d_sel = dart_meta.dropout_filtered.values.astype(bool)
Gd_f = Gd[d_sel]
n_dart = Gd_f.shape[0]
d_inv = np.array([in_inversion(c, np.array([p_])) [0] for c, p_ in zip(dart_meta.chrom.values[d_sel], dart_meta.pos.values[d_sel])])
print(f"DArT-equivalent dropout-filtered sites: {n_dart:,}; in inversions: {d_inv.sum():,} ({d_inv.mean():.1%})")

K = {}
K["WGS (all)"], I_wgs, B_wgs = king_robust(Gw)
K["WGS (inversions masked)"], I_m, B_m = king_robust(Gw[~mask_inv])
K["DArT-equivalent"], I_d, B_d = king_robust(Gd_f)
K["DArT-equivalent (inversions masked)"], _, _ = king_robust(Gd_f[~d_inv])
for k_, v in K.items(): print(f"{k_}: done")
""")
code("""
# random subsamples of the masked WGS set at DArT-equivalent marker number (matched count)
non_inv_idx = np.where(~mask_inv)[0]
n_match = int((~d_inv).sum())
sub_k = []
for r in range(10):
    sel = np.sort(rng.choice(non_inv_idx, size=n_match, replace=False))
    sub_k.append(king_robust(Gw[sel])[0])
print(f"{len(sub_k)} random subsamples of {n_match:,} masked-WGS markers")
""")

md("## 4. Background noise and kin detection")
code("""
def summarise(name, k, markers):
    v, _ = pair_values(k); v = v[np.isfinite(v)]
    q = np.percentile(v, [50, 99.9])
    mad_sd = 1.4826 * np.median(np.abs(v - np.median(v)))
    return dict(marker_set=name, markers=markers, pairs=len(v), mean=v.mean(), sd=v.std(), robust_sd=mad_sd, max=v.max(),
                n_gt_0_177=int((v > T1).sum()), n_gt_0_0884=int((v > T2).sum()), n_gt_0_0442=int((v > T3).sum()))
rows = [summarise("WGS (all)", K["WGS (all)"], Gw.shape[0]),
        summarise("WGS (inversions masked)", K["WGS (inversions masked)"], int((~mask_inv).sum())),
        summarise("DArT-equivalent", K["DArT-equivalent"], n_dart),
        summarise("DArT-equivalent (inversions masked)", K["DArT-equivalent (inversions masked)"], int((~d_inv).sum()))]
for i, k in enumerate(sub_k): rows.append(summarise(f"masked-WGS random subsample {i+1}", k, n_match))
stats = pd.DataFrame(rows)

# AnoKin DArTseq background for reference
geno_dr = pd.read_csv(DATA / "geno_dropout_filtered.csv", index_col=0)
Ga = np.nan_to_num(geno_dr.values.astype(float), nan=-1).astype(np.int8)
Ka, _, _ = king_robust(Ga)
stats = pd.concat([stats, pd.DataFrame([summarise("AnoKin DArTseq (own genotypes)", Ka, Ga.shape[0])])], ignore_index=True)
stats.round(5).to_csv(RES / "wgs_kinship_summary.csv", index=False)
display(stats.round(4))
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
for name, k in [("WGS (all)", K["WGS (all)"]), ("WGS (inversions masked)", K["WGS (inversions masked)"]),
                ("DArT-equivalent", K["DArT-equivalent"]), ("AnoKin DArTseq", Ka)]:
    v, _ = pair_values(k); v = v[np.isfinite(v)]
    ax[0].hist(v, bins=200, histtype="step", density=True, label=f"{name} (SD {v.std():.3f})")
for k in sub_k[:3]:
    v, _ = pair_values(k); ax[0].hist(v[np.isfinite(v)], bins=200, histtype="step", density=True, color="grey", alpha=0.4)
for t in (T1, T2, T3): ax[0].axvline(t, color="k", ls=":", lw=0.8)
ax[0].set_xlabel("KING-robust kinship"); ax[0].set_ylabel("Density"); ax[0].legend(fontsize=8); ax[0].set_title("Background kinship by marker set (grey = random subsamples)")
sub_sd = [pair_values(k)[0][np.isfinite(pair_values(k)[0])].std() for k in sub_k]
ax[1].scatter(stats.markers, stats.robust_sd, c=["C0" if "WGS" in s_ and "random" not in s_ else "C1" if "DArT-equivalent" in s_ else "grey" if "random" in s_ else "C3" for s_ in stats.marker_set])
ax[1].set_xscale("log"); ax[1].set_xlabel("Markers"); ax[1].set_ylabel("Robust SD (MAD) of pairwise kinship, noise floor")
ax[1].set_title("Noise floor vs marker number")
plt.tight_layout(); plt.savefig(RES / "fig_wgs_kinship.png", dpi=150, bbox_inches="tight"); plt.show()
""")

md("""
### Kin pairs

Pairs above the 3rd-degree threshold at full WGS density, with metadata and whether the same pair is recovered at DArTseq-equivalent density.
""")
code("""
def top_pairs(k, label, thr=T3):
    v, (i, j) = pair_values(k)
    sel = np.isfinite(v) & (v > thr)
    return pd.DataFrame(dict(s1=ids[i[sel]], s2=ids[j[sel]], kinship=v[sel], ibs0=I_wgs[i[sel], j[sel]], shared=B_wgs[i[sel], j[sel]])).sort_values("kinship", ascending=False)
tp = top_pairs(K["WGS (all)"], "WGS")
tp["ibs0_rate"] = tp.ibs0 / tp.shared
iv = {s: n for n, s in enumerate(ids)}
tp["kin_masked"] = [K["WGS (inversions masked)"][iv[a], iv[b]] for a, b in zip(tp.s1, tp.s2)]
tp["kin_dart_equiv"] = [K["DArT-equivalent"][iv[a], iv[b]] for a, b in zip(tp.s1, tp.s2)]
tp["kin_dart_masked"] = [K["DArT-equivalent (inversions masked)"][iv[a], iv[b]] for a, b in zip(tp.s1, tp.s2)]
def hav(a, b):
    la1, lo1, la2, lo2 = map(np.radians, [a.latitude, a.longitude, b.latitude, b.longitude])
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))
tp["loc_1"] = sm.loc[tp.s1].location.values; tp["loc_2"] = sm.loc[tp.s2].location.values
tp["month_1"] = sm.loc[tp.s1].month.values; tp["month_2"] = sm.loc[tp.s2].month.values
tp.round(4).to_csv(RES / "wgs_kin_pairs.csv", index=False)
print(f"{len(tp)} pairs > {T3} at full WGS; > {T2}: {(tp.kinship > T2).sum()}; > {T1}: {(tp.kinship > T1).sum()}")
display(tp.head(25).round(4))
""")

md("""
### Structure of the close pairs

Genotype identity and heterozygote concordance separate ordinary relatives from near-identical pairs: for full siblings or
parent-offspring we expect identity near 0.8, for unrelated pairs about 0.63. Also: how the pairs cluster into families, and whether they are enriched within trial cluster and collection month (Af1 has one coordinate per cluster, so household-level distance is not available).
""")
code("""
def pair_stats(a, b):
    ga, gb = Gw[:, iv[a]], Gw[:, iv[b]]
    ok = (ga >= 0) & (gb >= 0)
    het_a = (ga == 1) & ok
    return (ga[ok] == gb[ok]).mean(), ((gb == 1) & het_a).sum() / max(het_a.sum(), 1)
st = [pair_stats(a, b) for a, b in zip(tp.s1, tp.s2)]
tp["identity"] = [x[0] for x in st]; tp["het_concordance"] = [x[1] for x in st]
ra, rb = rng.choice(ids, 200, replace=True), rng.choice(ids, 200, replace=True)
rnd = np.array([pair_stats(a, b) for a, b in zip(ra, rb) if a != b])
print(f"random pairs: identity {rnd[:, 0].mean():.3f}, het concordance {rnd[:, 1].mean():.3f}")
tp["kin_band"] = pd.cut(tp.kinship, [T3, T2, T1, 0.3, 0.4, 0.55], labels=["0.044-0.088", "0.088-0.177", "0.177-0.30", "0.30-0.40", ">0.40"])
band = tp.groupby("kin_band", observed=True).agg(pairs=("kinship", "size"), identity=("identity", "median"), het_conc=("het_concordance", "median"),
                                                 ibs0_rate=("ibs0_rate", "median"))
band["same_location"] = tp.groupby("kin_band", observed=True).apply(lambda d: (d.loc_1 == d.loc_2).mean(), include_groups=False)
display(band.round(4)); band.round(4).to_csv(RES / "wgs_kin_bands.csv")

# families: connected components of pairs > T3
parent = {}
def find(x):
    while parent.setdefault(x, x) != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
for a, b in zip(tp.s1, tp.s2): parent[find(a)] = find(b)
comp = pd.Series({x: find(x) for x in set(tp.s1) | set(tp.s2)})
sizes = comp.value_counts()
inpair = sm.loc[comp.index]
print(f"{len(comp)} of {len(ids)} samples are in a pair > {T3}; {len(sizes)} families; family sizes: {sizes.value_counts().sort_index().to_dict()}")
print(f"sex of samples in pairs: {inpair.sex_call.value_counts().to_dict()} (all samples: {sm.sex_call.value_counts().to_dict()})")
# Af1 has only one coordinate per trial cluster (3 in total), so distance is uninformative; test cluster/month enrichment against random pairs instead.
print(f"distinct coordinates in the sample set: {sm[['latitude', 'longitude']].drop_duplicates().shape[0]} (one per cluster)")
iu_ = np.triu_indices(len(ids), 1)
loc_arr, mon_arr = sm.location.values, sm.month.values
exp_loc = (loc_arr[iu_[0]] == loc_arr[iu_[1]]).mean(); exp_mon = (mon_arr[iu_[0]] == mon_arr[iu_[1]]).mean()
same_loc, same_mon = (tp.loc_1 == tp.loc_2).mean(), (tp.month_1 == tp.month_2).mean()
both_ = ((loc_arr[iu_[0]] == loc_arr[iu_[1]]) & (mon_arr[iu_[0]] == mon_arr[iu_[1]])).mean(); obs_both = ((tp.loc_1 == tp.loc_2) & (tp.month_1 == tp.month_2)).mean()
print(f"same cluster: kin pairs {same_loc:.2f} vs random pairs {exp_loc:.2f}; same month: {same_mon:.2f} vs {exp_mon:.2f}; both: {obs_both:.2f} vs {both_:.2f}")
num = lambda x: int(x.replace("VBS", ""))
gap = (tp.s1.map(num) - tp.s2.map(num)).abs()
print(f"sample-ID gap of pairs (median {gap.median():.0f}); fraction with IDs within 3 of each other: {(gap <= 3).mean():.2f}")
tp.round(4).to_csv(RES / "wgs_kin_pairs.csv", index=False)
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
ax[0].hist(tp.kinship, bins=np.arange(0.04, 0.5, 0.01), color="C0"); ax[0].set_xlabel("WGS KING kinship"); ax[0].set_ylabel("Pairs")
for t in (T1, T2, T3): ax[0].axvline(t, color="k", ls=":")
ax[0].set_title("Pairs above 0.0442 at full WGS")
sc = ax[1].scatter(tp.kinship, tp.identity, c=tp.ibs0_rate * 1000, cmap="viridis_r", s=18)
ax[1].axhline(rnd[:, 0].mean(), color="grey", ls="--", label="random pairs"); ax[1].set_xlabel("WGS KING kinship"); ax[1].set_ylabel("Genotype identity"); ax[1].legend()
plt.colorbar(sc, ax=ax[1], label="IBS0 rate (x1000)"); ax[1].set_title("Close pairs: kinship vs identity")
ax[2].scatter(tp.kinship, tp.kin_dart_equiv, s=14, label="DArT-equivalent"); ax[2].plot([0, 0.5], [0, 0.5], "k:", lw=0.8)
ax[2].set_xlabel("WGS kinship"); ax[2].set_ylabel("Kinship at DArT-equivalent markers"); ax[2].set_title("Same pairs at DArTseq density")
plt.tight_layout(); plt.savefig(RES / "fig_wgs_kin_pairs.png", dpi=150, bbox_inches="tight"); plt.show()
""")
md("""
### Detection at DArTseq density

Treating the full-WGS estimate as truth: how many pairs > 0.177 (or > 0.0884) are recovered with the DArT-equivalent and masked markers,
and how many pairs appear at DArT density that are not close pairs in the WGS data (false positives)? The comparison uses the *same samples*, so it isolates marker number and
choice. It does **not** include the allelic dropout of real DArTseq data.
""")
code("""
def detect(k, label, truth_thr):
    vt, _ = pair_values(K["WGS (all)"]); vk, _ = pair_values(k)
    ok = np.isfinite(vt) & np.isfinite(vk)
    truth = vt[ok] > truth_thr
    out = {}
    for thr in (T1, T2):
        called = vk[ok] > thr
        out[f"called>{thr}"] = int(called.sum())
        out[f"recovered>{thr}"] = int((called & truth).sum()) if thr == truth_thr else int((called & (vt[ok] > truth_thr)).sum())
        out[f"false_pos>{thr}"] = int((called & (vt[ok] < T3)).sum())
    return dict(markers=label, truth_pairs=int(truth.sum()), **out)
det = []
for thr in (T1, T2):
    det.append(dict(truth_threshold=thr, **detect(K["DArT-equivalent"], "DArT-equivalent (6,723)", thr)))
    det.append(dict(truth_threshold=thr, **detect(K["DArT-equivalent (inversions masked)"], "DArT-equivalent masked (4,007)", thr)))
    for i, k in enumerate(sub_k[:3]): det.append(dict(truth_threshold=thr, **detect(k, f"random masked-WGS subsample {i+1} (4,007)", thr)))
detdf = pd.DataFrame(det); display(detdf); detdf.to_csv(RES / "wgs_detection_at_dart_density.csv", index=False)
""")

md("""
## 5. Inversion bias

If inversions inflate or deflate kinship, estimates from markers *inside* the inversions will differ systematically from estimates
from markers outside, and the inversion-inclusive estimate will differ from the masked one.
""")
code("""
K_in, _, _ = king_robust(Gw[mask_inv])
v_all, _ = pair_values(K["WGS (all)"]); v_m, _ = pair_values(K["WGS (inversions masked)"]); v_in, _ = pair_values(K_in)
ok = np.isfinite(v_all) & np.isfinite(v_m) & np.isfinite(v_in)
bias = pd.DataFrame([
    dict(contrast="all vs masked", mean_diff=(v_all - v_m)[ok].mean(), sd_diff=(v_all - v_m)[ok].std(), corr=np.corrcoef(v_all[ok], v_m[ok])[0, 1]),
    dict(contrast="inside-inversion markers vs outside", mean_diff=(v_in - v_m)[ok].mean(), sd_diff=(v_in - v_m)[ok].std(), corr=np.corrcoef(v_in[ok], v_m[ok])[0, 1]),
])
bias["n_markers_in"] = [int(mask_inv.sum())] * 2; bias["n_markers_out"] = [int((~mask_inv).sum())] * 2
display(bias.round(4)); bias.round(5).to_csv(RES / "wgs_inversion_bias.csv", index=False)
print(f"SD of background kinship: inversion markers {v_in[ok].std():.4f}, masked markers {v_m[ok].std():.4f}, all {v_all[ok].std():.4f}")
n_flag = lambda v: int((v > T3).sum())
print(f"pairs > {T3}: all {n_flag(v_all[ok])}, masked {n_flag(v_m[ok])}, inversion-only {n_flag(v_in[ok])}")
""")

md("""
## 6. The AnoKin kinship scale (diagnostic, exploratory)

The AnoKin background in section 4 is centred at about -0.11, not 0. KING-robust divides by the two samples' heterozygote counts, so samples
whose heterozygotes are lost to allelic dropout shift every pair they are in. Below: AnoKin per-sample heterozygosity vs mean kinship, and what a crude
additive per-sample correction (double-centring) does to the pair counts. **The correction is an unvalidated heuristic**, shown only to size the effect.
""")
code("""
kk = Ka.copy(); np.fill_diagonal(kk, np.nan)
het_a = (Ga == 1).sum(0) / np.maximum((Ga >= 0).sum(0), 1)
m_i = np.nanmean(kk, axis=1)
print(f"AnoKin background: mean {np.nanmean(kk):.3f}, median {np.nanmedian(kk):.3f}; per-sample het rate {het_a.mean():.3f} (range {het_a.min():.3f}-{het_a.max():.3f}); "
      f"corr(per-sample mean kinship, het rate) = {np.corrcoef(m_i, het_a)[0, 1]:.3f}")
hub = [list(geno_dr.columns).index(x) for x in ["ep0000917567", "ep0000915794"]]
print("hub samples (nb 08): het rate", het_a[hub].round(3), "mean kinship", m_i[hub].round(3), "| highest het rates in the dataset:", np.sort(het_a)[-3:].round(3))
corr = kk - (m_i[:, None] - np.nanmean(kk) / 2) - (m_i[None, :] - np.nanmean(kk) / 2)
iu_a = np.triu_indices(len(het_a), 1)
rows = []
for name, M in [("raw", Ka), ("per-sample corrected (heuristic)", corr)]:
    v = M[iu_a]; v = v[np.isfinite(v)]
    rows.append(dict(version=name, mean=v.mean(), robust_sd=1.4826 * np.median(np.abs(v - np.median(v))), n_gt_0_177=int((v > T1).sum()), n_gt_0_0884=int((v > T2).sum()), n_gt_0_0442=int((v > T3).sum())))
scale = pd.DataFrame(rows); display(scale.round(4)); scale.round(5).to_csv(RES / "anokin_kinship_scale_diagnostic.csv", index=False)
kp = pd.read_csv(DATA / "kin_pairs.csv"); c1, c2 = [c for c in kp.columns if c.startswith("sample_")][:2]
iva = {x: i for i, x in enumerate(geno_dr.columns)}
fsp = kp[kp.relationship == "FS"]
print("the 4 FS pairs, raw -> corrected:", [(round(Ka[iva[a], iva[b]], 3), round(corr[iva[a], iva[b]], 3)) for a, b in zip(fsp[c1], fsp[c2])])
print("top corrected pairs:", np.sort(corr[iu_a][np.isfinite(corr[iu_a])])[-6:][::-1].round(3))
""")

md("## Summary")
code("""
s = stats.set_index("marker_set")
print(f"- {len(ids)} Siaya samples, {Gw.shape[0]:,} WGS markers ({(~mask_inv).sum():,} outside inversions), {n_dart:,} DArT-equivalent markers.")
print(f"- Noise floor (robust SD of background kinship): WGS {s.loc['WGS (all)','robust_sd']:.4f}; masked WGS {s.loc['WGS (inversions masked)','robust_sd']:.4f}; DArT-equivalent {s.loc['DArT-equivalent','robust_sd']:.4f}; AnoKin DArTseq {s.loc['AnoKin DArTseq (own genotypes)','robust_sd']:.4f}.")
print(f"- Pairs > 0.177 / 0.0884 / 0.0442 at WGS: {int((tp.kinship>T1).sum())} / {int((tp.kinship>T2).sum())} / {len(tp)}.")
""")

nb = nbf.v4.new_notebook(cells=C)
nb.metadata = {"kernelspec": {"display_name": "AnoKin", "language": "python", "name": "anokin"}, "language_info": {"name": "python"}}
nbf.write(nb, "notebooks/10_kenyan_wgs_kinship.ipynb")
print("wrote notebook with", len(C), "cells")
