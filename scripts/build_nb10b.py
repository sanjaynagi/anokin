"""Generate notebooks/10b_dropout_correction_validation.ipynb."""
import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# 10b — Validating a kinship correction for allelic dropout

Notebook 10 showed that AnoKin's KING-robust background is centred at about -0.11 and that a sample's mean kinship tracks its heterozygosity
(r = 0.91), so the 4 full-sibling pairs (and the 607 "2nd-degree" pairs) are not trustworthy as they stand. Here we **simulate allelic dropout on the
Siaya WGS genotypes, where true kinship is known**, and test which estimator recovers it.

**Truth.** KING-robust on ~411k WGS markers outside the published inversions, for 464 Siaya samples.
**Data to degrade.** The 6,723 autosomal DArT-equivalent markers (the AnoKin F_IS-filtered loci), as in notebook 10.

**Dropout model.** A true heterozygous call becomes homozygous with probability `d_i` (per sample), retaining one allele at random. Calls are also set
missing at random at the AnoKin rate. `d_i` is set so that the per-sample heterozygosity distribution matches AnoKin's. Realism is checked against AnoKin's
background shift, noise and het-kinship correlation before anything is concluded.

**Estimators.** (a) raw KING-robust; (b) KING-robust minus a per-sample offset estimated from each sample's *median* kinship to all others; (c) a standardised
GRM kinship (`GRM / 2`; expected genotype dosage is unchanged by symmetric dropout, so we expect it to be robust).

**Scenarios.** symmetric sample-level dropout; asymmetric (70% of lost hets become the reference homozygote); sample- plus marker-level dropout; and a *sparse-kin* design
(one sample per Siaya family plus 4 planted pairs) that mimics AnoKin's few close pairs.
""")

code("""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from scipy.stats import rankdata

sns.set_style("whitegrid"); plt.rcParams["figure.dpi"] = 120
DATA, RES = Path("data"), Path("results")
T1, T2, T3 = 0.177, 0.0884, 0.0442
R = 20                                            # replicates per scenario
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
    n = G.shape[1]
    both = np.zeros((n, n)); hh = np.zeros((n, n)); ibs0 = np.zeros((n, n)); nhet = np.zeros(n)
    for a in range(0, G.shape[0], block):
        g = G[a:a + block].T
        called = (g >= 0).astype(np.float32); het = (g == 1).astype(np.float32)
        h0 = (g == 0).astype(np.float32); h2 = (g == 2).astype(np.float32)
        both += called @ called.T; hh += het @ het.T
        x = h0 @ h2.T; ibs0 += x + x.T; nhet += het.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = (hh - 2 * ibs0) / (nhet[:, None] + nhet[None, :])
    np.fill_diagonal(k, 0.5); k[both < min_shared] = np.nan
    return k

def offset_correct(k):
    \"\"\"Remove an additive per-sample offset: k_ij - a_i - a_j with a_i = median_j(k_ij) - median(all)/2.\"\"\"
    kk = k.copy(); np.fill_diagonal(kk, np.nan)
    m = np.nanmedian(kk, axis=1); a = m - np.nanmedian(m) / 2
    out = kk - a[:, None] - a[None, :]; np.fill_diagonal(out, 0.5); return out

def grm_kinship(G, maf_min=0.01):
    g = np.where(G >= 0, G, np.nan).astype(float)
    p = np.nanmean(g, axis=1) / 2
    ok = (p > maf_min) & (p < 1 - maf_min)
    z = (g[ok] - 2 * p[ok, None]) / np.sqrt(2 * p[ok, None] * (1 - p[ok, None]))
    z = np.nan_to_num(z, nan=0.0)
    return (z.T @ z) / ok.sum() / 2

def upper(k):
    iu = np.triu_indices(k.shape[0], 1); return k[iu], iu

def robust_sd(v): return 1.4826 * np.median(np.abs(v - np.median(v)))
""")

md("## 1. Truth (Siaya WGS) and the genotypes to degrade")
code("""
samples = pd.read_csv(RES / "af1_siaya_samples.csv").set_index("sample_id")
wz = [np.load(RES / f"af1_siaya_wgs_{c}.npz", allow_pickle=True) for c in ["2RL", "3RL"]]
ids = wz[0]["samples"].astype(str)
Gw = np.concatenate([z["geno"] for z in wz]); chr_w = np.concatenate([[c] * len(z["geno"]) for c, z in zip(["2RL", "3RL"], wz)]); pos_w = np.concatenate([z["pos"] for z in wz])
dz = [np.load(RES / f"af1_siaya_dart_{c}.npz", allow_pickle=True) for c in ["2RL", "3RL"]]
Gd = np.concatenate([z["geno"] for z in dz]); aid = np.concatenate([z["alleleid"] for z in dz]).astype(str)
ix = pd.read_csv(RES / "af1_site_intersection.csv").set_index("AlleleID")
Gd = Gd[ix.loc[aid, "dropout_filtered"].values.astype(bool)]
sm = samples.loc[ids]; keep = ((sm.mean_cov >= 10) & (sm.contam_pct <= 3)).values
ids, Gw, Gd = ids[keep], Gw[:, keep], Gd[:, keep]
inv = np.zeros(len(pos_w), bool)
for c in ["2RL", "3RL"]:
    s_ = chr_w == c; inv[s_] = in_inversion(c, pos_w[s_])
K_true = king_robust(Gw[~inv]); del Gw
v_true, iu = upper(K_true)
print(f"{len(ids)} samples; truth from {int((~inv).sum()):,} markers; DArT-equivalent markers {Gd.shape[0]:,}")
print(f"true close pairs: >{T1}: {int((v_true > T1).sum())}, >{T2}: {int((v_true > T2).sum())}, null (< {T3}): {int((v_true < T3).sum())}")
true_het = (Gd == 1).sum(0) / np.maximum((Gd >= 0).sum(0), 1)
print(f"true het rate at the DArT-equivalent markers: mean {true_het.mean():.3f}, sd {true_het.std():.3f}")
""")

md("## 2. AnoKin targets: what the simulation must reproduce")
code("""
geno_a = pd.read_csv(DATA / "geno_dropout_filtered.csv", index_col=0)
Ga = np.nan_to_num(geno_a.values.astype(float), nan=-1).astype(np.int8)
het_a = (Ga == 1).sum(0) / np.maximum((Ga >= 0).sum(0), 1)
miss_a = (Ga < 0).mean()
Ka = king_robust(Ga); va, iua = upper(Ka); va = va[np.isfinite(va)]
m_a = np.nanmean(np.where(np.eye(len(het_a), dtype=bool), np.nan, Ka), axis=1)
target = dict(mean=va.mean(), median=np.median(va), robust_sd=robust_sd(va), het_corr=np.corrcoef(m_a, het_a)[0, 1],
              het_mean=het_a.mean(), het_sd=het_a.std(), missing=miss_a)
print({k: round(float(v), 4) for k, v in target.items()})
""")

md("""
## 3. Dropout simulator

Per-sample dropout `d_i = clip(1 - (1 - Dbar) * h_i / mean(h), 0, 0.95)`, where `h_i` is drawn from AnoKin's per-sample heterozygosity distribution. This copies the
*relative* heterozygosity spread of AnoKin (the signal that drives the kinship bias) and sets the average severity `Dbar` separately: the absolute AnoKin heterozygosity
cannot be matched directly because the true heterozygosity at these loci in Siaya is only about 0.12. `Dbar` is chosen in section 4 so that the simulation reproduces AnoKin's background shift.
Variants: asymmetric allele loss (`p_alt` = chance a lost het becomes the alt homozygote) and marker-level heterogeneity (`w_j`, lognormal, mean 1).
""")
code("""
def simulate(G, rng, Dbar=0.5, p_alt=0.5, marker_sigma=0.0, miss=None):
    n_s = G.shape[1]
    h = rng.choice(het_a, size=n_s, replace=True)
    d = np.clip(1 - (1 - Dbar) * h / het_a.mean(), 0, 0.95)
    q = np.broadcast_to(d[None, :], G.shape).copy()
    if marker_sigma > 0:
        w = rng.lognormal(-marker_sigma ** 2 / 2, marker_sigma, size=G.shape[0]); q = np.minimum(q * w[:, None], 0.99)
    drop = (G == 1) & (rng.random(G.shape) < q)
    out = G.copy()
    out[drop] = np.where(rng.random(drop.sum()) < p_alt, 2, 0)
    out[rng.random(G.shape) < (miss_a if miss is None else miss)] = -1
    return out, d
""")

md("""
## 4. Realism check and choice of severity

Sweep the average dropout `Dbar` and compare the simulated null-pair background (mean, robust SD) and the het-kinship coupling with the AnoKin observations. `Dbar` is set to the value
that best reproduces AnoKin's background shift; noise and coupling are then independent checks.
""")
code("""
rng = np.random.default_rng(1)
rows = []
for Dbar in [0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.2, 0.3]:
    for r in range(3):
        Gs, d = simulate(Gd, rng, Dbar=Dbar)
        k = king_robust(Gs); v, _ = upper(k); nul = np.isfinite(v) & (v_true < T3)
        hs = (Gs == 1).sum(0) / np.maximum((Gs >= 0).sum(0), 1)
        ms = np.nanmean(np.where(np.eye(len(hs), dtype=bool), np.nan, k), axis=1)
        rows.append(dict(Dbar=Dbar, bg_mean=v[nul].mean(), bg_robust_sd=robust_sd(v[nul]), het_corr=np.corrcoef(ms, hs)[0, 1], het_mean=hs.mean(), het_cv=hs.std() / hs.mean()))
sweep = pd.DataFrame(rows).groupby("Dbar").mean()
sweep.loc["AnoKin (observed)"] = [target["mean"], target["robust_sd"], target["het_corr"], target["het_mean"], target["het_sd"] / target["het_mean"]]
display(sweep.round(4)); sweep.round(5).to_csv(RES / "dropout_sim_realism.csv")
num = sweep.drop(index="AnoKin (observed)")
DBAR = float(num.index[np.argmin(np.abs(num.bg_mean.values - target["mean"]))])
print(f"Dbar chosen to match the AnoKin background shift ({target['mean']:.3f}): {DBAR}")
""")

md("## 5. Estimator performance under simulated dropout (all Siaya samples, dense kin)")
code("""
def evaluate(est_v, truth_v, label, fp_ks=(0, 5, 20)):
    ok = np.isfinite(est_v)
    pos = ok & (truth_v > T2); nul = ok & (truth_v < T3)
    rk = rankdata(np.concatenate([est_v[pos], est_v[nul]]))
    auc = (rk[:pos.sum()].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * nul.sum())
    srt = np.sort(est_v[nul])[::-1]
    out = dict(method=label, auc=auc, bg_mean=est_v[nul].mean(), bg_robust_sd=robust_sd(est_v[nul]),
               corr_true_close=np.corrcoef(est_v[pos], truth_v[pos])[0, 1], bias_close=(est_v[pos] - truth_v[pos]).mean())
    for kf in fp_ks: out[f"recall_at_{kf}FP"] = (est_v[pos] > srt[kf]).mean()
    for t in (T1, T2):
        out[f"called>{t}"] = int((est_v[ok] > t).sum()); out[f"false>{t}"] = int(((est_v > t) & ok & (truth_v < T3)).sum())
        out[f"true_found>{t}"] = int(((est_v > t) & ok & (truth_v > t)).sum()); out[f"true_total>{t}"] = int((truth_v[ok] > t).sum())
    return out

def methods(Gs):
    k = king_robust(Gs)
    return {"KING raw": upper(k)[0], "KING offset-corrected": upper(offset_correct(k))[0], "GRM kinship": upper(grm_kinship(Gs))[0]}

scen = {"none (reference)": None, "symmetric": dict(Dbar=DBAR), "asymmetric": dict(Dbar=DBAR, p_alt=0.3), "sample + marker-level": dict(Dbar=DBAR, marker_sigma=1.0), "stress (Dbar + 0.15)": dict(Dbar=min(DBAR + 0.15, 0.95))}
rng = np.random.default_rng(42); res = []
for sname, kw in scen.items():
    for r in range(R if kw is not None else 1):
        Gs = Gd.copy() if kw is None else simulate(Gd, rng, **kw)[0]
        for mname, est in methods(Gs).items():
            res.append(dict(scenario=sname, rep=r, **evaluate(est, v_true, mname)))
dense = pd.DataFrame(res)
dense.round(5).to_csv(RES / "dropout_sim_dense_replicates.csv", index=False)
summ = dense.groupby(["scenario", "method"], sort=False)[["auc", "bg_mean", "bg_robust_sd", "corr_true_close", "bias_close", "recall_at_0FP", "recall_at_5FP", f"false>{T2}", f"true_found>{T1}", f"false>{T1}"]].mean().round(3)
display(summ); summ.to_csv(RES / "dropout_sim_dense_summary.csv")
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
order = list(scen.keys()); cols = {"KING raw": "C3", "KING offset-corrected": "C0", "GRM kinship": "C2"}
def stat(m, col, f):
    d = dense[dense.method == m].groupby("scenario")
    return [getattr(d.get_group(s)[col], f)() if (f == "mean" or len(d.get_group(s)) > 1) else 0 for s in order]
for m, c in cols.items():
    for a, col in zip(ax, ["auc", "recall_at_0FP", "bg_mean"]):
        a.errorbar(range(len(order)), stat(m, col, "mean"), yerr=stat(m, col, "std"), marker="o", color=c, label=m, capsize=3)
for a, t in zip(ax, ["AUC: true close pairs (WGS > 0.0884) vs null pairs", "Recall of true close pairs at zero false positives", "Background (null-pair) mean kinship"]):
    a.set_xticks(range(len(order))); a.set_xticklabels(order, rotation=20, ha="right"); a.set_title(t, fontsize=10)
ax[2].axhline(0, color="k", lw=0.8); ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(RES / "fig_dropout_sim_dense.png", dpi=150, bbox_inches="tight"); plt.show()
""")

md("""
## 6. Sparse-kin design: AnoKin-like (few close pairs)

Siaya has many relatives (77 families), AnoKin few. To mimic AnoKin we keep one random member of each Siaya family plus all unrelated samples, then plant 4 true close pairs
(drawn at random from Siaya pairs with WGS kinship 0.177-0.40). Per replicate we count pairs called above 0.177 / 0.0884 (all of which are false
except the 4 planted ones), and how many of the 4 are recovered.
""")
code("""
def comps(truth_k, thr=T3):
    parent = list(range(truth_k.shape[0]))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    i, j = np.where(np.triu(truth_k > thr, 1))
    for a, b in zip(i, j): parent[find(a)] = find(b)
    return np.array([find(x) for x in range(truth_k.shape[0])])
comp = comps(K_true)
close_idx = np.array([(a, b) for a, b in zip(*np.where(np.triu((K_true > T1) & (K_true < 0.40), 1)))])
print(f"{len(np.unique(comp))} families/singletons; {len(close_idx)} candidate planted pairs")

rows = []
rng = np.random.default_rng(7)
for r in range(R):
    members = {c: rng.choice(np.where(comp == c)[0]) for c in np.unique(comp)}
    base = set(members.values())
    planted, used = [], []
    for ci in rng.permutation(len(close_idx)):          # 4 mutually unrelated planted pairs
        a_, b_ = close_idx[ci]
        if all(K_true[x, y] < T3 for x in (a_, b_) for y in used):
            planted.append((a_, b_)); used += [a_, b_]
        if len(planted) == 4: break
    planted = np.array(planted); pl_set = set(used)
    sel = np.array(sorted(base | pl_set))
    drop_s = set()                      # remove other relatives of planted samples so they stay AnoKin-like sparse
    for s_ in sel:
        if s_ in pl_set: continue
        if any(K_true[s_, x] > T3 for x in used): drop_s.add(s_)
    sel = np.array([s_ for s_ in sel if s_ not in drop_s])
    pos_in = {s_: n for n, s_ in enumerate(sel)}
    Gs = simulate(Gd[:, sel], rng, Dbar=DBAR)[0]
    tv, iu_s = upper(K_true[np.ix_(sel, sel)])
    pl = {(min(pos_in[a], pos_in[b]), max(pos_in[a], pos_in[b])) for a, b in planted}
    is_pl = np.array([(i_, j_) in pl for i_, j_ in zip(*iu_s)])
    for mname, est in methods(Gs).items():
        ok = np.isfinite(est); nul = ok & ~is_pl & (tv < T3)
        order_ = np.argsort(-np.where(ok, est, -9)); rank = np.empty(len(est), int); rank[order_] = np.arange(len(est))
        rows.append(dict(rep=r, method=mname, n_samples=len(sel), pairs=int(ok.sum()), planted_found_gt_0_177=int((est[is_pl] > T1).sum()),
                         planted_found_gt_0_0884=int((est[is_pl] > T2).sum()), false_gt_0_177=int((est[nul] > T1).sum()), false_gt_0_0884=int((est[nul] > T2).sum()),
                         median_planted_rank=float(np.median(rank[is_pl])), planted_in_top4=int((rank[is_pl] < 4).sum()), planted_est_mean=est[is_pl].mean(), planted_true_mean=tv[is_pl].mean()))
sparse = pd.DataFrame(rows); sparse.to_csv(RES / "dropout_sim_sparse_replicates.csv", index=False)
ss = sparse.groupby("method", sort=False).agg(n_samples=("n_samples", "mean"), pairs=("pairs", "mean"), planted_found_gt_0_177=("planted_found_gt_0_177", "mean"),
                                               planted_in_top4=("planted_in_top4", "mean"), false_gt_0_177=("false_gt_0_177", "mean"), false_gt_0_0884=("false_gt_0_0884", "mean"),
                                               planted_est_mean=("planted_est_mean", "mean"), planted_true_mean=("planted_true_mean", "mean")).round(2)
display(ss); ss.to_csv(RES / "dropout_sim_sparse_summary.csv")
""")

md("""
## 7. Apply to the real AnoKin data

Using the estimators as validated above on the real AnoKin F_IS-filtered genotypes: how many close pairs, which are the old FS pairs, how many of the 607 old
"2nd-degree" pairs remain, and what the resulting full-sibling CKMR estimate is.
""")
code("""
kp = pd.read_csv(DATA / "kin_pairs.csv"); c1, c2 = [c for c in kp.columns if c.startswith("sample_")][:2]
iva = {x: i for i, x in enumerate(geno_a.columns)}
n_a = Ga.shape[1]
est_a = {"KING raw": Ka, "KING offset-corrected": offset_correct(Ka), "GRM kinship": grm_kinship(Ga)}
fs = kp[kp.relationship == "FS"]; sec = kp[kp.relationship == "2nd"]
rows = []
for m, k in est_a.items():
    v, _ = upper(k); v = v[np.isfinite(v)]
    fs_vals = [round(float(k[iva[a], iva[b]]), 3) for a, b in zip(fs[c1], fs[c2])]
    sec_keep = sum(k[iva[a], iva[b]] > T2 for a, b in zip(sec[c1], sec[c2]))
    k_pairs = int((v > T1).sum())
    rows.append(dict(method=m, bg_mean=v.mean(), bg_robust_sd=robust_sd(v), pairs_gt_0_177=k_pairs, pairs_gt_0_0884=int((v > T2).sum()),
                     original_FS_values=str(fs_vals), original_2nd_still_gt_0_0884=int(sec_keep), N_hat_from_pairs_gt_0_177=(n_a * (n_a - 1) / (2 * k_pairs)) if k_pairs else np.nan))
app = pd.DataFrame(rows); display(app.round(4)); app.to_csv(RES / "dropout_corrected_anokin.csv", index=False)
for m, k in est_a.items():
    v, (i_, j_) = upper(k); top = np.argsort(-np.where(np.isfinite(v), v, -9))[:8]
    print(m, "top pairs:", [(geno_a.columns[i_[t]][-6:], geno_a.columns[j_[t]][-6:], round(float(v[t]), 3)) for t in top[:6]])
""")

md("## Summary")
code("""
print("Realism (simulated vs observed AnoKin):"); display(sweep.round(3))
g = summ.reset_index()
for s_ in ["symmetric", "asymmetric", "sample + marker-level", "stress (Dbar + 0.15)"]:
    d = g[g.scenario == s_].set_index("method")
    print(f"- {s_}: AUC raw {d.loc['KING raw','auc']:.3f} / offset {d.loc['KING offset-corrected','auc']:.3f} / GRM {d.loc['GRM kinship','auc']:.3f}; recall@0FP raw {d.loc['KING raw','recall_at_0FP']:.2f} / offset {d.loc['KING offset-corrected','recall_at_0FP']:.2f} / GRM {d.loc['GRM kinship','recall_at_0FP']:.2f}")
print("Sparse design:"); display(ss)
""")

nb = nbf.v4.new_notebook(cells=C)
nb.metadata = {"kernelspec": {"display_name": "AnoKin", "language": "python", "name": "anokin"}, "language_info": {"name": "python"}}
nbf.write(nb, "notebooks/10b_dropout_correction_validation.ipynb")
print("wrote notebook with", len(C), "cells")
