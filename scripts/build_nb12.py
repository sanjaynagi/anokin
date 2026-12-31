"""Generate notebooks/12_ckmr_power_simulations.ipynb."""
import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# 12 — CKMR power simulations

Three questions for designing a close-kin study in *An. funestus*, built on what the earlier notebooks measured:

1. **Sample size (Sim 3).** How many mosquitoes must be genotyped to estimate population size with a given precision, once we account for how many full-sibling pairs are
   *detected* (the intrinsic kinship variance and dropout limit recall; other relatives can contaminate the count; plate or contamination artefacts add false pairs)?
2. **Dispersal (Sim 4).** How many sibling pairs are needed to recover a dispersal kernel (its scale and its shape) within the real AnoKin sampling frame, and how much do false pairs and the edge of the study area bias it?
3. **Samples for dispersal (Sim 5).** How many sibling pairs, and so how many genotyped mosquitoes at a given population size, are needed to estimate the mean or median sibling distance to a target precision or to identify the kernel family, and how much does the size of the sampling frame matter?

**Sim 3 model.** The sampled individuals belong to `N_fam` families; the family weights are equal (no reproductive variance) or Gamma-distributed with shape kappa (kappa = 1 is strong variance in family size).
The number of full-sibling pairs among n sampled individuals is the number of within-family pairs. The estimator is the one used in notebook 07, `N = n(n-1)/(2k)`, with k the observed pair count,
which targets `N_e = 1 / sum(w^2)` (equal weights: N_e = N_fam). Observed pairs = true pairs that pass the kinship threshold (recall `r`) + half-sibling pairs that pass it (`h` half-sibling pairs per full-sibling pair, each passing
with probability `p_hs`) + artefact pairs (Poisson, `a` per sample). The recall and contamination values are the measurements of notebook 11 (pedigree-simulated genotypes with dropout) and the artefact rate is
the rate seen in AnoKin (notebook 05).

| Scenario | recall r | half-sib pass p_hs | artefacts a (per sample) | source |
|---|---|---|---|---|
| ideal | 1 | 0 | 0 | every full-sibling pair found, no error |
| WGS-level thresholds | 0.868 | 0.148 | 0 | notebook 11, true kinship with the 0.177 threshold (intrinsic variance only) |
| GRM + QC | 0.771 | 0.133 | 0 | GRM with dropout (r 0.787), 2% of real pairs lost to plate/heterozygosity QC |
| GRM, no QC | 0.787 | 0.133 | 0.0024 | as above with AnoKin's artefact rate (2 flagged FS-level pairs in 836 samples) |
| raw KING-robust (original pipeline) | 0.48 | 0.013 | 0.0024 | notebook 11, raw KING with dropout |
""")

code("""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from scipy.stats import poisson, weibull_min, rankdata
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

sns.set_style("whitegrid"); plt.rcParams["figure.dpi"] = 120
DATA, RES = Path("data"), Path("results")
rng = np.random.default_rng(2026)
""")

md("## 1. Sim 3: sample size and precision of the population-size estimate")
code("""
SCEN = {
    "ideal": dict(r=1.0, p_hs=0.0, a=0.0),
    "WGS-level thresholds": dict(r=0.868, p_hs=0.148, a=0.0),
    "GRM + QC": dict(r=0.787 * 0.98, p_hs=0.133, a=0.0),
    "GRM, no QC": dict(r=0.787, p_hs=0.133, a=2 / 836),
    "raw KING-robust (original)": dict(r=0.48, p_hs=0.013, a=2 / 836),
}
NE = [10_000, 50_000, 100_000, 500_000]
NS = [500, 1000, 2000, 5000]
KAPPAS = {"equal family weights": None, "kappa = 1": 1.0}
R = 1000

def true_pair_draws(N_e, n, kappa, R, rng):
    if kappa is None:
        N_fam = N_e; cum = None; N_target = float(N_e)
    else:
        N_fam = int(N_e * (1 + 1 / kappa)); w = rng.gamma(kappa, size=N_fam); w /= w.sum(); cum = np.cumsum(w); N_target = 1 / np.sum(w ** 2)
    k = np.empty(R, dtype=np.int64)
    for i in range(R):
        fam = rng.integers(0, N_fam, size=n) if cum is None else np.minimum(np.searchsorted(cum, rng.random(n)), N_fam - 1)
        cnt = np.unique(fam, return_counts=True)[1]
        k[i] = int((cnt * (cnt - 1) // 2).sum())
    return k, N_target

def poisson_ci(k, n, r):
    lo_k = np.maximum(1, poisson.ppf(0.025, k)); hi_k = np.maximum(1, poisson.ppf(0.975, k))
    pairs = n * (n - 1) / 2
    return r * pairs / hi_k, r * pairs / lo_k          # recall-adjusted interval for N_e

rows = []
for kname, kappa in KAPPAS.items():
    for N_e in NE:
        for n in NS:
            k_true, N_target = true_pair_draws(N_e, n, kappa, R, rng)
            pairs = n * (n - 1) / 2
            for sname, s in SCEN.items():
                k_fs = rng.binomial(k_true, s["r"])
                k_art = rng.poisson(s["a"] * n, R)
                k_obs = k_fs + k_art                                              # half-sibling contamination is a separate table below
                ok = k_obs > 0
                Nu = np.where(ok, pairs / np.maximum(k_obs, 1), np.nan)               # unadjusted, as in notebook 07
                Na = Nu * s["r"]                                                         # recall-adjusted
                lo, hi = poisson_ci(np.maximum(k_obs, 1), n, s["r"])
                rows.append(dict(kappa=kname, N_nominal=N_e, N_e=N_target, n=n, scenario=sname, exp_k_true=pairs / N_target, exp_k_obs=np.mean(k_obs), p_zero=(~ok).mean(), p_k_ge_5=(k_obs >= 5).mean(), frac_within_2x=np.mean(ok & (Na >= 0.5 * N_target) & (Na <= 2 * N_target)),
                                 median_N_unadj_over_N=np.nanmedian(Nu) / N_target, median_N_adj_over_N=np.nanmedian(Na) / N_target,
                                 cv_adj=np.nanstd(Na) / np.nanmean(Na), cv_unadj=np.nanstd(Nu) / np.nanmean(Nu),
                                 coverage_adj=np.mean(((lo <= N_target) & (N_target <= hi))[ok])))
power = pd.DataFrame(rows)
print(f"{len(power)} scenario rows")
""")
code("""
# Half-sibling contamination: h half-sibling pairs per full-sibling pair, each passing the full-sibling threshold with probability p_hs (GRM + QC scenario)
rows = []
for kname, kappa in KAPPAS.items():
    for N_e in NE:
        for n in NS:
            k_true, N_target = true_pair_draws(N_e, n, kappa, R, rng); pairs = n * (n - 1) / 2
            for h in (0, 1, 3, 10):
                s = SCEN["GRM + QC"]
                k_obs = rng.binomial(k_true, s["r"]) + rng.binomial(rng.poisson(h * k_true.mean(), R), s["p_hs"])
                ok = k_obs > 0; Na = np.where(ok, s["r"] * pairs / np.maximum(k_obs, 1), np.nan)
                rows.append(dict(kappa=kname, N_nominal=N_e, N_e=N_target, n=n, half_sib_pairs_per_FS_pair=h, median_N_adj_over_N=np.nanmedian(Na) / N_target, cv_adj=np.nanstd(Na) / np.nanmean(Na), exp_k_obs=np.mean(k_obs)))
hs_contam = pd.DataFrame(rows)
power.round(4).to_csv(RES / "power_sample_size.csv", index=False); hs_contam.round(4).to_csv(RES / "power_hs_contamination.csv", index=False)
d = power[power.kappa == "equal family weights"]
print("N_e = 100,000 (equal weights). CV is only meaningful once the expected number of observed pairs is about 10 or more; frac_within_2x counts runs with no pair as failures:")
display(d[d.N_nominal == 100000].pivot_table(index="scenario", columns="n", values=["exp_k_obs", "p_zero", "frac_within_2x", "cv_adj"]).round(3))
""")
code("""
d = power[(power.kappa == "equal family weights") & (power.scenario == "GRM + QC")]
print("Expected observed pairs (GRM + QC):"); display(d.pivot(index="N_nominal", columns="n", values="exp_k_obs").round(1))
print("Fraction of runs with N-hat within a factor of 2 of the truth, no-pair runs counted as failures (GRM + QC):"); display(d.pivot(index="N_nominal", columns="n", values="frac_within_2x").round(2))
print("Median of the recall-adjusted estimate / true N_e among runs with at least one pair (biased LOW when few pairs are expected, because any estimate is capped at r x pairs):"); display(d.pivot(index="N_nominal", columns="n", values="median_N_adj_over_N").round(2))
print("CV of the recall-adjusted estimate (valid when expected pairs >= ~10):"); display(d.pivot(index="N_nominal", columns="n", values="cv_adj").where(d.pivot(index="N_nominal", columns="n", values="exp_k_obs") >= 10).round(2))
print("95% Poisson-interval coverage (GRM + QC, equal weights; fails when fewer than about 2 pairs are expected):"); display(d.pivot(index="N_nominal", columns="n", values="coverage_adj").round(3))
d1 = power[(power.kappa == "kappa = 1") & (power.scenario == "GRM + QC")]
print("Coverage with strong variance in family size (kappa = 1):"); display(d1.pivot(index="N_nominal", columns="n", values="coverage_adj").round(3))
print("Bias of the UNADJUSTED estimator N = n(n-1)/(2k) per scenario (median / true, N_e = 100,000, n = 2000):")
display(power[(power.N_nominal == 100000) & (power.n == 2000) & (power.kappa == "equal family weights")].set_index("scenario")[["median_N_unadj_over_N", "median_N_adj_over_N", "cv_adj"]].round(2))
print("Half-sibling contamination (GRM + QC, N_e = 100,000, n = 2000): median recall-adjusted N / true by half-sib pairs per FS pair")
display(hs_contam[(hs_contam.N_nominal == 100000) & (hs_contam.n == 2000) & (hs_contam.kappa == "equal family weights")].set_index("half_sib_pairs_per_FS_pair")[["median_N_adj_over_N", "cv_adj", "exp_k_obs"]].round(2))
""")
code("""
# Samples needed for a target CV of the population-size estimate.
# N_hat = r n(n-1)/(2k) is proportional to 1/k, and k ~ Poisson(E) with E = r n(n-1)/(2N). The CV of 1/k is larger than 1/sqrt(E) (0.41, not 0.30, at E = 11),
# so the expected number of pairs needed for each target CV is solved from the exact distribution (conditional on k >= 1; it reproduces the simulated CVs above:
# E = 15.5 -> 0.300, E = 96 -> 0.104).
from scipy.stats import poisson
from scipy.optimize import brentq
def cv_estimate(E):
    kmax = int(E + 12 * np.sqrt(E) + 60); k = np.arange(1, kmax); w = poisson.pmf(k, E); w = w / w.sum()
    m = (w / k).sum(); return np.sqrt((w / k ** 2).sum() - m ** 2) / m
CV_TARGETS = [0.45, 0.30, 0.20, 0.10]
E_FOR_CV = {c: brentq(lambda E: cv_estimate(E) - c, 7, 5000) for c in CV_TARGETS}
print("Expected observed pairs needed for each target CV:", {c: round(e, 1) for c, e in E_FOR_CV.items()})
rows = []
for sname, s in SCEN.items():
    for N_e in NE:
        for cv in CV_TARGETS:
            K = E_FOR_CV[cv]; n_need = int(np.ceil((1 + np.sqrt(1 + 8 * N_e * K / s["r"])) / 2))
            rows.append(dict(scenario=sname, N_e=N_e, target_CV=cv, expected_observed_pairs=round(K, 1), samples_needed=n_need))
need = pd.DataFrame(rows); need.to_csv(RES / "power_samples_needed.csv", index=False)
display(need[need.scenario.isin(["ideal", "GRM + QC"])].pivot_table(index=["scenario", "N_e"], columns="target_CV", values="samples_needed").round(0))
# AnoKin on the curve: n = 836 and N_e of about 87,000 (k = 4)
n_a, N_a = 836, 87258
for sname in ["ideal", "GRM + QC"]:
    E_a = SCEN[sname]["r"] * n_a * (n_a - 1) / 2 / N_a; print(f"AnoKin (n = 836, N_e ~ 87,000): expected observed pairs {E_a:.1f}, CV {cv_estimate(E_a):.2f} ({sname})")
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
gq = power[(power.kappa == "equal family weights") & (power.scenario == "GRM + QC")]
for N_e, g in gq.groupby("N_nominal"):
    ax[0].plot(g.n, g.exp_k_obs, marker="o", label=f"N_e = {int(N_e):,}")
    ax[1].plot(g.n, g.frac_within_2x, marker="o", label=f"N_e = {int(N_e):,}")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("Individuals genotyped (n)"); ax[0].set_ylabel("Expected observed full-sibling pairs"); ax[0].axhline(11, color="k", ls=":", lw=0.8)
ax[0].scatter([836], [SCEN["GRM + QC"]["r"] * 836 * 835 / 2 / 87258], marker="*", s=220, color="red", zorder=5, label="AnoKin"); ax[0].legend(fontsize=8); ax[0].set_title("Expected pairs (GRM + QC)")
ax[1].set_xscale("log"); ax[1].set_xlabel("n"); ax[1].set_ylabel("fraction of runs with N-hat within 2x of N_e"); ax[1].set_ylim(0, 1.02); ax[1].set_title("Reliability (GRM + QC; no-pair runs count as failures)")
d2 = power[(power.N_nominal == 100000) & (power.kappa == "equal family weights")]
for sname, g in d2.groupby("scenario"):
    ax[2].plot(g.n, g.median_N_unadj_over_N, marker="o", label=sname)
ax[2].axhline(1, color="k", lw=0.8); ax[2].set_xscale("log"); ax[2].set_xlabel("n"); ax[2].set_ylabel("median unadjusted N-hat / true N_e"); ax[2].legend(fontsize=7); ax[2].set_title("Bias of N = n(n-1)/(2k) at N_e = 100,000")
plt.tight_layout(); plt.savefig(RES / "fig_power_sample_size.png", dpi=150, bbox_inches="tight"); plt.show()
""")

md("""
## 2. Sim 4: dispersal kernel recovery in the AnoKin sampling frame

**Frame.** The 128 real AnoKin households (835 genotyped mosquitoes), about 5 km by 4 km. A sibling is observable if it ends up within 0.3 km of a house, and is then located at that house
(sampling effort is treated as even across houses).

**Kernels.** Siblings disperse independently from a common natal origin (uniform over the frame plus a 3 km margin) with a radial displacement from: a Gaussian kernel (Rayleigh radius, per-axis sigma),
an exponential kernel, or a fat-tailed Lomax kernel (shape 1.5), each at three scales chosen so the mean displacement is about 0.4, 0.8 and 1.3 km (Lomax: 0.3, 0.6 and 1.0 km). The observed quantity is
the distance between the two sibling locations. Pairs with a sibling outside the frame are unobservable, so the observable distance distribution is truncated by the edge.

**Questions.** How accurately does the sample mean of k sibling distances recover the *true* (untruncated) mean sibling distance, how large is the edge effect, what are the confidence intervals worth,
how many pairs are needed to tell kernel shapes apart, and what do false pairs do?
""")
code("""
m = pd.read_csv(DATA / "master_metadata.csv").drop_duplicates("sample_id")
gcols = pd.read_csv(DATA / "geno_dropout_filtered.csv", nrows=1, index_col=0).columns
m = m[m.sample_id.isin(gcols)].dropna(subset=["latitude", "longitude"])
lat0 = m.latitude.mean(); kx = 111.32 * np.cos(np.radians(lat0)); ky = 110.57
XY = np.c_[(m.longitude - m.longitude.mean()) * kx, (m.latitude - m.latitude.mean()) * ky]
H, cnt_h = np.unique(np.round(XY, 3), axis=0, return_counts=True)
tree = cKDTree(H); CATCH = 0.30
lo_, hi_ = H.min(0) - 3.0, H.max(0) + 3.0
print(f"{len(H)} houses, {len(m)} samples; box {hi_[0]-lo_[0]:.1f} x {hi_[1]-lo_[1]:.1f} km; mean inter-house distance {pdist(H).mean():.2f} km")

def radial(kind, scale, size, rng):
    if kind == "Gaussian": return rng.rayleigh(scale, size)
    if kind == "exponential": return rng.exponential(scale, size)
    u = rng.random(size); return scale * ((1 - u) ** (-1 / 1.5) - 1)                # Lomax, shape 1.5, mean 2 x scale

def displace(kind, scale, n, rng):
    r = radial(kind, scale, n, rng); th = rng.uniform(0, 2 * np.pi, n); return np.c_[r * np.cos(th), r * np.sin(th)]

KERNELS = {("Gaussian", 0.3): 0.3, ("Gaussian", 0.6): 0.6, ("Gaussian", 1.0): 1.0,
           ("exponential", 0.4): 0.4, ("exponential", 0.8): 0.8, ("exponential", 1.3): 1.3,
           ("fat-tailed", 0.15): 0.15, ("fat-tailed", 0.3): 0.3, ("fat-tailed", 0.5): 0.5}
KIND = {"Gaussian": "Gaussian", "exponential": "exponential", "fat-tailed": "fat"}
POOL, TRUE_MEAN, OBS_MEAN, FRAC = {}, {}, {}, {}
for (kind, sc), scale in KERNELS.items():
    d0 = np.linalg.norm(displace(KIND[kind], scale, 300_000, rng) - displace(KIND[kind], scale, 300_000, rng), axis=1)
    TRUE_MEAN[(kind, sc)] = d0.mean()                                                   # untruncated mean sibling distance
    pool, tot, kept = [], 0, 0
    while kept < 40_000 and tot < 12_000_000:
        n_ = 1_000_000
        o = rng.uniform(lo_, hi_, size=(n_, 2))
        a_ = o + displace(KIND[kind], scale, n_, rng); b_ = o + displace(KIND[kind], scale, n_, rng)
        da, ia = tree.query(a_); db, ib = tree.query(b_)
        ok = (da < CATCH) & (db < CATCH)
        pool.append(np.maximum(np.linalg.norm(H[ia[ok]] - H[ib[ok]], axis=1), 0.03)); kept += ok.sum(); tot += n_
    POOL[(kind, sc)] = np.concatenate(pool); OBS_MEAN[(kind, sc)] = POOL[(kind, sc)].mean(); FRAC[(kind, sc)] = kept / tot
frame = pd.DataFrame([dict(kernel=k[0], scale=k[1], true_mean_km=TRUE_MEAN[k], observable_mean_km=OBS_MEAN[k], edge_effect=OBS_MEAN[k] / TRUE_MEAN[k] - 1, observable_pool=len(POOL[k])) for k in KERNELS])
display(frame.round(3)); frame.round(4).to_csv(RES / "power_dispersal_frame.csv", index=False)
""")
code("""
# Recovering the mean sibling distance from k observed pairs
KS = [4, 10, 20, 50]; RR = 1500
rows = []
for key in KERNELS:
    pool = POOL[key]
    for k in KS:
        idx = rng.integers(0, len(pool), size=(RR, k)); d = pool[idx]
        est = d.mean(1)
        # bootstrap 95% CI of the mean (200 resamples per replicate)
        rs = rng.integers(0, k, size=(RR, 200, k)); bm = np.take_along_axis(d[:, None, :].repeat(200, 1), rs, axis=2).mean(2)
        lo, hi = np.percentile(bm, 2.5, axis=1), np.percentile(bm, 97.5, axis=1)
        rows.append(dict(kernel=key[0], scale=key[1], k=k, true_mean=TRUE_MEAN[key], observable_mean=OBS_MEAN[key],
                         rel_bias_vs_true=(est.mean() - TRUE_MEAN[key]) / TRUE_MEAN[key], rel_rmse_vs_true=np.sqrt(np.mean((est - TRUE_MEAN[key]) ** 2)) / TRUE_MEAN[key],
                         cv_of_estimate=est.std() / est.mean(), coverage_of_observable_mean=np.mean((lo <= OBS_MEAN[key]) & (OBS_MEAN[key] <= hi)),
                         ci_halfwidth_rel=np.median((hi - lo) / 2 / est), frac_ci_within_25pct=np.mean((hi - lo) / 2 / est <= 0.25)))
rec = pd.DataFrame(rows); rec.round(4).to_csv(RES / "power_dispersal_recovery.csv", index=False)
print("Relative RMSE of the estimated mean sibling distance (vs the true untruncated mean), by number of pairs k:")
display(rec.pivot_table(index=["kernel", "scale"], columns="k", values="rel_rmse_vs_true").round(2))
print("Bootstrap 95% CI coverage of the observable mean:"); display(rec.pivot_table(index=["kernel", "scale"], columns="k", values="coverage_of_observable_mean").round(2))
print("Median CI half-width / estimate:"); display(rec.pivot_table(index=["kernel", "scale"], columns="k", values="ci_halfwidth_rel").round(2))
""")
md("""
### Frame-aware estimation

The naive sample mean is biased low by the edge effect above, and no number of pairs removes that bias. A frame-aware estimator instead compares the observed distances with the distribution that each
candidate kernel and scale would produce *inside the same frame* (simulated on a grid of scales, 14 per kernel family, with the same houses and catchments), by maximum likelihood on the binned distances.
The estimated kernel scale is converted to the true (untruncated) mean sibling distance. Choosing the best of the three families by likelihood (all have one parameter) also gives the kernel shape.
""")
code("""
BINS = np.r_[0, np.arange(0.1, 8.0, 0.1), 60.0]
GRID = {"Gaussian": np.geomspace(0.12, 1.6, 14), "exponential": np.geomspace(0.15, 2.4, 14), "fat-tailed": np.geomspace(0.06, 1.0, 14)}
def make_pool(kind, scale, target=25_000, max_draws=8_000_000):
    pool, kept, tot = [], 0, 0
    while kept < target and tot < max_draws:
        n_ = 1_000_000; o = rng.uniform(lo_, hi_, size=(n_, 2))
        a_ = o + displace(KIND[kind], scale, n_, rng); b_ = o + displace(KIND[kind], scale, n_, rng)
        da, ia = tree.query(a_); db, ib = tree.query(b_); ok = (da < CATCH) & (db < CATCH)
        pool.append(np.maximum(np.linalg.norm(H[ia[ok]] - H[ib[ok]], axis=1), 0.03)); kept += ok.sum(); tot += n_
    return np.concatenate(pool)
LOGD, GMEAN = {}, {}
for kind, scales in GRID.items():
    L, M_ = [], []
    for sc in scales:
        pl = make_pool(kind, sc); cnt = np.bincount(np.digitize(pl, BINS) - 1, minlength=len(BINS) - 1).astype(float)
        L.append(np.log((cnt + 0.5) / (cnt.sum() + 0.5 * len(cnt))))
        M_.append(np.linalg.norm(displace(KIND[kind], sc, 100_000, rng) - displace(KIND[kind], sc, 100_000, rng), axis=1).mean())
    LOGD[kind] = np.array(L); GMEAN[kind] = np.array(M_)
KINDS = list(GRID)
def fit(dists):
    # dists: (R, k). Returns, per family, the best grid index and its log-likelihood for each replicate.
    b = np.digitize(dists, BINS) - 1
    ll = {kd: LOGD[kd][:, b].sum(-1) for kd in KINDS}                # (nodes, R)
    best = {kd: (ll[kd].argmax(0), ll[kd].max(0)) for kd in KINDS}
    return best
rows, conf = [], []
for key in KERNELS:
    kind = key[0]; pool = POOL[key]
    for k in KS:
        d = pool[rng.integers(0, len(pool), size=(300, k))]
        best = fit(d)
        est_known = GMEAN[kind][best[kind][0]]                                        # family known
        stack = np.stack([best[kd][1] for kd in KINDS]); pick = stack.argmax(0)         # family chosen by likelihood
        est_sel = np.array([GMEAN[KINDS[pk]][best[KINDS[pk]][0][i]] for i, pk in enumerate(pick)])
        naive = d.mean(1); tm = TRUE_MEAN[key]
        for nm, e in [("naive sample mean", naive), ("frame-aware, family known", est_known), ("frame-aware, family chosen by likelihood", est_sel)]:
            rows.append(dict(kernel=kind, scale=key[1], k=k, method=nm, true_mean=tm, median_rel_error=np.median((e - tm) / tm), rel_rmse=np.sqrt(np.mean((e - tm) ** 2)) / tm, frac_within_25pct=np.mean(np.abs(e - tm) / tm <= 0.25)))
        conf.append(dict(kernel=kind, scale=key[1], k=k, accuracy=np.mean(np.array(KINDS)[pick] == kind), **{f"chosen_{kd}": np.mean(np.array(KINDS)[pick] == kd) for kd in KINDS}))
fa = pd.DataFrame(rows); ident = pd.DataFrame(conf)
fa.round(4).to_csv(RES / "power_dispersal_frame_aware.csv", index=False); ident.round(4).to_csv(RES / "power_dispersal_shape.csv", index=False)
print("Relative RMSE of the estimated true mean sibling distance (median over the 9 kernels):")
display(fa.pivot_table(index="method", columns="k", values="rel_rmse", aggfunc="median").round(2))
print("Fraction of estimates within 25% of the truth (median over the 9 kernels):")
display(fa.pivot_table(index="method", columns="k", values="frac_within_25pct", aggfunc="median").round(2))
print("Frame-aware, family known: relative RMSE by kernel and k:"); display(fa[fa.method == "frame-aware, family known"].pivot_table(index=["kernel", "scale"], columns="k", values="rel_rmse").round(2))
print("Kernel family identified correctly (likelihood), by true kernel and k:"); display(ident.pivot_table(index=["kernel", "scale"], columns="k", values="accuracy").round(2))
""")
md("""
### Application to AnoKin's sibling pairs

The observed mean distance of AnoKin's full-sibling-level pairs (0.81 km, notebook 06) is an *observable* mean: pairs with a sibling beyond the edge of the frame are invisible, so the true mean sibling distance is
expected to be larger. The frame-aware likelihood below gives, for each kernel family, the maximum-likelihood true mean sibling distance and a grid-limited 95% likelihood interval (log-likelihood within 1.92 of the maximum),
for all 4 FS-level pairs, the 3 not in adjacent wells, and the 2 that pass both the plate-position and heterozygosity checks (notebook 05).
""")
code("""
def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, [la1, lo1, la2, lo2]); a_ = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a_))
kp = pd.read_csv(DATA / "kin_pairs.csv"); fs = kp[kp.relationship == "FS"].copy()
fs["dist_km"] = np.maximum(hav(fs.latitude_1.values, fs.longitude_1.values, fs.latitude_2.values, fs.longitude_2.values), 0.03)
rows = []
for label, mask in [("all 4 FS-level pairs", np.ones(len(fs), bool)), ("3 pairs not in adjacent wells", ~fs.adjacent_wells.values), ("2 pairs passing both plate and heterozygosity checks", ~fs.artefact_suspect.values)]:
    d = fs.dist_km.values[mask]; b = np.digitize(d, BINS) - 1; best_ll = {}
    for kd in KINDS:
        ll = LOGD[kd][:, b].sum(-1); i = ll.argmax(); inside = ll >= ll.max() - 1.92; best_ll[kd] = ll.max()
        rows.append(dict(pairs=label, k=len(d), observed_mean_km=d.mean(), family=kd, mle_true_mean_km=GMEAN[kd][i], interval_low=GMEAN[kd][inside].min(), interval_high=GMEAN[kd][inside].max(),
                         interval_hits_grid_end=bool(inside[-1]), max_loglik=ll.max()))
    for r in rows[-3:]: r["delta_loglik_vs_best"] = r["max_loglik"] - max(best_ll.values())
app = pd.DataFrame(rows); display(app.round(3)); app.round(4).to_csv(RES / "power_dispersal_anokin.csv", index=False)
""")

code("""
# False pairs: a fraction f of the pairs called as siblings are not siblings (their distance is that of a random pair of observed individuals); k = 10 pairs
w_h = cnt_h / cnt_h.sum()
def random_pair_dist(n):
    i = rng.choice(len(H), n, p=w_h); j = rng.choice(len(H), n, p=w_h); return np.maximum(np.linalg.norm(H[i] - H[j], axis=1), 0.03)
rows = []
for key in [("Gaussian", 0.6), ("exponential", 0.8), ("fat-tailed", 0.3)]:
    pool = POOL[key]
    for f in (0.0, 0.1, 0.25, 0.5):
        for k in (10, 50):
            n_false = rng.binomial(k, f, RR); est = np.array([np.concatenate([pool[rng.integers(0, len(pool), k - nf)], random_pair_dist(nf)]).mean() for nf in n_false])
            rows.append(dict(kernel=key[0], scale=key[1], false_pair_fraction=f, k=k, rel_bias_vs_true=(est.mean() - TRUE_MEAN[key]) / TRUE_MEAN[key], rel_bias_vs_observable=(est.mean() - OBS_MEAN[key]) / OBS_MEAN[key], rel_rmse_vs_true=np.sqrt(np.mean((est - TRUE_MEAN[key]) ** 2)) / TRUE_MEAN[key]))
fp = pd.DataFrame(rows); fp.round(4).to_csv(RES / "power_dispersal_false_pairs.csv", index=False)
print("Relative bias of the naive mean sibling distance vs the observable mean (isolates the effect of false pairs), k = 10:"); display(fp[fp.k == 10].pivot_table(index=["kernel", "scale"], columns="false_pair_fraction", values="rel_bias_vs_observable").round(2))
print(f"Mean distance of a random pair of observed individuals: {random_pair_dist(200000).mean():.2f} km")
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
for (kind, sc), g in rec.groupby(["kernel", "scale"]):
    ax[0].plot(g.k, g.rel_rmse_vs_true, marker="o", label=f"{kind} {sc}")
ax[0].set_xscale("log"); ax[0].set_xlabel("sibling pairs observed (k)"); ax[0].set_ylabel("relative RMSE of mean sibling distance"); ax[0].axhline(0.25, color="k", ls=":", lw=0.8); ax[0].legend(fontsize=6, ncol=3); ax[0].set_title("Accuracy of the mean sibling distance")
ax[1].bar(range(len(frame)), frame.edge_effect, color=["C0"] * 3 + ["C1"] * 3 + ["C2"] * 3); ax[1].set_xticks(range(len(frame))); ax[1].set_xticklabels([f"{r.kernel[:4]} {r.scale}" for r in frame.itertuples()], rotation=60, ha="right", fontsize=8)
ax[1].set_ylabel("observable mean / true mean - 1"); ax[1].set_title("Edge effect of the finite frame"); ax[1].axhline(0, color="k", lw=0.8)
for kd, g in ident.groupby("kernel"): ax[2].plot(sorted(g.k.unique()), g.groupby("k").accuracy.mean().values, marker="o", label=kd)
ax[2].axhline(1 / 3, color="grey", ls=":", lw=0.8); ax[2].set_xscale("log"); ax[2].set_xlabel("sibling pairs observed (k)"); ax[2].set_ylabel("kernel family identified correctly"); ax[2].set_ylim(0, 1.02); ax[2].legend(fontsize=8); ax[2].set_title("Kernel shape recovery (likelihood, in-frame)")
plt.tight_layout(); plt.savefig(RES / "fig_power_dispersal.png", dpi=150, bbox_inches="tight"); plt.show()
""")

md("""
## 3. Sim 5: samples and sibling pairs needed to estimate dispersal

Sim 4 gave the precision of the dispersal estimate for 4 to 50 pairs. Here the same simulated pools and likelihood are run up to 200 pairs (400 replicates per kernel and pair number) to answer two design questions.

1. **How many pairs, and then how many mosquitoes?** The number of pairs needed for a target precision is read off the error curves (nine kernels: Gaussian, exponential and fat-tailed, three scales each). It is converted to samples with the same detection model as Sim 3,
   expected observed pairs E = r n (n - 1) / (2 N_e), with the observed count Poisson(E), so that the target number of pairs is reached with 80% probability. The targets are the relative RMSE of the *mean* sibling distance (which depends on the kernel's tail), of the *median* sibling distance (robust to the tail), and correct identification of the kernel family.
   Two estimators are compared: frame-aware with the family known, and frame-aware with the family chosen by likelihood (the realistic case).
2. **Does the size of the sampling frame matter?** Sub-frames are made from the houses within 1.5 or 2.0 km of the centroid (76 and 101 of the 128 houses). A frame twice as wide with the same kernel is equivalent to the same frame with a kernel half the size, which is covered by the nine kernels.

Assumptions as in Sim 4 (independent sibling displacement from a shared natal origin, even effort across houses, full-sibling pairs only, no false pairs). N_e is the size of the population from which the sampled mosquitoes are drawn.
""")
code("""
# Extended sweep over the number of sibling pairs k: same pools and frame-aware likelihood as above, up to k = 200.
# Two targets: the mean sibling distance (depends on the tail of the kernel) and the median sibling distance (robust to the tail).
KS2 = [4, 6, 8, 10, 15, 20, 30, 50, 75, 100, 150, 200]; R2 = 400
pair_dist = lambda kd, sc, n=150_000: np.linalg.norm(displace(KIND[kd], sc, n, rng) - displace(KIND[kd], sc, n, rng), axis=1)
GMED = {kd: np.array([np.median(pair_dist(kd, sc)) for sc in GRID[kd]]) for kd in GRID}                      # true median sibling distance at each grid node
TRUE_MED = {key: np.median(pair_dist(key[0], key[1], 300_000)) for key in KERNELS}
rows, conf = [], []
for key in KERNELS:
    kind = key[0]; pool = POOL[key]
    for k in KS2:
        d = pool[rng.integers(0, len(pool), size=(R2, k))]
        best = fit(d)
        stack = np.stack([best[kd][1] for kd in KINDS]); pick = stack.argmax(0)
        for qty, G, truth in [("mean", GMEAN, TRUE_MEAN[key]), ("median", GMED, TRUE_MED[key])]:
            est_known = G[kind][best[kind][0]]
            est_sel = np.array([G[KINDS[pk]][best[KINDS[pk]][0][i]] for i, pk in enumerate(pick)])
            naive = d.mean(1) if qty == "mean" else np.median(d, axis=1)
            for nm, e in [("naive sample " + qty, naive), ("frame-aware, family known", est_known), ("frame-aware, family chosen by likelihood", est_sel)]:
                rows.append(dict(kernel=kind, scale=key[1], k=k, quantity=qty, method=nm.replace("naive sample median", "naive sample mean").replace("naive sample mean", "naive sample"), true_value=truth,
                                 median_rel_error=np.median((e - truth) / truth), rel_rmse=np.sqrt(np.mean((e - truth) ** 2)) / truth,
                                 frac_within_25pct=np.mean(np.abs(e - truth) / truth <= 0.25), frac_within_50pct=np.mean(np.abs(e - truth) / truth <= 0.50)))
        conf.append(dict(kernel=kind, scale=key[1], k=k, accuracy=np.mean(np.array(KINDS)[pick] == kind)))
ext = pd.DataFrame(rows); ext_id = pd.DataFrame(conf)
ext.round(4).to_csv(RES / "power_dispersal_pairs_extended.csv", index=False); ext_id.round(4).to_csv(RES / "power_dispersal_shape_extended.csv", index=False)
for qty in ("mean", "median"):
    e_ = ext[ext.quantity == qty]
    print(f"Median over the 9 kernels, relative RMSE of the true {qty} sibling distance:"); display(e_.pivot_table(index="method", columns="k", values="rel_rmse", aggfunc="median").round(2))
    print(f"Median over the 9 kernels, fraction of estimates of the {qty} within 25% of the truth:"); display(e_.pivot_table(index="method", columns="k", values="frac_within_25pct", aggfunc="median").round(2))
print("Kernel family identified correctly (likelihood), median over kernels, and for the worst kernel:")
display(pd.concat([ext_id.pivot_table(columns="k", values="accuracy", aggfunc="median").rename(index={"accuracy": "median"}), ext_id.pivot_table(columns="k", values="accuracy", aggfunc="min").rename(index={"accuracy": "worst kernel"})]).round(2))
""")
code("""
# Pairs needed: smallest k (log-linear interpolation of a monotone envelope) at which a target is met, per kernel, then median and worst case over the 9 kernels
def k_needed(ks, v, target, below):
    v = np.minimum.accumulate(v) if below else np.maximum.accumulate(v)
    ok = np.where(v <= target)[0] if below else np.where(v >= target)[0]
    if len(ok) == 0: return np.inf
    i = ok[0]
    if i == 0: return float(ks[0])
    x0, x1 = np.log(ks[i - 1]), np.log(ks[i]); y0, y1 = v[i - 1], v[i]
    return float(np.exp(x0 + (target - y0) / (y1 - y0) * (x1 - x0)))
TARGETS = [("mean distance, relative RMSE <= 0.30", "mean", 0.30), ("mean distance, relative RMSE <= 0.20", "mean", 0.20),
           ("median distance, relative RMSE <= 0.30", "median", 0.30), ("median distance, relative RMSE <= 0.20", "median", 0.20), ("median distance, relative RMSE <= 0.15", "median", 0.15),
           ("kernel family identified in >= 80%", "id", 0.80), ("kernel family identified in >= 90%", "id", 0.90)]
rows = []
for label, qty, tgt in TARGETS:
    for method in (["frame-aware, family known", "frame-aware, family chosen by likelihood", "naive sample"] if qty != "id" else ["likelihood"]):
        ks_ = []
        for key in KERNELS:
            if qty != "id":
                g = ext[(ext.kernel == key[0]) & (ext.scale == key[1]) & (ext.method == method) & (ext.quantity == qty)].sort_values("k"); ks_.append(k_needed(g.k.values, g.rel_rmse.values, tgt, True))
            else:
                g = ext_id[(ext_id.kernel == key[0]) & (ext_id.scale == key[1])].sort_values("k"); ks_.append(k_needed(g.k.values, g.accuracy.values, tgt, False))
        ks_ = np.array(ks_)
        rows.append(dict(target=label, method=method, pairs_median_kernel=np.median(ks_), pairs_worst_kernel=ks_.max(), pairs_best_kernel=ks_.min(), n_kernels_not_reached=int(np.isinf(ks_).sum())))
kneed = pd.DataFrame(rows); kneed.round(1).to_csv(RES / "power_dispersal_pairs_needed.csv", index=False)
display(kneed.round(1))
""")
code("""
# From pairs to samples. Expected pairs E = r n (n-1) / (2 N_e); the number of observed pairs is Poisson(E), so P(observed >= k) >= 0.8 needs E = Gamma(k, 1) quantile 0.8
from scipy.stats import gamma
def n_for_E(E, N_e, r): return int(np.ceil((1 + np.sqrt(1 + 8 * N_e * E / r)) / 2))
rows = []
for (label, method, k_med, k_worst) in [(r.target, r.method, r.pairs_median_kernel, r.pairs_worst_kernel) for r in kneed.itertuples() if r.method in ("frame-aware, family chosen by likelihood", "likelihood")]:
    for which, k in [("median kernel", k_med), ("worst kernel", k_worst)]:
        if not np.isfinite(k): continue
        kk = int(np.ceil(k))
        for sname in ["ideal", "GRM + QC"]:
            for N_e in NE:
                rows.append(dict(target=label, kernel_case=which, pairs_needed=kk, scenario=sname, N_e=N_e,
                                 samples_expected=n_for_E(kk, N_e, SCEN[sname]["r"]), samples_80pct=n_for_E(gamma.ppf(0.8, kk), N_e, SCEN[sname]["r"])))
snd = pd.DataFrame(rows); snd.to_csv(RES / "power_dispersal_samples_needed.csv", index=False)
sel = snd[(snd.scenario == "GRM + QC") & (snd.kernel_case == "median kernel")]
print("Samples needed (GRM + QC; family chosen by likelihood; median kernel; 80% chance of reaching the pair count):"); display(sel.pivot_table(index=["target", "pairs_needed"], columns="N_e", values="samples_80pct").round(0))
sel = snd[(snd.scenario == "GRM + QC") & (snd.kernel_case == "worst kernel")]
print("Same, worst kernel:"); display(sel.pivot_table(index=["target", "pairs_needed"], columns="N_e", values="samples_80pct").round(0))
""")
code("""
# The same conversions across the plausible range of N for AnoKin: the 95% limits of the full-sibling CKMR estimate (34,080 and 320,251), the point estimate (87,258),
# the round figure of 100,000 and the clean-pair estimate (174,515). Dispersal targets use the 80% Poisson criterion; the CV rows use the expected pair count.
NE_ANOKIN = [34_080, 87_258, 100_000, 174_515, 320_251]; r_q = SCEN["GRM + QC"]["r"]
rows = []
for r in kneed.itertuples():
    if r.method not in ("frame-aware, family chosen by likelihood", "likelihood"): continue
    for which, k in [("median kernel", r.pairs_median_kernel), ("worst kernel", r.pairs_worst_kernel)]:
        if not np.isfinite(k): continue
        kk = int(np.ceil(k))
        for N_e in NE_ANOKIN:
            rows.append(dict(target=r.target, kernel_case=which, pairs_needed=kk, N_e=N_e, samples_80pct=n_for_E(gamma.ppf(0.8, kk), N_e, r_q)))
for cv in CV_TARGETS:
    for N_e in NE_ANOKIN:
        rows.append(dict(target=f"population size, CV {cv:.2f}", kernel_case="n/a", pairs_needed=round(E_FOR_CV[cv], 1), N_e=N_e, samples_80pct=n_for_E(E_FOR_CV[cv], N_e, r_q)))
snd_a = pd.DataFrame(rows); snd_a.to_csv(RES / "power_samples_needed_anokin_range.csv", index=False)
display(snd_a[snd_a.kernel_case.isin(["median kernel", "n/a"])].pivot_table(index=["target", "pairs_needed"], columns="N_e", values="samples_80pct").round(0))
""")
code("""
# Frame design: sub-frames made of the houses within a given radius of the centroid. (A frame twice as wide with the same kernel is equivalent to the same frame with a kernel half the size, which is already in the nine kernels above.)
# Pools use an origin box of frame + a scale-dependent margin; retention rho = P(sibling also observed | one sibling observed) uses the 3 km margin of the main analysis.
def make_frame(Hf, catch):
    return dict(H=Hf, tree=cKDTree(Hf), catch=catch)
def draw_pool(fr, kind, scale, target, margin, max_draws=24_000_000, chunk=1_000_000):
    lo, hi = fr["H"].min(0) - margin, fr["H"].max(0) + margin
    pool, kept, a_obs, tot = [], 0, 0, 0
    while kept < target and tot < max_draws:
        o = rng.uniform(lo, hi, size=(chunk, 2)); a_ = o + displace(KIND[kind], scale, chunk, rng); b_ = o + displace(KIND[kind], scale, chunk, rng)
        da, ia = fr["tree"].query(a_); db, ib = fr["tree"].query(b_); oka = da < fr["catch"]; ok = oka & (db < fr["catch"])
        pool.append(np.maximum(np.linalg.norm(fr["H"][ia[ok]] - fr["H"][ib[ok]], axis=1), 0.03)); kept += ok.sum(); a_obs += oka.sum(); tot += chunk
    return np.concatenate(pool), kept / max(a_obs, 1), kept / tot
GRID_F = {"Gaussian": np.geomspace(0.12, 1.6, 9), "exponential": np.geomspace(0.15, 2.4, 9), "fat-tailed": np.geomspace(0.06, 1.0, 9)}
PD_F = {kd: [pair_dist(kd, sc) for sc in sc_] for kd, sc_ in GRID_F.items()}
GM_F = {kd: np.array([p_.mean() for p_ in v]) for kd, v in PD_F.items()}; GD_F = {kd: np.array([np.median(p_) for p_ in v]) for kd, v in PD_F.items()}
def frame_study(name, fr, ks=(10, 20, 50, 100), reps=300):
    LD = {}
    for kd, sc_ in GRID_F.items():
        L = []
        for sc in sc_:
            pl, _, _ = draw_pool(fr, kd, sc, 12_000, margin=min(3.0, (5.0 if kd == "fat-tailed" else 4.0) * sc + 0.5))
            cnt = np.bincount(np.digitize(pl, BINS) - 1, minlength=len(BINS) - 1).astype(float); L.append(np.log((cnt + 0.5) / (cnt.sum() + 0.5 * len(cnt))))
        LD[kd] = np.array(L)
    out = []
    for key in [("Gaussian", 0.6), ("exponential", 0.8), ("fat-tailed", 0.3)]:
        kind = key[0]; pool, rho, frac = draw_pool(fr, kind, key[1], 20_000, margin=3.0); tm = TRUE_MEAN[key]
        for k in ks:
            d = pool[rng.integers(0, len(pool), size=(reps, k))]; b = np.digitize(d, BINS) - 1
            ll = {kd: LD[kd][:, b].sum(-1) for kd in KINDS}; est_known = GM_F[kind][ll[kind].argmax(0)]
            pick = np.stack([ll[kd].max(0) for kd in KINDS]).argmax(0)
            est_sel = np.array([GM_F[KINDS[pk]][ll[KINDS[pk]][:, i].argmax()] for i, pk in enumerate(pick)])
            est_med_sel = np.array([GD_F[KINDS[pk]][ll[KINDS[pk]][:, i].argmax()] for i, pk in enumerate(pick)]); tmd = TRUE_MED[key]
            out.append(dict(frame=name, houses=len(fr["H"]), width_km=np.ptp(fr["H"][:, 0]), height_km=np.ptp(fr["H"][:, 1]), kernel=kind, scale=key[1], true_mean=tm, observable_mean=pool.mean(), edge_effect=pool.mean() / tm - 1,
                            retention=rho, k=k, rel_rmse_known=np.sqrt(np.mean((est_known - tm) ** 2)) / tm, rel_rmse_chosen=np.sqrt(np.mean((est_sel - tm) ** 2)) / tm, rel_rmse_naive=np.sqrt(np.mean((d.mean(1) - tm) ** 2)) / tm,
                            rel_rmse_median_chosen=np.sqrt(np.mean((est_med_sel - tmd) ** 2)) / tmd, id_accuracy=np.mean(np.array(KINDS)[pick] == kind)))
    return out
ctr = H.mean(0); rad = np.linalg.norm(H - ctr, axis=1)
FRAMES = [("central 1.5 km", make_frame(H[rad <= 1.5], CATCH)), ("central 2.0 km", make_frame(H[rad <= 2.0], CATCH)), ("AnoKin frame", make_frame(H, CATCH))]
rows = []
for name, fr in FRAMES:
    print(f"{name}: {len(fr['H'])} houses", flush=True); rows += frame_study(name, fr)
frames = pd.DataFrame(rows); frames.round(4).to_csv(RES / "power_dispersal_frames.csv", index=False)
print("Frame-aware relative RMSE of the true mean (family known; mean over the 3 kernels):"); display(frames.pivot_table(index="frame", columns="k", values="rel_rmse_known").loc[[n for n, _ in FRAMES]].round(2))
print("Frame-aware relative RMSE (family chosen by likelihood):"); display(frames.pivot_table(index="frame", columns="k", values="rel_rmse_chosen").loc[[n for n, _ in FRAMES]].round(2))
print("Frame-aware relative RMSE of the true median (family chosen by likelihood):"); display(frames.pivot_table(index="frame", columns="k", values="rel_rmse_median_chosen").loc[[n for n, _ in FRAMES]].round(2))
print("Kernel family identified correctly:"); display(frames.pivot_table(index="frame", columns="k", values="id_accuracy").loc[[n for n, _ in FRAMES]].round(2))
print("Edge effect (observable mean / true mean - 1) and retention (P(sibling also observed | one observed)):"); display(frames[frames.k == 20].pivot_table(index="frame", columns="kernel", values=["edge_effect", "retention"]).loc[[n for n, _ in FRAMES]].round(2))
""")

md("""
## Sim 6: reconstructing the whole distribution of sibling distances

Estimating the median sibling distance is not the same as describing dispersal. The aim is the whole distribution of sibling distances (the dispersal kernel): how many siblings stay close, how many go far, and how heavy the tail is.
We use the same houses, catchments and frame-aware likelihood as Sim 4-5, and compare the *true* untruncated sibling-distance distribution of each of the nine kernels with the distribution implied by the fitted kernel
(family known, or chosen by likelihood). The error is the Kolmogorov-Smirnov (KS) distance, the largest gap between the two cumulative distributions (0.05 means the cumulative distribution is within five percentage points everywhere),
and the error of five quantiles; the naive empirical distribution of the observed distances is shown for comparison up to 200 pairs. Here the scale is refined between grid nodes (parabola through the log-likelihood profile),
because the 22% grid steps of Sim 4-5 would otherwise set a floor on the KS distance.
""")
code("""
# Sim 6: reconstructing the whole distribution of sibling distances (the dispersal kernel), not just its median.
# Truth: the untruncated sibling-distance distribution of each of the 9 kernels. Estimate: the distribution implied by the fitted kernel (scale from the frame-aware likelihood; family known or chosen by likelihood),
# compared with the naive empirical distribution of the observed distances. Error = Kolmogorov-Smirnov distance (largest gap between the two cumulative distributions) and the error of five quantiles.
pair_dist = lambda kd, sc, n=150_000: np.linalg.norm(displace(KIND[kd], sc, n, rng) - displace(KIND[kd], sc, n, rng), axis=1)
XS = np.geomspace(0.02, 40, 500); QS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
def cdf_q(d):
    s = np.sort(d); return np.searchsorted(s, XS) / len(s), np.quantile(d, QS)
NODE_F, NODE_Q = {}, {}
for kd, sc_ in GRID.items():
    out = [cdf_q(pair_dist(kd, sc, 200_000)) for sc in sc_]
    NODE_F[kd] = np.array([o[0] for o in out]); NODE_Q[kd] = np.array([o[1] for o in out])
TRUE_F, TRUE_Q = {}, {}
for key in KERNELS: TRUE_F[key], TRUE_Q[key] = cdf_q(pair_dist(key[0], key[1], 400_000))
def interp_est(table, ll, node_best):
    # table: (nodes, X). ll: (nodes, R) log-likelihood profile. Parabolic refinement of the best node in log-scale (nodes are geometric), then linear interpolation of the table.
    R = ll.shape[1]; i = node_best; j = np.clip(i, 1, ll.shape[0] - 2)
    l0, l1, l2 = ll[j - 1, np.arange(R)], ll[j, np.arange(R)], ll[j + 1, np.arange(R)]
    den = l0 - 2 * l1 + l2; off = np.where(den < -1e-9, 0.5 * (l0 - l2) / den, 0.0); off = np.clip(off, -1, 1)
    off = np.where((i == 0) | (i == ll.shape[0] - 1), 0.0, off)
    pos = np.clip(i + off, 0, ll.shape[0] - 1); lo = np.floor(pos).astype(int); lo = np.clip(lo, 0, ll.shape[0] - 2); w = (pos - lo)[:, None]
    return (1 - w) * table[lo] + w * table[lo + 1]
KS6 = [4, 6, 8, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 400, 600, 800]; R6 = 400
rows = []
for key in KERNELS:
    kind = key[0]; pool = POOL[key]
    for k in KS6:
        d = pool[rng.integers(0, len(pool), size=(R6, k))]
        b = np.digitize(d, BINS) - 1; LL = {kd: LOGD[kd][:, b].sum(-1) for kd in KINDS}; bi = {kd: LL[kd].argmax(0) for kd in KINDS}
        pick = np.stack([LL[kd].max(0) for kd in KINDS]).argmax(0)
        F_known, Q_known = interp_est(NODE_F[kind], LL[kind], bi[kind]), interp_est(NODE_Q[kind], LL[kind], bi[kind])
        FK = {kd: interp_est(NODE_F[kd], LL[kd], bi[kd]) for kd in KINDS}; QK = {kd: interp_est(NODE_Q[kd], LL[kd], bi[kd]) for kd in KINDS}
        F_sel = np.stack([FK[KINDS[pk]][i] for i, pk in enumerate(pick)]); Q_sel = np.stack([QK[KINDS[pk]][i] for i, pk in enumerate(pick)])
        cand = [("frame-aware, family known", F_known, Q_known), ("frame-aware, family chosen by likelihood", F_sel, Q_sel)]
        if k <= 200: cand = [("naive sample", (d[:, :, None] <= XS).mean(1), np.quantile(d, QS, axis=1).T)] + cand      # the naive comparator is shown up to 200 pairs
        for nm, F, Q in cand:
            ks = np.abs(F - TRUE_F[key]).max(1)
            rows.append(dict(kernel=kind, scale=key[1], k=k, method=nm, ks_mean=ks.mean(), ks_median=np.median(ks), frac_ks_le_010=np.mean(ks <= 0.10), frac_ks_le_005=np.mean(ks <= 0.05),
                             **{f"relerr_q{int(q * 100)}": np.sqrt(np.mean(((Q[:, j] - TRUE_Q[key][j]) / TRUE_Q[key][j]) ** 2)) for j, q in enumerate(QS)}))
dist6 = pd.DataFrame(rows); dist6.round(4).to_csv(RES / "power_dispersal_distribution.csv", index=False)
print("Mean KS distance between the estimated and true sibling-distance distributions (median over the 9 kernels):")
display(dist6.pivot_table(index="method", columns="k", values="ks_mean", aggfunc="median").round(3))
print("... and for the worst kernel:"); display(dist6.pivot_table(index="method", columns="k", values="ks_mean", aggfunc="max").round(3))
print("Relative RMSE of the 90th percentile (family chosen by likelihood; median and worst kernel):")
s_ = dist6[dist6.method == "frame-aware, family chosen by likelihood"]; display(pd.concat([s_.pivot_table(columns="k", values="relerr_q90", aggfunc="median").rename(index={"relerr_q90": "median"}), s_.pivot_table(columns="k", values="relerr_q90", aggfunc="max").rename(index={"relerr_q90": "worst"})]).round(2))
def k_needed_below(ks, v, target):
    v = np.minimum.accumulate(v); ok = np.where(v <= target)[0]
    if len(ok) == 0: return np.inf
    i = ok[0]
    if i == 0: return float(ks[0])
    x0, x1 = np.log(ks[i - 1]), np.log(ks[i]); y0, y1 = v[i - 1], v[i]; return float(np.exp(x0 + (target - y0) / (y1 - y0) * (x1 - x0)))
TG6 = [("whole distribution, mean KS distance <= 0.10", "ks_mean", 0.10), ("whole distribution, mean KS distance <= 0.05", "ks_mean", 0.05), ("90th percentile, relative RMSE <= 0.30", "relerr_q90", 0.30)]
need6 = []
for label, col, tgt in TG6:
    for method in ["frame-aware, family known", "frame-aware, family chosen by likelihood", "naive sample"]:
        ks_ = np.array([k_needed_below(np.sort(dist6[(dist6.kernel == key[0]) & (dist6.scale == key[1]) & (dist6.method == method)].k.values), dist6[(dist6.kernel == key[0]) & (dist6.scale == key[1]) & (dist6.method == method)].sort_values("k")[col].values, tgt) for key in KERNELS])
        need6.append(dict(target=label, method=method, pairs_median_kernel=np.median(ks_), pairs_worst_kernel=ks_.max(), n_kernels_not_reached=int(np.isinf(ks_).sum())))
need6 = pd.DataFrame(need6); need6.round(1).to_csv(RES / "power_dispersal_distribution_needed.csv", index=False); display(need6.round(1))
# Samples needed: pairs -> mosquitoes with the 80% Poisson criterion, across the plausible range of N for AnoKin
rows = []
for q in need6[need6.method == "frame-aware, family chosen by likelihood"].itertuples():
    for which, k in [("median kernel", q.pairs_median_kernel), ("worst kernel", q.pairs_worst_kernel)]:
        if not np.isfinite(k): continue
        kk = int(np.ceil(k))
        for N_e in NE_ANOKIN: rows.append(dict(target=q.target, kernel_case=which, pairs_needed=kk, N_e=N_e, samples_80pct=n_for_E(gamma.ppf(0.8, kk), N_e, SCEN["GRM + QC"]["r"])))
s6 = pd.DataFrame(rows); s6.to_csv(RES / "power_dispersal_distribution_samples.csv", index=False)
print("Mosquitoes to genotype (GRM + QC, family chosen by likelihood, 80% chance of reaching the number of pairs):")
display(s6.pivot_table(index=["target", "kernel_case", "pairs_needed"], columns="N_e", values="samples_80pct"))
""")
md("## Summary")
code("""
g = power[(power.N_nominal == 100000) & (power.kappa == "equal family weights") & (power.n == 2000)].set_index("scenario")
print("N_e = 100,000, n = 2000, equal family weights:"); display(g[["exp_k_obs", "p_zero", "median_N_unadj_over_N", "median_N_adj_over_N", "cv_adj"]].round(2))
nn = need[(need.scenario == "GRM + QC") & (need.N_e == 100000)].set_index("target_CV").samples_needed
print(f"Samples needed at N_e = 100,000 (GRM + QC): CV 0.45 -> {nn[0.45]:,}, 0.30 -> {nn[0.30]:,}, 0.20 -> {nn[0.20]:,}, 0.10 -> {nn[0.10]:,}")
fk = fa[fa.method == "frame-aware, family known"].groupby("k").rel_rmse.median(); nv = fa[fa.method == "naive sample mean"].groupby("k").rel_rmse.median()
print("Dispersal: median relative RMSE of the true mean sibling distance, frame-aware (family known) " + ", ".join(f"k={k}: {v:.2f}" for k, v in fk.items()) + "; naive " + ", ".join(f"k={k}: {v:.2f}" for k, v in nv.items()) + f"; edge effect {frame.edge_effect.min():.2f} to {frame.edge_effect.max():.2f}.")

sd = snd[(snd.scenario == "GRM + QC") & (snd.kernel_case == "median kernel")].set_index(["target", "N_e"]).samples_80pct
for t_ in ["median distance, relative RMSE <= 0.30", "median distance, relative RMSE <= 0.20", "kernel family identified in >= 80%", "mean distance, relative RMSE <= 0.20"]:
    print(f"Samples for {t_} (GRM + QC, median kernel, 80% chance): " + ", ".join(f"N_e = {n_:,}: {sd[(t_, n_)]:,}" for n_ in NE))
""")

nb = nbf.v4.new_notebook(cells=C)
nb.metadata = {"kernelspec": {"display_name": "AnoKin", "language": "python", "name": "anokin"}, "language_info": {"name": "python"}}
nbf.write(nb, "notebooks/12_ckmr_power_simulations.ipynb")
print("wrote notebook with", len(C), "cells")
