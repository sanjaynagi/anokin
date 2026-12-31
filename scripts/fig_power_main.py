"""Figure 5: sample size and CKMR precision. Top: dispersal (precision of the sibling-distance estimate against the number of pairs, reconstruction of the whole distribution, kernel-family identification, and genotyped
mosquitoes needed against population size). Bottom: population size (expected pairs, reliability, bias of the unadjusted estimator).
Run from the project root:  pixi run python scripts/fig_power_main.py
Inputs (notebook 12): results/power_sample_size.csv, power_dispersal_pairs_extended.csv, power_dispersal_shape_extended.csv, power_dispersal_samples_needed.csv, power_samples_needed.csv, power_dispersal_distribution.csv
Output: results/fig_power_main.{png,pdf}
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

FONT = next((f for f in ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"] if any(f == x.name for x in font_manager.fontManager.ttflist)), "DejaVu Sans")
mpl.rcParams.update({"font.family": FONT, "font.size": 6, "axes.linewidth": 0.5, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5, "axes.labelsize": 6,
                     "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "legend.fontsize": 5.6, "axes.titlesize": 6.5})
INK, MUTED = "#1f2937", "#6b7280"
BLUE, AMBER, RED, GREEN, PURPLE, GREY = "#1f6fa8", "#E69F00", "#C8442F", "#2a9d8f", "#8a5fb0", "#9aa5b1"
NECOL = {10_000: BLUE, 50_000: GREEN, 100_000: AMBER, 500_000: RED}

P = pd.read_csv("results/power_sample_size.csv"); P = P[P.kappa == "equal family weights"]
E = pd.read_csv("results/power_dispersal_pairs_extended.csv"); ID = pd.read_csv("results/power_dispersal_shape_extended.csv")
SN = pd.read_csv("results/power_dispersal_samples_needed.csv"); NEED = pd.read_csv("results/power_samples_needed.csv")
R_IBD2 = 0.880  # ped-sim IBD2 FS recall at matched dropout Dbar = 0.09 (0 FP)
DD = pd.read_csv("results/power_dispersal_distribution.csv")
from scipy.stats import gamma, poisson

def _n_for(E_, N_, r=R_IBD2):
    return np.ceil((1 + np.sqrt(1 + 8 * N_ * E_ / r)) / 2)

def _mu_for_cv(cv_t):
    lo, hi = 1.0, 200.0
    for _ in range(80):
        mid = (lo + hi) / 2
        k = np.arange(1, int(mid + 10 * np.sqrt(mid) + 50))
        pmf = poisson.pmf(k, mid); pmf /= pmf.sum()
        m1 = (pmf / k).sum(); m2 = (pmf / (k ** 2)).sum()
        if np.sqrt(m2 - m1 ** 2) / m1 > cv_t: lo = mid
        else: hi = mid
    return mid

def _ibd2_pop_stats(N_val, n_vals, r=R_IBD2):
    """Exact Poisson stats for IBD2 HMM (zero FP, recall r)."""
    exp_k, f2x, med_unadj = [], [], []
    for nv in n_vals:
        M = nv * (nv - 1) / 2
        mu = r * M / N_val
        exp_k.append(mu)
        k = np.arange(1, int(mu + 12 * np.sqrt(max(mu, 1.0)) + 50))
        pmf = poisson.pmf(k, mu)
        f2x.append(pmf[(k >= mu / 2) & (k <= 2 * mu)].sum())
        cdf = np.cumsum(pmf) / pmf.sum()
        k_med = k[np.searchsorted(cdf, 0.5)]
        med_unadj.append(M / (k_med * N_val))
    return np.array(exp_k), np.array(f2x), np.array(med_unadj)

fig = plt.figure(figsize=(7.2, 4.5), dpi=300)
gs = fig.add_gridspec(2, 12, hspace=0.5, wspace=2.2, left=0.065, right=0.985, top=0.965, bottom=0.105)
axes = np.empty((2, 4), dtype=object)
for i in range(4): axes[0, i] = fig.add_subplot(gs[0, 3 * i:3 * i + 3])
for i in range(3): axes[1, i] = fig.add_subplot(gs[1, 4 * i:4 * i + 4])
def ntick(ax):
    ax.set_xscale("log"); ax.set_xticks([500, 1000, 2000, 5000]); ax.set_xticklabels(["500", "1000", "2000", "5000"]); ax.minorticks_off()
def clean(ax, letter):
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(pad=1.5)
    ax.text(-0.2, 1.1, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="top", ha="left")

# ---- e: expected observed pairs (IBD2 HMM, recall = 0.88)
ax = axes[1, 0]; g = P[P.scenario == "GRM + QC"]; n_grid = np.array(sorted(g.n.unique()), float)
for N_e in [10_000, 50_000, 100_000, 500_000]:
    ek, _, _ = _ibd2_pop_stats(N_e, n_grid)
    ax.plot(n_grid, ek, marker="o", ms=2.2, lw=0.9, color=NECOL[N_e], label=f"{int(N_e):,}")
ax.scatter([836], [R_IBD2 * 836 * 835 / 2 / 102382], marker="*", s=34, color=INK, zorder=5, label="AnoKin (k=3)")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Mosquitoes genotyped (n)", labelpad=2); ax.set_ylabel("Expected full-sibling pairs", labelpad=2); ntick(ax)
ax.legend(title="Population size", title_fontsize=5.6, frameon=False, loc="upper left", handlelength=1.2, labelspacing=0.25, borderpad=0.2); clean(ax, "e")
ax.set_title("Pairs expected (IBD2 HMM, recall 0.88)", loc="left", pad=3, color=INK, fontweight="bold", fontsize=6.0)

# ---- f: reliability (IBD2 HMM, recall = 0.88)
ax = axes[1, 1]
for N_e in [10_000, 50_000, 100_000, 500_000]:
    _, f2x, _ = _ibd2_pop_stats(N_e, n_grid)
    ax.plot(n_grid, f2x, marker="o", ms=2.2, lw=0.9, color=NECOL[N_e])
ntick(ax); ax.set_xscale("log"); ax.set_ylim(0, 1.03); ax.set_xlabel("Mosquitoes genotyped (n)", labelpad=2); ax.set_ylabel("Runs with N within 2x of truth", labelpad=2); clean(ax, "f")
ax.set_title("Population size is within 2x", loc="left", pad=3, color=INK, fontweight="bold", fontsize=6.3)

# ---- g: bias of the unadjusted estimator
ax = axes[1, 2]; d2 = P[P.N_nominal == 100_000]
_, _, med_ibd2 = _ibd2_pop_stats(100_000, n_grid)
SC = {"ideal": (GREY, "Ideal"), "WGS-level thresholds": (GREEN, "True kinship"), "GRM + QC": (BLUE, "GRM + QC"), "GRM, no QC": (AMBER, "GRM, no QC"), "raw KING-robust (original)": (RED, "Raw KING-robust")}
for sname, (c, lab) in SC.items():
    d = d2[d2.scenario == sname]; ax.plot(d.n, d.median_N_unadj_over_N, marker="o", ms=2.2, lw=0.9, color=c, label=lab)
    if sname == "ideal":
        ax.plot(n_grid, med_ibd2, marker="s", ms=2.2, lw=1.0, ls="--", color=PURPLE, label="IBD2 HMM")
ax.axhline(1, color=INK, lw=0.5); ntick(ax); ax.set_xscale("log"); ax.set_xlabel("Mosquitoes genotyped (n)", labelpad=2); ax.set_ylabel("Median unadjusted estimate / truth", labelpad=2)
ax.legend(frameon=False, loc="upper left", handlelength=1.2, labelspacing=0.25, borderpad=0.2); clean(ax, "g")
ax.set_title("Bias at N = 100,000", loc="left", pad=3, color=INK, fontweight="bold", fontsize=6.3)

# ---- a: dispersal precision against pairs
ax = axes[0, 0]
def line(m, qty, color, label, agg="median", ls="-"):
    d = E[(E.method == m) & (E.quantity == qty)].groupby("k").rel_rmse; v = getattr(d, agg)()
    ax.plot(v.index, v.values, color=color, lw=1.0, ls=ls, label=label)
line("naive sample", "mean", GREY, "Naive mean")
line("frame-aware, family chosen by likelihood", "mean", RED, "Frame-aware mean")
line("frame-aware, family chosen by likelihood", "median", BLUE, "Frame-aware median")
line("frame-aware, family chosen by likelihood", "median", BLUE, "  worst of 9 kernels", agg="max", ls="--")
for t_ in (0.30, 0.20): ax.axhline(t_, color=MUTED, lw=0.4, ls=":")
ax.set_xscale("log"); ax.set_xlim(4, 200); ax.set_ylim(0, 1.0); ax.set_xlabel("Sibling pairs observed", labelpad=2); ax.set_ylabel("Relative RMSE of distance", labelpad=2)
ax.set_xticks([4, 10, 20, 50, 100, 200]); ax.set_xticklabels(["4", "10", "20", "50", "100", "200"])
ax.scatter([4], [0.0], s=0)  # keep axis
ax.legend(frameon=False, loc="upper right", handlelength=1.2, labelspacing=0.25, borderpad=0.2); clean(ax, "a")
ax.set_title("Sibling-distance precision", loc="left", pad=3, color=INK, fontweight="bold", fontsize=6.3)
ax.text(0.03, 0.04, "solid: median of 9 kernels", transform=ax.transAxes, fontsize=5.2, color=MUTED)

# ---- b: whole-distribution reconstruction (KS distance) against pairs
ax = axes[0, 1]
def ksline(method, agg, color, label, ls="-"):
    v = DD[DD.method == method].groupby("k").ks_mean; v = getattr(v, agg)()
    ax.plot(v.index, v.values, color=color, lw=1.0, ls=ls, label=label)
ksline("naive sample", "median", GREY, "Naive sample")
ksline("frame-aware, family chosen by likelihood", "median", BLUE, "Frame-aware (median kernel)")
ksline("frame-aware, family chosen by likelihood", "max", BLUE, "  worst of 9 kernels", ls="--")
for t_ in (0.10, 0.05): ax.axhline(t_, color=MUTED, lw=0.4, ls=":")
ax.set_xscale("log"); ax.set_xlim(4, 800); ax.set_ylim(0, 0.55); ax.set_xticks([4, 10, 40, 100, 400, 800]); ax.set_xticklabels(["4", "10", "40", "100", "400", "800"]); ax.minorticks_off()
ax.set_xlabel("Sibling pairs observed", labelpad=2); ax.set_ylabel("KS distance, whole distribution", labelpad=2)
ax.legend(frameon=False, loc="upper right", handlelength=1.2, labelspacing=0.25, borderpad=0.2); clean(ax, "b")
ax.set_title("Distribution recovery", loc="left", pad=3, color=INK, fontweight="bold", fontsize=6.3)

# ---- c: kernel-family identification
ax = axes[0, 2]
ks = sorted(ID.k.unique()); med = ID.groupby("k").accuracy.median(); lo = ID.groupby("k").accuracy.min()
ax.plot(ks, med.values, color=BLUE, lw=1.0, label="Median of 9 kernels"); ax.plot(ks, lo.values, color=BLUE, lw=1.0, ls="--", label="Worst of 9 kernels"); ax.legend(frameon=False, loc="upper left", handlelength=1.4, labelspacing=0.25, borderpad=0.2)
ax.axhline(0.8, color=MUTED, lw=0.4, ls=":"); ax.axhline(1 / 3, color=MUTED, lw=0.4, ls=":"); ax.text(200, 1 / 3 + 0.015, "chance", fontsize=5.2, color=MUTED, ha="right", va="bottom")
ax.set_xscale("log"); ax.set_xlim(4, 200); ax.set_ylim(0, 1.03); ax.set_xticks([4, 10, 20, 50, 100, 200]); ax.set_xticklabels(["4", "10", "20", "50", "100", "200"])
ax.set_xlabel("Sibling pairs observed", labelpad=2); ax.set_ylabel("Kernel family identified", labelpad=2); clean(ax, "c")
ax.set_title("Kernel-shape recovery", loc="left", pad=3, color=INK, fontweight="bold", fontsize=6.3)

# ---- samples needed against population size (IBD2 HMM, recall = 0.88, k = 3 95% CI)
ax = axes[0, 3]
NG = np.array(sorted(SN.N_e.unique()), float)
LINES = [
    (20,  BLUE,   "-",  "Median distance, 30% error"),
    (65,  BLUE,   "--", "Median distance, 20% error"),
    (43,  PURPLE, "-",  "Kernel family, 80% correct"),
    (145, RED,    "-",  "Mean distance, 20% error"),
    (40,  GREEN,  "-",  "Distribution, KS 0.10"),
    (126, GREEN,  "--", "Distribution, KS 0.05"),
]
for kk, c, ls, lab in LINES:
    ax.plot(NG, _n_for(gamma.ppf(0.8, kk), NG), color=c, ls=ls, lw=1.0, marker="o", ms=2.2, label=lab)
ax.plot(NG, _n_for(_mu_for_cv(0.30), NG), color=GREY, lw=1.0, ls="-", marker="o", ms=2.2, label="Population size, CV 0.30")
ax.axvspan(35033, 496461, color=GREY, alpha=0.16, lw=0, zorder=0)
ax.axhline(836, color=INK, lw=0.5, ls=":"); ax.text(5.5e5, 836 * 0.93, "AnoKin (836)", fontsize=5.2, color=INK, va="top", ha="right")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Population size", labelpad=2); ax.set_ylabel("Mosquitoes to genotype", labelpad=2)
ax.legend(frameon=False, loc="upper left", handlelength=1.4, labelspacing=0.22, borderpad=0.1, fontsize=5.0); clean(ax, "d")
ax.set_xticks([1e4, 1e5]); ax.set_xticklabels(["10,000", "100,000"]); ax.set_yticks([1000, 10000]); ax.set_yticklabels(["1,000", "10,000"]); ax.set_ylim(500, 150_000); ax.minorticks_off(); ax.set_title("Samples needed for dispersal", loc="left", pad=3, color=INK, fontweight="bold", fontsize=6.3)
for a_ in axes[1, :3]: ntick(a_)
fig.savefig("results/fig_power_main.png", dpi=600, bbox_inches="tight", pad_inches=0.06); fig.savefig("results/fig_power_main.pdf", bbox_inches="tight", pad_inches=0.06)
