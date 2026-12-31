"""Supplementary Figure 8: validation of the 3-state diploid GP HMM (helixx.ancibd_gp_ibd2).

Panels:
  a  ped-sim ground-truth recovery under AnoKin-matched allelic dropout (Dbar = 0.09, Bayes GP).
  b  Real-data validation in 464 Siaya Af1 Kenyan WGS samples (107,416 pairs): DArTseq-equivalent
     sites with simulated Dbar = 0.09 dropout (Bayes GP) vs thinned WGS (~35k SNPs) IBD2 length.

Output: results/fig_ibd2_bench.{png,pdf}
"""
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

FONT = next(
    (
        f
        for f in ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
        if any(f == x.name for x in font_manager.fontManager.ttflist)
    ),
    "DejaVu Sans",
)
mpl.rcParams.update(
    {
        "font.family": FONT,
        "font.size": 6.2,
        "axes.linewidth": 0.55,
        "xtick.labelsize": 5.6,
        "ytick.labelsize": 5.6,
        "axes.labelsize": 6.2,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

INK = "#1f2937"
MUTED = "#4b5563"
BLUE = "#1f6fa8"
AMBER = "#E69F00"
SLATE = "#6b7a8c"
IBD2_COL = "#123c69"
TEAL = "#2a9d8f"


def main():
    ped = pd.read_csv(Path("results/ibd2_pedsim_pairs.csv"))
    siaya = pd.read_csv(Path("results/ibd2_siaya_pairs.csv"))

    fig, (axa, axb) = plt.subplots(
        1, 2, figsize=(6.8, 3.05), dpi=300, facecolor="white",
        gridspec_kw=dict(left=0.08, right=0.985, top=0.90, bottom=0.155, wspace=0.25),
    )

    # a: ped-sim recovery
    axa.plot([0, 345], [0, 345], color=MUTED, lw=0.65, ls=(0, (3, 2)), zorder=0)
    ped_cols = {
        "po": TEAL, "fs": "#4a90c2", "hs": "#d9a066",
        "grandparent": "#d9a066", "avuncular": "#d9a066", "cousin1": "#94a3b8",
    }
    for rel, col in ped_cols.items():
        sub = ped[ped.rel == rel]
        axa.scatter(sub.true_ibd1, sub.call_ibd1, s=11, facecolors="none", edgecolors=col,
                    lw=0.5, alpha=0.65, zorder=2, rasterized=True)
    fs_ped = ped[ped.rel == "fs"]
    axa.scatter(fs_ped.true_ibd2, fs_ped.call_ibd2, s=13, c=IBD2_COL, edgecolor="white",
                lw=0.25, alpha=0.88, zorder=4, rasterized=True)
    r_fs1 = np.corrcoef(fs_ped.true_ibd1, fs_ped.call_ibd1)[0, 1]
    r_fs2 = np.corrcoef(fs_ped.true_ibd2, fs_ped.call_ibd2)[0, 1]
    axa.text(
        0.03, 0.97,
        f"ped-sim ($\\bar{{D}}$ = 0.09, Bayes GP)\n"
        f"FS IBD≥1: r = {r_fs1:.3f} (det. 100%)\n"
        f"FS IBD2:  r = {r_fs2:.3f} (det. 88.0%)\n"
        f"UNR FP:   0 / 592,275\n"
        f"Non-FS IBD2 FP: 0 / 1,050",
        transform=axa.transAxes, ha="left", va="top",
        fontsize=5.2, color=INK, linespacing=1.24,
    )
    axa.legend(
        handles=[
            Line2D([], [], marker="o", ls="", ms=4.0, mfc=IBD2_COL, mec="white", mew=0.25, label="FS IBD2"),
            Line2D([], [], marker="o", ls="", ms=3.8, mfc="none", mec="#4a90c2", mew=0.65, label="FS IBD≥1"),
            Line2D([], [], marker="o", ls="", ms=3.8, mfc="none", mec=TEAL, mew=0.65, label="PO IBD≥1"),
            Line2D([], [], marker="o", ls="", ms=3.8, mfc="none", mec="#d9a066", mew=0.65, label="2nd IBD≥1"),
            Line2D([], [], marker="o", ls="", ms=3.8, mfc="none", mec="#94a3b8", mew=0.65, label="C1 IBD≥1"),
        ],
        loc="lower right", frameon=False, fontsize=4.9,
        handletextpad=0.35, borderpad=0.1, labelspacing=0.28,
    )
    axa.set_xlim(-8, 350)
    axa.set_ylim(-8, 350)
    axa.set_xlabel("True total IBD (ped-sim, cM)")
    axa.set_ylabel("Called total IBD (ancibd_gp_ibd2, cM)")
    axa.spines[["top", "right"]].set_visible(False)

    # b: Siaya Kenyan WGS validation
    sc = siaya[siaya.cls != "UNR"].copy()
    is_wgs_fs = sc.wgs_win_ibd2 >= 0.02
    fs_k1 = sc[is_wgs_fs & (sc.cls == "1st")]
    fs_km = sc[is_wgs_fs & (sc.cls != "1st")]
    non_fs = sc[~is_wgs_fs]

    axb.plot([0, 225], [0, 225], color=MUTED, lw=0.65, ls=(0, (3, 2)), zorder=0)
    axb.scatter(non_fs.wgs_ibd2, non_fs.dart_drop_ibd2, s=18, facecolors="none",
                edgecolors=SLATE, lw=0.7, zorder=2, label=f"Non-FS (0/{len(non_fs)} called)")
    axb.scatter(fs_k1.wgs_ibd2, fs_k1.dart_drop_ibd2, s=16, c=BLUE, edgecolor="white",
                lw=0.25, alpha=0.86, zorder=3, label=f"FS, KING ≥ 0.177 (n={len(fs_k1)})")
    axb.scatter(fs_km.wgs_ibd2, fs_km.dart_drop_ibd2, s=30, c=AMBER, edgecolor=INK,
                lw=0.5, marker="^", zorder=5, label=f"FS, KING < 0.177 (n={len(fs_km)})")

    rho_wgs = spearmanr(sc.dart_drop_ibd2, sc.wgs_ibd2)[0]
    rho_win = spearmanr(sc.dart_drop_ibd2, sc.wgs_win_ibd2)[0]
    det_fs = (sc.loc[is_wgs_fs, "dart_drop_ibd2"] > 0).mean() * 100
    det_km = (fs_km.dart_drop_ibd2 > 0).sum()
    axb.text(
        0.03, 0.97,
        f"Siaya WGS (464 samples, 107k pairs)\n"
        f"ρ = {rho_wgs:.3f} (vs WGS ~35k)\n"
        f"ρ = {rho_win:.3f} (vs WGS windows)\n"
        f"FS recall: {det_fs:.1f}% ({det_km}/{len(fs_km)} KING-missed)\n"
        f"Non-FS FP: 0/{len(non_fs)} · UNR FP: 0/107,222",
        transform=axb.transAxes, ha="left", va="top",
        fontsize=5.15, color=INK, linespacing=1.24,
    )
    axb.legend(loc="lower right", frameon=False, fontsize=4.85,
               handletextpad=0.35, borderpad=0.1, labelspacing=0.3)
    axb.set_xlim(-6, 225)
    axb.set_ylim(-6, 225)
    axb.set_xlabel("WGS (~35k SNPs) called IBD2 (cM)")
    axb.set_ylabel("DArTseq-eq ($\\bar{D}$ = 0.09) called IBD2 (cM)")
    axb.spines[["top", "right"]].set_visible(False)

    fig.text(0.015, 0.96, "a", fontsize=9.5, fontweight="bold", va="top", color=INK)
    fig.text(0.515, 0.96, "b", fontsize=9.5, fontweight="bold", va="top", color=INK)

    fig.savefig("results/fig_ibd2_bench.png", dpi=400, facecolor="white")
    fig.savefig("results/fig_ibd2_bench.pdf", facecolor="white")
    print("Wrote results/fig_ibd2_bench.{png,pdf}")


if __name__ == "__main__":
    main()
