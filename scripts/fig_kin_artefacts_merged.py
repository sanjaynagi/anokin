"""Publication-ready merged Figure 3: spatial/artefact checks + diploid HMM IBD validation.

5-panel layout (7.2 x 5.25 in):
  a  Map of close-kin pairs over satellite imagery (3 clean FS, 1 excess-het pair, 5 flagged 2nd-degree).
  b  Adjacent-well enrichment vs both overall (0.75%) and same-day plating (6.0%) chance rates.
  c  Per-sample heterozygosity relative to Hardy-Weinberg (n = 836; 6 flagged > 1.2x).
  d  3-state diploid HMM posterior tracks (2RL & 3RL; published inversions shaded) for the 4 FS-level
     pairs and top flagged 2nd-degree pair (helixx.ancibd_gp_ibd2, Bayes dropout GP).
  e  Total called IBD>=1 vs IBD2 (cM) for AnoKin candidate pairs over ped-sim reference clouds.

Output: results/fig_kin_ibd.{png,pdf}
"""
import argparse
import json
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image, ImageEnhance

warnings.filterwarnings("ignore")

DEFAULT_DATA = Path("results")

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
        "font.size": 6.0,
        "axes.linewidth": 0.5,
        "xtick.labelsize": 5.3,
        "ytick.labelsize": 5.3,
        "axes.labelsize": 5.9,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "xtick.major.width": 0.45,
        "ytick.major.width": 0.45,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# Unified palette across every panel
INK = "#1f2937"
MUTED = "#4b5563"
FRAME = "#cbd5e1"
BLUE = "#1f6fa8"       # clean FS
AMBER = "#E69F00"      # adj.-well FS (914830 x 915332)
ORANGE = "#d95f02"     # excess-het pair (915794 x 917698)
RED = "#C8442F"        # flagged 2nd-degree
SLATE = "#6b7a8c"      # 3rd-degree
IBD2_COL = "#123c69"   # P(IBD2) track
IBD1_COL = "#7aaed6"   # P(IBD1) track
TEAL = "#2a9d8f"       # sim PO
INV_BG = "#e2e6eb"

SATELLITE = True
INV_BANDS = {
    "2RL": [(18.12, 29.46), (25.46, 29.45), (29.52, 39.36)],
    "3RL": [(2.22, 12.23), (21.36, 34.10), (57.22, 76.88)],
}
INV_LABELS = {
    "2RL": [("2Rt/a/h", 28.7)],
    "3RL": [("3Ra", 7.2), ("3Rb", 27.7), ("3La", 67.1)],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out-prefix", type=Path, default=Path("results/fig_kin_ibd"))
    args = ap.parse_args()
    dd = args.data_dir

    kp = pd.read_csv("data/kin_pairs.csv")
    meta = pd.read_csv("data/master_metadata.csv").drop_duplicates("sample_id")
    G = pd.read_csv("data/geno_dropout_filtered.csv", index_col=0)
    meta = meta[meta.sample_id.isin(G.columns)].dropna(subset=["latitude", "longitude"])
    houses = meta.groupby([meta.latitude.round(5), meta.longitude.round(5)]).size().reset_index(name="n")

    A = G.values.astype(float)
    p = np.nanmean(A, axis=1) / 2
    HE = np.mean(2 * p * (1 - p))
    het = pd.Series(np.nansum(A == 1, axis=0) / np.maximum((~np.isnan(A)).sum(0), 1) / HE, index=G.columns)
    flag = het[het > 1.2]

    tracks = np.load(dd / "ibd2_anokin_tracks.npz")
    ak_pairs = pd.read_csv(dd / "ibd2_anokin_pairs.csv")
    ped = pd.read_csv(dd / "ibd2_pedsim_pairs.csv")

    fig = plt.figure(figsize=(7.2, 5.25), dpi=300, facecolor="white")

    # ==================================================================
    # TOP ROW: a (Map) | b (Adjacent wells) | c (Heterozygosity)
    # ==================================================================
    gs_top = fig.add_gridspec(
        1, 3, width_ratios=[1.82, 0.92, 1.12],
        left=0.052, right=0.985, top=0.945, bottom=0.59, wspace=0.30,
    )

    # ---- a: Map ----
    axa = fig.add_subplot(gs_top[0])
    axa.set_facecolor("#f7f8f6")
    XL, XR, YB, YT = 34.162, 34.2165, 0.0655, 0.1075
    if SATELLITE:
        sat = json.load(open("spatial/satellite_kanyaboli.json"))
        im = Image.open("spatial/satellite_kanyaboli.png").convert("RGB")
        fx = lambda lon: (lon - sat["west"]) / (sat["east"] - sat["west"]) * im.width
        fy = lambda lat: (sat["north"] - lat) / (sat["north"] - sat["south"]) * im.height
        im = im.crop((int(fx(XL)), int(fy(YT)), int(fx(XR)) + 1, int(fy(YB)) + 1)).convert("L")
        im = ImageEnhance.Contrast(im).enhance(0.8).point(lambda v: 150 + v * 0.42).convert("RGB")
        axa.imshow(np.asarray(im), extent=(XL, XR, YB, YT), origin="upper", interpolation="lanczos", zorder=0)
        HOUSE, HEDGE = "white", "#6b7280"
    else:
        HOUSE, HEDGE = "#c3cbd3", "white"

    axa.scatter(houses.longitude, houses.latitude, s=4.5 + 0.85 * houses.n,
                c=HOUSE, edgecolor=HEDGE, linewidth=0.28, alpha=0.9, zorder=2)

    fs = kp[kp.relationship == "FS"]
    sd = kp[kp.relationship == "2nd"]
    ASP = 1 / np.cos(np.radians(0.09))

    def _d2seg(pt, a, b):
        pt, a, b = (np.array([q[0] / ASP, q[1]]) for q in (pt, a, b))
        ab = b - a
        s = np.clip(np.dot(pt - a, ab) / np.dot(ab, ab), 0, 1)
        return np.linalg.norm(pt - (a + s * ab))

    all_pairs = [((r.longitude_1, r.latitude_1), (r.longitude_2, r.latitude_2)) for r in pd.concat([fs, sd]).itertuples()]
    for r in sd.itertuples():
        axa.plot([r.longitude_1, r.longitude_2], [r.latitude_1, r.latitude_2],
                 color=RED, lw=0.75, ls=(0, (2.2, 1.4)), alpha=0.92, zorder=3)

    for r in fs.itertuples():
        if not r.excess_het:
            col, mk, sz = BLUE, "o", 19
        else:
            col, mk, sz = ORANGE, "^", 24
        axa.plot([r.longitude_1, r.longitude_2], [r.latitude_1, r.latitude_2],
                 color=col, lw=1.65, solid_capstyle="round", zorder=4)
        a_, b_ = (r.longitude_1, r.latitude_1), (r.longitude_2, r.latitude_2)
        for lon, lat in (a_, b_):
            axa.scatter([lon], [lat], s=sz, c=col, marker=mk, edgecolor=INK, linewidth=0.45, zorder=5)
        mid = np.array([(a_[0] + b_[0]) / 2, (a_[1] + b_[1]) / 2])
        v = np.array([(b_[0] - a_[0]) / ASP, b_[1] - a_[1]])
        nrm = np.array([-v[1], v[0]]) / np.linalg.norm(v)
        best = None
        for side in (1, -1):
            c_ = mid + side * 0.0029 * np.array([nrm[0] * ASP, nrm[1]])
            others = [s_ for s_ in all_pairs if s_ != (a_, b_)]
            clear = min(_d2seg(c_, *s_) for s_ in others)
            clear = min(clear, min(np.hypot((c_[0] - h.longitude) / ASP, c_[1] - h.latitude) for h in houses.itertuples()) * 0.6)
            if best is None or clear > best[0]:
                best = (clear, c_)
        axa.text(best[1][0], best[1][1], f"{r.kinship:.2f}", fontsize=5.2, color=INK, fontweight="bold",
                 ha="center", va="center", zorder=6, path_effects=[pe.withStroke(linewidth=1.5, foreground="white")])

    axa.set_xlim(XL, XR)
    axa.set_ylim(YB, YT)
    axa.set_aspect(ASP, adjustable="box")
    axa.set_xticks([34.17, 34.18, 34.19, 34.20, 34.21])
    axa.set_yticks([0.07, 0.08, 0.09, 0.10])
    axa.grid(color="white", linewidth=0.3, alpha=0.5, zorder=0.6)
    axa.set_xticklabels([f"{v:.2f}°E" for v in axa.get_xticks()], color=MUTED)
    axa.set_yticklabels([f"{v:.2f}°N" for v in axa.get_yticks()], color=MUTED)
    for sp in axa.spines.values():
        sp.set_color(FRAME)
    axa.text(0.99, 0.025, "Numbers: GRM kinship · Imagery: Esri", transform=axa.transAxes,
             fontsize=4.4, color=MUTED, ha="right", va="bottom",
             path_effects=[pe.withStroke(linewidth=1.2, foreground="white")])
    axa.legend(
        handles=[
            Line2D([], [], color=BLUE, marker="o", ms=3.5, mec=INK, mew=0.35, lw=1.4, label="Full sibling (3)"),
            Line2D([], [], color=ORANGE, marker="^", ms=3.8, mec=INK, mew=0.35, lw=1.4, label="Excess het (1)"),
            Line2D([], [], color=RED, lw=0.85, ls=(0, (2.2, 1.4)), label="Flagged 2nd (5)"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, -0.145), ncol=3,
        fontsize=4.85, frameon=False, handlelength=1.6, columnspacing=1.1, labelspacing=0.3, borderaxespad=0,
    )

    # ---- b: Adjacent-well enrichment (overall + same-day null!) ----
    axb = fig.add_subplot(gs_top[1])
    cls = [
        ("FS\n(all)", 1, 4, "p = 0.03\n(same-day\np = 0.17)"),
        ("2nd\ndegree", 5, 5, "p = 2×10$^{-11}$"),
        ("3rd\ndegree", 7, 62, "p = 5×10$^{-7}$\n(weighted\np = 4×10$^{-6}$)"),
    ]
    x = np.arange(3)
    obs = [100 * a / b for _, a, b, _ in cls]
    axb.axhline(0.75, color=MUTED, lw=0.65, ls=(0, (3, 2)), zorder=1)
    axb.axhline(6.01, color=BLUE, lw=0.75, ls=(0, (1.2, 1.2)), zorder=1, alpha=0.8)
    axb.text(2.48, 0.75 + 1.8, "all: 0.75%", fontsize=4.5, color=MUTED, ha="left", va="bottom")
    axb.text(2.48, 6.01 + 1.8, "same-day:\n6.0%", fontsize=4.5, color=BLUE, ha="left", va="bottom", linespacing=1.05)

    axb.bar(x, obs, width=0.58, color=[BLUE, RED, "#9aa7b4"], edgecolor=INK, linewidth=0.4, zorder=2)
    for xi, (_, a, b, pv), o in zip(x, cls, obs):
        top = o >= 90
        axb.text(xi, o - 3.5 if top else o + 2.2, f"{a}/{b}",
                 ha="center", va="top" if top else "bottom",
                 fontsize=5.4, fontweight="bold", color="white" if top else INK)
        axb.text(xi, o + 2.5 if top else o + 11.5, pv,
                 ha="center", va="bottom", fontsize=4.45, color=MUTED, linespacing=1.05)
    axb.set_ylim(0, 108)
    axb.set_xlim(-0.58, 3.42)
    axb.set_xticks(x)
    axb.set_xticklabels([c[0] for c in cls], fontsize=5.2)
    axb.set_yticks([0, 25, 50, 75, 100])
    axb.set_ylabel("Pairs in adjacent wells (%)")
    axb.spines[["top", "right"]].set_visible(False)

    # ---- c: Heterozygosity histogram ----
    axc = fig.add_subplot(gs_top[2])
    bins = np.linspace(0.45, 1.28, 42)
    axc.hist(het[het <= 1.2], bins=bins, color="#9aa7b4", edgecolor="white", linewidth=0.25)
    axc.set_xlim(0.45, 2.15)
    ymax = axc.get_ylim()[1]
    axc.axvline(1.2, color=MUTED, lw=0.65, ls=(0, (3, 2)))
    axc.text(1.185, ymax * 0.96, "1.2×", fontsize=4.6, color=MUTED, ha="right", va="top")

    # Label all 6 excess-het samples in a non-crossing staircase
    flag_sorted = flag.sort_values()
    flag_meta = {
        "ep0000915630": ("H6 · 915630 · 1.28× (2nd)",     (1.225, ymax * 0.74)),
        "ep0000915627": ("H5 · 915627 · 1.31× (3× 2nd)",  (1.260, ymax * 0.62)),
        "ep0000915142": ("H4 · 915142 · 1.38× (6× 3rd)",  (1.305, ymax * 0.50)),
        "ep0000919824": ("H3 · 919824 · 1.44× (2nd/3rd)", (1.355, ymax * 0.38)),
        "ep0000915794": ("H2 · 915794 · 1.70× (EX1 hub)", (1.410, ymax * 0.26)),
        "ep0000917567": ("H1 · 917567 · 1.84× (2nd hub)", (1.485, ymax * 0.14)),
    }
    axc.scatter(flag_sorted.values, np.full(len(flag_sorted), ymax * 0.045),
                s=16, c=ORANGE, edgecolor=INK, linewidth=0.45, zorder=5, clip_on=False)
    for sid_, v in flag_sorted.items():
        if sid_ in flag_meta:
            txt, xy_txt = flag_meta[sid_]
            axc.annotate(
                txt, xy=(v, ymax * 0.056), xytext=xy_txt,
                ha="left", va="bottom", fontsize=3.75, color=INK,
                bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.9),
                arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.4, shrinkA=0.5, shrinkB=1),
                zorder=5,
            )
    axc.set_xlabel("Heterozygosity relative to HWE")
    axc.set_ylabel("Samples")
    axc.spines[["top", "right"]].set_visible(False)
    axc.text(0.98, 0.96, f"{len(flag)} / {len(het)} > 1.2×\nmedian {het.median():.2f}×",
             transform=axc.transAxes, fontsize=4.8, color=INK, va="top", ha="right", linespacing=1.15)

    # ==================================================================
    # BOTTOM ROW: d (Diploid HMM tracks, 5 rows) | e (IBD>=1 vs IBD2)
    # ==================================================================
    track_meta = [
        ("FS_clean_1", "FS1 · 915423 × 916899\nFull sib · GRM 0.30", "247 / 30 cM", BLUE),
        ("FS_adj",     "FS2 · 915332 × 914830\nFull sib · GRM 0.23*", "198 / 45 cM", BLUE),
        ("FS_clean_2", "FS3 · 915455 × 846123\nFull sib · GRM 0.22", "164 / 53 cM", BLUE),
        ("FS_xhet",    "EX1 · 917698 × H2 (915794)\nHet 1.70× · GRM 0.38", "288 / 0 cM", ORANGE),
        ("2nd_flag",   "H5 × H3 (915627 × 919824)\nFlagged 2nd · GRM 0.16", "0 / 0 cM", RED),
    ]
    gs_d = fig.add_gridspec(
        len(track_meta), 2, width_ratios=[103.0, 85.0],
        left=0.205, right=0.658, top=0.415, bottom=0.085,
        wspace=0.035, hspace=0.20,
    )
    pos_2 = tracks["pos_2RL"] / 1e6
    pos_3 = tracks["pos_3RL"] / 1e6

    for r_idx, (key, label, cmlab, tag_col) in enumerate(track_meta):
        for c_idx, (chrom, xp, xmax) in enumerate([("2RL", pos_2, 103.0), ("3RL", pos_3, 85.0)]):
            ax = fig.add_subplot(gs_d[r_idx, c_idx])
            ax.set_facecolor("#f9fafb")
            for s, e in INV_BANDS[chrom]:
                ax.axvspan(s, e, color=INV_BG, lw=0, zorder=0, alpha=0.85)
            post = tracks[f"{key}_{chrom}_post"]
            p2 = post[:, 2]
            p12 = post[:, 1] + post[:, 2]
            ax.fill_between(xp, 0, p2, color=IBD2_COL, lw=0, zorder=2, rasterized=True)
            ax.fill_between(xp, p2, p12, color=IBD1_COL, lw=0, zorder=1, rasterized=True)
            ax.set_xlim(0, xmax)
            ax.set_ylim(0, 1.04)
            ax.set_yticks([0, 1] if c_idx == 0 else [])
            if c_idx == 0:
                ax.set_yticklabels(["0", "1"], fontsize=4.5, color=MUTED)
            ax.tick_params(axis="y", length=1.3, pad=1.2)
            for sp in ax.spines.values():
                sp.set_color(FRAME)
                sp.set_linewidth(0.45)

            if r_idx == 0:
                ax.text(0.5, 1.38, f"{chrom}", transform=ax.transAxes,
                        ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=INK)
                for ilab, ipos in INV_LABELS[chrom]:
                    ax.text(ipos, 1.06, ilab, ha="center", va="bottom",
                            fontsize=4.3, color=MUTED, style="italic")

            if r_idx < len(track_meta) - 1:
                ax.set_xticklabels([])
                ax.tick_params(axis="x", length=0)
            else:
                xt = [0, 20, 40, 60, 80, 100] if chrom == "2RL" else [0, 20, 40, 60, 80]
                ax.set_xticks(xt)
                ax.set_xticklabels([f"{x}" for x in xt], fontsize=5.0, color=MUTED)
                ax.set_xlabel(f"{chrom} position (Mb)", fontsize=5.5, color=INK, labelpad=1.8)

            if c_idx == 0:
                ax.text(-0.075, 0.5, label, transform=ax.transAxes,
                        ha="right", va="center", fontsize=4.7, color=INK, linespacing=1.12)
                ax.plot([-0.052, -0.052], [0.08, 0.92], transform=ax.transAxes,
                        color=tag_col, lw=2.2, clip_on=False, solid_capstyle="butt")
            if c_idx == 1:
                # Crisp white-haloed called cM badge inside top-right corner of 3RL
                ax.text(0.985, 0.86, cmlab, transform=ax.transAxes,
                        ha="right", va="top", fontsize=4.35, color=INK, fontweight="bold",
                        path_effects=[pe.withStroke(linewidth=1.6, foreground="white")], zorder=5)

    # Legend for Panel d positioned cleanly above its tracks
    fig.legend(
        handles=[
            Patch(facecolor=IBD2_COL, label="P(IBD2)"),
            Patch(facecolor=IBD1_COL, label="P(IBD1)"),
            Patch(facecolor=INV_BG, edgecolor=FRAME, lw=0.4, label="Inversion"),
        ],
        loc="lower left", bbox_to_anchor=(0.032, 0.452),
        ncol=3, frameon=False, fontsize=4.9, handlelength=1.0, handleheight=0.75, columnspacing=0.95,
    )
    fig.text(0.653, 0.458, "IBD≥1 / IBD2 (cM)", fontsize=4.5, color=MUTED, ha="right", va="bottom", style="italic")

    # ---- e: AnoKin IBD>=1 vs IBD2 over ped-sim clouds ----
    gs_e = fig.add_gridspec(1, 1, left=0.735, right=0.985, top=0.435, bottom=0.085)
    axe = fig.add_subplot(gs_e[0])
    rng = np.random.default_rng(0)
    clouds = [
        ("cousin1",     "#cbd5e1", 6, 0.34),
        ("hs",          "#d9a066", 6, 0.28),
        ("grandparent", "#d9a066", 6, 0.28),
        ("avuncular",   "#d9a066", 6, 0.28),
        ("po",          TEAL,      7, 0.36),
        ("fs",          "#6baed6", 8, 0.40),
    ]
    for rel, col, sz, al in clouds:
        sub = ped[ped.rel == rel]
        jy = sub.call_ibd2.values + np.where(sub.call_ibd2.values == 0, rng.uniform(-2.8, 2.8, len(sub)), 0.0)
        axe.scatter(sub.call_ibd1.values, jy, s=sz, c=col, alpha=al, lw=0, zorder=1, rasterized=True)

    ak3 = ak_pairs[ak_pairs.rel == "3rd"]
    axe.scatter(ak3.ibd1_cm, np.zeros(len(ak3)), s=8, facecolors="none", edgecolors=SLATE, lw=0.5, alpha=0.8, zorder=3)
    axe.scatter([0], [0], s=36, c=RED, edgecolor=INK, lw=0.55, marker="s", zorder=5)
    axe.annotate("5 flagged 2nd\n(0, 0 cM)", xy=(2, 2), xytext=(30, 38),
                 fontsize=4.65, color=RED, fontweight="bold", ha="left", va="bottom",
                 arrowprops=dict(arrowstyle="-", color=RED, lw=0.5, shrinkB=2))

    ak_fs = ak_pairs[ak_pairs.rel == "FS"]
    for r in ak_fs.itertuples():
        if not r.xhet:
            axe.scatter(r.ibd1_cm, r.ibd2_cm, s=42, c=BLUE, edgecolor=INK, lw=0.6, zorder=6)
        else:
            axe.scatter(r.ibd1_cm, r.ibd2_cm, s=48, c=ORANGE, edgecolor=INK, lw=0.6, marker="^", zorder=6)

    axe.annotate("full siblings\n(×3, IBD2 > 0)", xy=(164, 54.5), xytext=(155, 102),
                 fontsize=4.6, color=BLUE, fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.45))
    axe.annotate("", xy=(198, 46.5), xytext=(164, 100),
                 arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.4, alpha=0.75))
    axe.annotate("", xy=(245, 31.5), xytext=(178, 100),
                 arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.4, alpha=0.75))
    axe.annotate("excess het\n(0 IBD2)", xy=(288, 3.5), xytext=(288, 34),
                 fontsize=4.5, color=ORANGE, fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.45))

    axe.set_xlim(-14, 338)
    axe.set_ylim(-8, 138)
    axe.set_xlabel("Total called IBD≥1 (cM)")
    axe.set_ylabel("Total called IBD2 (cM)")
    axe.spines[["top", "right"]].set_visible(False)
    axe.legend(
        handles=[
            Line2D([], [], marker="o", ls="", ms=3.2, mfc="#6baed6", mec="none", alpha=0.75, label="sim FS"),
            Line2D([], [], marker="o", ls="", ms=3.2, mfc=TEAL, mec="none", alpha=0.75, label="sim PO"),
            Line2D([], [], marker="o", ls="", ms=3.2, mfc="#d9a066", mec="none", alpha=0.75, label="sim 2nd"),
            Line2D([], [], marker="o", ls="", ms=3.2, mfc="none", mec=SLATE, mew=0.55, label="3rd (62)"),
        ],
        loc="upper left", frameon=False, fontsize=4.45,
        handletextpad=0.25, borderpad=0.1, labelspacing=0.22,
    )
    axe.text(0.99, 0.97, "3 / 349,030\npairs IBD2 > 0", transform=axe.transAxes,
             fontsize=4.55, color=INK, ha="right", va="top", linespacing=1.12)

    # Panel letters placed cleanly
    fig.text(0.012, 0.978, "a", fontsize=8.8, fontweight="bold", va="top", color=INK)
    fig.text(axa.get_position().x1 + 0.014, 0.978, "b", fontsize=8.8, fontweight="bold", va="top", color=INK)
    fig.text(axb.get_position().x1 + 0.022, 0.978, "c", fontsize=8.8, fontweight="bold", va="top", color=INK)
    fig.text(0.012, 0.482, "d", fontsize=8.8, fontweight="bold", va="top", color=INK)
    fig.text(axe.get_position().x0 - 0.056, 0.482, "e", fontsize=8.8, fontweight="bold", va="top", color=INK)

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    png_path = args.out_prefix.with_suffix(".png")
    pdf_path = args.out_prefix.with_suffix(".pdf")
    fig.savefig(png_path, dpi=400, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    print(f"Wrote {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()
