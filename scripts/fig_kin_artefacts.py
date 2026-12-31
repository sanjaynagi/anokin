"""Figure 3: close-kin pairs and the artefact checks. (a) full-sibling-level and second-degree pairs on the map of sampled houses,
(b) enrichment of pairs in adjacent plate wells by class, (c) per-sample heterozygosity relative to Hardy-Weinberg, flagged samples marked.
Run from the project root: pixi run python scripts/fig_kin_artefacts.py   Output: results/fig_kin_artefacts.{png,pdf}
Panel a sits on a faded greyscale crop of the Esri World Imagery used in Figure 1 (spatial/satellite_kanyaboli.{png,json}); set SATELLITE = False for the plain grid."""
import warnings; warnings.filterwarnings("ignore")
import json
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt, matplotlib.patheffects
from PIL import Image, ImageEnhance
from matplotlib import font_manager
from matplotlib.lines import Line2D

FONT = next((f for f in ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"] if any(f == x.name for x in font_manager.fontManager.ttflist)), "DejaVu Sans")
mpl.rcParams.update({"font.family": FONT, "font.size": 6, "axes.linewidth": 0.5, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5, "axes.labelsize": 6,
                     "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
INK, MUTED, FRAME, BLUE, AMBER, RED = "#1f2937", "#4b5563", "#cfd6dd", "#1f6fa8", "#E69F00", "#C8442F"
SATELLITE = True

kp = pd.read_csv("data/kin_pairs.csv")
m = pd.read_csv("data/master_metadata.csv").drop_duplicates("sample_id")
G = pd.read_csv("data/geno_dropout_filtered.csv", index_col=0)
m = m[m.sample_id.isin(G.columns)].dropna(subset=["latitude", "longitude"])
houses = m.groupby([m.latitude.round(5), m.longitude.round(5)]).size().reset_index(name="n")

A = G.values.astype(float); p = np.nanmean(A, axis=1) / 2; HE = np.mean(2 * p * (1 - p))
het = pd.Series(np.nansum(A == 1, axis=0) / np.maximum((~np.isnan(A)).sum(0), 1) / HE, index=G.columns)
flag = het[het > 1.2]; print("samples above 1.2 x HWE:", flag.round(2).to_dict(), "| median", round(het.median(), 2))

fig = plt.figure(figsize=(7.2, 3.0), dpi=300)
gs = fig.add_gridspec(1, 3, width_ratios=[1.75, 0.95, 1.1], wspace=0.34, left=0.055, right=0.985, top=0.93, bottom=0.2)

# ------------------------------------------------ a: pairs on the map
ax = fig.add_subplot(gs[0]); ax.set_facecolor("#f7f8f6")
XL, XR, YB, YT = 34.162, 34.2165, 0.0655, 0.1075
if SATELLITE:
    sat = json.load(open("spatial/satellite_kanyaboli.json")); im = Image.open("spatial/satellite_kanyaboli.png").convert("RGB")
    fx = lambda lon: (lon - sat["west"]) / (sat["east"] - sat["west"]) * im.width; fy = lambda lat: (sat["north"] - lat) / (sat["north"] - sat["south"]) * im.height
    im = im.crop((int(fx(XL)), int(fy(YT)), int(fx(XR)) + 1, int(fy(YB)) + 1)).convert("L")
    im = ImageEnhance.Contrast(im).enhance(0.8).point(lambda v: 150 + v * 0.42).convert("RGB")      # greyscale, lifted and flattened so the data read on top
    ax.imshow(np.asarray(im), extent=(XL, XR, YB, YT), origin="upper", interpolation="lanczos", zorder=0)
    HOUSE, HEDGE = "white", "#6b7280"
else:
    HOUSE, HEDGE = "#c3cbd3", "white"
ax.scatter(houses.longitude, houses.latitude, s=5 + 0.9 * houses.n, c=HOUSE, edgecolor=HEDGE, linewidth=0.3, alpha=0.9, zorder=2)
fs = kp[kp.relationship == "FS"]; sd = kp[kp.relationship == "2nd"]
def seg(r, **kw): ax.plot([r.longitude_1, r.longitude_2], [r.latitude_1, r.latitude_2], **kw)
ASP = 1 / np.cos(np.radians(0.09))                       # x-degrees are shorter than y-degrees on the page
def _d2seg(pt, a, b):                                      # distance (page units) from a point to a segment
    pt, a, b = (np.array([q[0] / ASP, q[1]]) for q in (pt, a, b)); ab = b - a
    s = np.clip(np.dot(pt - a, ab) / np.dot(ab, ab), 0, 1); return np.linalg.norm(pt - (a + s * ab))
all_pairs = [((r.longitude_1, r.latitude_1), (r.longitude_2, r.latitude_2)) for r in pd.concat([fs, sd]).itertuples()]
for r in sd.itertuples(): seg(r, color=RED, lw=0.7, ls=(0, (2, 1.4)), alpha=0.9, zorder=3)
for r in fs.itertuples():
    clean = not r.artefact_suspect and not r.adjacent_wells
    seg(r, color=BLUE if clean else AMBER, lw=1.7, solid_capstyle="round", zorder=4)
    a_, b_ = (r.longitude_1, r.latitude_1), (r.longitude_2, r.latitude_2)
    for lon, lat in (a_, b_):
        ax.scatter([lon], [lat], s=20, c=BLUE if clean else AMBER, edgecolor=INK, linewidth=0.5, zorder=5)
    mid = np.array([(a_[0] + b_[0]) / 2, (a_[1] + b_[1]) / 2]); v = np.array([(b_[0] - a_[0]) / ASP, b_[1] - a_[1]]); nrm = np.array([-v[1], v[0]]) / np.linalg.norm(v)
    best = None
    for side in (1, -1):                                   # put the label on whichever side of its own line is clearer of every other line and marker
        c = mid + side * 0.0026 * np.array([nrm[0] * ASP, nrm[1]])
        others = [s_ for s_ in all_pairs if s_ != (a_, b_)]
        clear = min(_d2seg(c, *s_) for s_ in others); clear = min(clear, min(np.hypot((c[0] - h.longitude) / ASP, c[1] - h.latitude) for h in houses.itertuples()) * 0.6)
        if best is None or clear > best[0]: best = (clear, c)
    ax.text(best[1][0], best[1][1], f"{r.kinship:.2f}", fontsize=5.4, color=INK, fontweight="bold", ha="center", va="center", zorder=6,
            path_effects=[mpl.patheffects.withStroke(linewidth=1.6, foreground="white")])
ax.set_xlim(XL, XR); ax.set_ylim(YB, YT); ax.set_aspect(ASP, adjustable="box")
ax.set_xticks([34.17, 34.18, 34.19, 34.20, 34.21]); ax.set_yticks([0.07, 0.08, 0.09, 0.10]); ax.grid(color="white" if SATELLITE else "#e3e7ea", linewidth=0.3, alpha=0.5 if SATELLITE else 1, zorder=0.6)
ax.set_xticklabels([f"{v:.2f}°E" for v in ax.get_xticks()], color=MUTED); ax.set_yticklabels([f"{v:.2f}°N" for v in ax.get_yticks()], color=MUTED)
for s_ in ax.spines.values(): s_.set_color(FRAME)
ax.legend(handles=[Line2D([], [], color=BLUE, lw=1.7, label="Full sibling, passes all checks (2)"), Line2D([], [], color=AMBER, lw=1.7, label="Full sibling, flagged (2)"),
                   Line2D([], [], color=RED, lw=0.7, ls=(0, (2, 1.4)), label="Second degree, all in adjacent wells (5)"), Line2D([], [], marker="o", ls="", ms=3, mfc=HOUSE, mec="#6b7280" if SATELLITE else HOUSE, mew=0.3, label="Sampled house (size: mosquitoes)")],
          loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=5.3, frameon=False, handlelength=1.8, columnspacing=1.4, labelspacing=0.4, borderaxespad=0)
ax.text(0.99, 0.02, "Numbers: GRM kinship" + ("   Imagery: Esri World Imagery" if SATELLITE else ""), transform=ax.transAxes, fontsize=5.0, color=MUTED, ha="right", va="bottom", path_effects=[mpl.patheffects.withStroke(linewidth=1.4, foreground="white")])
fig.text(0.008, 0.985, "a", fontsize=9, fontweight="bold", va="top")

# ------------------------------------------------ b: adjacency enrichment
axb = fig.add_subplot(gs[1])
cls = [("Full\nsibling", 1, 4, "p = 0.03"), ("Second\ndegree", 5, 5, "p = 2×10$^{-11}$"), ("Third\ndegree", 7, 62, "p = 5×10$^{-7}$")]   # p: binomial test against the chance rate
exp = 0.0075 * 100; x = np.arange(3)
obs = [100 * a / b for _, a, b, _ in cls]
axb.axhline(exp, color=MUTED, lw=0.7, ls=(0, (3, 2))); axb.text(2.42, exp + 2, "expected\nby chance\n0.75%", fontsize=5.2, color=MUTED, ha="left", va="bottom", linespacing=1.05)
axb.bar(x, obs, width=0.58, color=[AMBER, RED, "#9aa7b4"], edgecolor=INK, linewidth=0.4)
for xi, (nm_, a, b, pv), o in zip(x, cls, obs):
    top = o >= 90
    axb.text(xi, o - 3 if top else o + 2.5, f"{a}/{b}", ha="center", va="top" if top else "bottom", fontsize=5.8, fontweight="bold", color="white" if top else INK)
    axb.text(xi, o + 2.5 if top else o + 2.5 + 8, pv, ha="center", va="bottom", fontsize=5.0, color=MUTED)
axb.set_ylim(0, 100); axb.set_xlim(-0.6, 3.25); axb.set_xticks(x); axb.set_xticklabels([c[0] for c in cls], fontsize=5.4)
axb.set_ylabel("Pairs in adjacent wells (%)"); axb.spines[["top", "right"]].set_visible(False)
axb.set_yticks([0, 25, 50, 75, 100])
fig.text(0.395, 0.985, "b", fontsize=9, fontweight="bold", va="top")

# ------------------------------------------------ c: heterozygosity relative to Hardy-Weinberg
axc = fig.add_subplot(gs[2])
bins = np.linspace(0.4, 1.3, 46)
axc.hist(het[het <= 1.2], bins=bins, color="#9aa7b4", edgecolor="white", linewidth=0.25)
axc.set_xlim(0.4, 1.95); ymax = axc.get_ylim()[1]
axc.axvline(1.2, color=MUTED, lw=0.7, ls=(0, (3, 2))); axc.text(1.215, ymax * 0.62, "threshold 1.2×", fontsize=5.2, color=MUTED, ha="left", va="center", rotation=90)
axc.scatter(flag.values, np.full(len(flag), ymax * 0.07), s=16, c=AMBER, edgecolor=INK, linewidth=0.5, zorder=5, clip_on=False)
for sid_, v in flag.items():
    if sid_ in ("ep0000917567", "ep0000915794"):
        axc.annotate(f"{v:.2f}", xy=(v, ymax * 0.07), xytext=(v + (-0.04 if v < 1.8 else 0.04), ymax * 0.22), ha="right" if v < 1.8 else "left", fontsize=5.2, color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=0.4))
axc.text(1.45, ymax * 0.36, "flagged samples\n(two hubs labelled)", fontsize=5.2, color="#9a6a00", ha="center", va="bottom", linespacing=1.05)
axc.set_xlabel("Heterozygosity relative to Hardy–Weinberg"); axc.set_ylabel("Samples"); axc.spines[["top", "right"]].set_visible(False)
axc.text(0.98, 0.95, f"{len(flag)} of {len(het)} samples\nabove 1.2×\nmedian {het.median():.2f}×", transform=axc.transAxes, fontsize=5.4, color=INK, va="top", ha="right", linespacing=1.1)
fig.text(0.675, 0.985, "c", fontsize=9, fontweight="bold", va="top")
fig.savefig("results/fig_kin_artefacts.png", dpi=300); fig.savefig("results/fig_kin_artefacts.pdf")
