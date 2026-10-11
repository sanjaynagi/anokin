"""Figure 1: AnoKin study design and sampling. (a) process schematic, (b) map of houses (area and colour increase with the number of genotyped
mosquitoes; sampling wedge from the lake's NE corner), (c) mosquitoes per collection date, (d) share of mosquitoes by house size.
Run from the project root:  pixi run python scripts/fig_study_map.py
Inputs (Kenya outline: spatial/shapefiles/ken_adm3.shp, dissolved): data/master_metadata.csv, data/geno_dropout_filtered.csv (sample list), spatial/point.gpkg (wedge apex), spatial/kml_atsb.kml, spatial/satellite_kanyaboli.{png,json} (Esri World Imagery; scripts/fetch_satellite.py), spatial/naturalearth/*
Output: results/fig_study_map.{png,pdf}
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib as mpl, matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Wedge, Ellipse, Circle, Rectangle, Polygon, FancyArrowPatch
from shapely.geometry import Point
import matplotlib.patheffects as pe, json
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

FONT = next((f for f in ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"] if any(f == x.name for x in font_manager.fontManager.ttflist)), "DejaVu Sans")
# one type scale (pt): panel letters 9 bold; titles 7 bold; body, axis labels and legends 6; ticks 5.5
mpl.rcParams.update({"font.family": FONT, "font.size": 6, "axes.linewidth": 0.5, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5, "axes.labelsize": 6,
                     "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "legend.fontsize": 6})
INK, SLATE, MUTED, FRAME = "#1f2937", "#5f6f80", "#6b7280", "#cfd6dd"
BLUE, AMBER, RED = "#1f6fa8", "#E69F00", "#C8442F"
ORIG = "#6f8296"                                                           # bars in panel c

m = pd.read_csv("data/master_metadata.csv").drop_duplicates("sample_id")
keep = pd.read_csv("data/geno_dropout_filtered.csv", nrows=1, index_col=0).columns
m = m[m.sample_id.isin(keep)].dropna(subset=["latitude", "longitude"]).copy()
m["lat"], m["lon"] = m.latitude.round(5), m.longitude.round(5)
m["day"] = pd.to_datetime(m.date_collected.str[:10])
atsb = gpd.read_file("spatial/kml_atsb.kml"); c38 = atsb[atsb.clust_id == "C38"]
world = gpd.read_file("spatial/naturalearth/ne_110m_admin_0_countries.shp")
ken_hi = gpd.read_file("spatial/shapefiles/ken_adm3.shp").dissolve(); ken_hi["geometry"] = ken_hi.geometry.simplify(0.002)   # detailed national outline, ~49k vertices before simplification
H = m.groupby(["lat", "lon"]).agg(n=("sample_id", "size")).reset_index().sort_values("n", ascending=False)   # large circles drawn first so small ones stay visible
# sampling wedge: sector from the lake's NE corner (apex) enclosing all sampled houses, four 30-degree quadrants, arcs every km
from pyproj import Transformer
from shapely.geometry import Polygon as ShPolygon
apex = gpd.read_file("spatial/point.gpkg", layer="wedgeorigin").to_crs(32636).geometry.iloc[0]; AX, AY = apex.x, apex.y
WA0, WA1, WR = 0, 120, 5100.0
to_ll = Transformer.from_crs(32636, 4326, always_xy=True)
def sector_ll(r, a0=WA0, a1=WA1, n=90):
    th = np.radians(np.linspace(a0, a1, n)); xy = [(AX, AY)] + [(AX + r * np.cos(t), AY + r * np.sin(t)) for t in th]
    return [to_ll.transform(x, y) for x, y in xy]
wedge_poly = ShPolygon(sector_ll(WR))
print(f"{FONT}: {len(m)} mosquitoes at {len(H)} houses; median {H.n.median():.0f}, max {H.n.max()}")

X0, X1, Y0, Y1 = 34.1445, 34.2225, 0.0505, 0.1235
cmap = LinearSegmentedColormap.from_list("ak", mpl.colormaps["viridis_r"](np.linspace(0.12, 1.0, 256))); norm = mpl.colors.PowerNorm(0.5, vmin=1, vmax=H.n.max())
area = lambda n: 14 + 4.0 * np.asarray(n, float)                          # marker area (pt^2); increases with the number of mosquitoes

FW, FH = 7.2, 7.6
fig = plt.figure(figsize=(FW, FH), dpi=300)
outer = fig.add_gridspec(2, 1, height_ratios=[1.6, 6.0], hspace=0.045, left=0.075, right=0.985, top=0.99, bottom=0.055)
axs = fig.add_subplot(outer[0])
gs = outer[1].subgridspec(2, 2, width_ratios=[3.0, 1], height_ratios=[1, 1], wspace=0.34, hspace=0.4)
ax = fig.add_subplot(gs[:, 0]); ax.set_anchor("N"); axc = fig.add_subplot(gs[0, 1]); axd = fig.add_subplot(gs[1, 1])
fig.canvas.draw()

# ============================================================== a: process schematic
bb = axs.get_position(); W_in, H_in = bb.width * FW, bb.height * FH
Hh = 100 * H_in / W_in; axs.set_xlim(0, 100); axs.set_ylim(0, Hh); axs.axis("off")
n_card, gap = 5, 3.2; x_start = 0.0; cw = (100 - gap * (n_card - 1)) / n_card
y0, y1 = 4.4, Hh - 0.4
titles = ["Wedge\nsampling", "Indoor\ncollection", "DArTseq\ngenotyping", "Kinship\ninference", "Population\nestimates"]
bodies = [["Wedge fanning out from the", "lake's NE corner; 4 quadrants,", "1 team each per day"],
          ["Prokopack aspiration;", "4 nearest houses per", "random point; 994 mosquitoes"],
          ["SeqArt Africa, ILRI Nairobi", "114,038 SNPs → 19,930 (QC)", "→ 11,357; 836 mosquitoes"],
          ["Dropout-robust GRM kinship", "IBD-pattern classifier", "Plate + heterozygosity checks"],
          ["4 full-sibling-level pairs", "(2 pass all checks)", "N ≈ 10$^{5}$ adults"]]
LH = 1.62                                                                  # line height (schematic units)
body_top = y0 + 1.0 + 3 * LH
text_objs = []
for i in range(n_card):
    x = x_start + i * (cw + gap)
    axs.add_patch(FancyBboxPatch((x, y0), cw, y1 - y0, boxstyle="round,pad=0,rounding_size=1.0", facecolor="#f4f6f8", edgecolor="#d3dae1", linewidth=0.6, zorder=1))
    axs.add_patch(Circle((x + 2.4, y1 - 2.6), 1.35, facecolor=BLUE, edgecolor="none", zorder=3))
    axs.text(x + 2.4, y1 - 2.63, str(i + 1), color="white", fontsize=6.3, fontweight="bold", ha="center", va="center", zorder=4)
    axs.text(x + 4.7, y1 - 2.6, titles[i], fontsize=7, fontweight="bold", color=INK, ha="left", va="center", linespacing=1.0, zorder=4)
    for k, ln in enumerate(bodies[i]):
        t = axs.text(x + cw / 2, y0 + 0.95 + (2 - k) * LH, ln, fontsize=5.4, color=INK, ha="center", va="bottom", zorder=4); text_objs.append((t, x, x + cw))
    if i < n_card - 1:
        xa = x + cw + 0.45; ya = (y0 + y1) / 2 + 2.2
        axs.add_patch(FancyArrowPatch((xa, ya), (xa + gap - 0.9, ya), arrowstyle="-|>", mutation_scale=8, color=SLATE, linewidth=1.0, zorder=3))
icon_lo, icon_hi = body_top + 1.2, y1 - 5.8                                # icon box (all icons are centred in it)
ic_c = (icon_lo + icon_hi) / 2

# --- 1: miniature of the real map: lake at the apex (lower-left), sampling wedge in four quadrants, houses
cx0 = x_start + cw / 2 - 2.6; cy0 = ic_c - 1.4
r = 5.6; ang0, ang1 = 0, 120
axs.add_patch(Wedge((cx0, cy0), r, ang0, ang1, facecolor="#c9d4de", edgecolor=SLATE, linewidth=0.6, zorder=3))
for a_ in np.linspace(ang0, ang1, 5)[1:-1]:
    axs.plot([cx0, cx0 + r * np.cos(np.radians(a_))], [cy0, cy0 + r * np.sin(np.radians(a_))], color=SLATE, lw=0.4, zorder=3)
axs.add_patch(Ellipse((cx0 - 1.9, cy0 - 1.2), 4.2, 3.0, angle=35, facecolor="#bcd9ea", edgecolor="#7fb0d0", linewidth=0.6, zorder=4))
rg = np.random.default_rng(5)
for _ in range(20):
    a_ = np.radians(rg.uniform(ang0 + 5, ang1 - 5)); rr = r * np.sqrt(rg.uniform(0.15, 0.95))
    axs.add_patch(Circle((cx0 + rr * np.cos(a_), cy0 + rr * np.sin(a_)), 0.3, facecolor=BLUE, edgecolor="white", linewidth=0.25, zorder=5))
# --- 2: house with mosquitoes
hx = x_start + (cw + gap) + cw / 2; hy = ic_c - 3.4
axs.add_patch(Rectangle((hx - 3.1, hy), 6.2, 3.6, facecolor="#e6ebf0", edgecolor=SLATE, linewidth=0.6, zorder=3))
axs.add_patch(Polygon([[hx - 3.9, hy + 3.6], [hx + 3.9, hy + 3.6], [hx, hy + 6.8]], closed=True, facecolor="#a9b7c4", edgecolor=SLATE, linewidth=0.6, zorder=3))
axs.add_patch(Rectangle((hx - 0.75, hy), 1.5, 2.1, facecolor="white", edgecolor=SLATE, linewidth=0.5, zorder=4))
for dx, dy in [(-2.0, 2.5), (1.9, 2.8), (-1.9, 0.9), (2.0, 1.0)]:
    axs.add_patch(Circle((hx + dx, hy + dy), 0.32, facecolor=BLUE, edgecolor="white", linewidth=0.25, zorder=5))
# --- 3: 96-well plate (12 x 8)
px = x_start + 2 * (cw + gap) + cw / 2; rows, cols = 8, 12; sp = 0.78
xo = px - (cols - 1) * sp / 2; yo = ic_c - (rows - 1) * sp / 2
axs.add_patch(FancyBboxPatch((xo - 0.9, yo - 0.8), (cols - 1) * sp + 1.8, (rows - 1) * sp + 1.6, boxstyle="round,pad=0,rounding_size=0.5", facecolor="white", edgecolor=SLATE, linewidth=0.6, zorder=3))
for r_ in range(rows):
    for c_ in range(cols):
        hit = (r_, c_) in [(5, 3), (5, 4), (2, 8), (3, 9), (4, 5)]
        axs.add_patch(Circle((xo + c_ * sp, yo + r_ * sp), 0.29, facecolor=BLUE if hit else "#d9e1e8", edgecolor="none", zorder=4))
# --- 4: pairwise matrix with three highlighted pairs
kx = x_start + 3 * (cw + gap) + cw / 2; nm = 8; cell = 0.86
rm = np.random.default_rng(11); Mx = np.clip(rm.normal(0.12, 0.08, (nm, nm)), 0, 1); Mx = (Mx + Mx.T) / 2
pairs_hl = [(1, 5), (2, 6), (3, 4)]
for a_, b_ in pairs_hl: Mx[a_, b_] = Mx[b_, a_] = 0.95
x_m = kx - nm * cell / 2; y_m = ic_c - nm * cell / 2
for i_ in range(nm):
    for j_ in range(nm):
        col = "#f1f4f7" if i_ == j_ else mpl.colormaps["Blues"](0.08 + 0.8 * Mx[i_, j_])
        axs.add_patch(Rectangle((x_m + j_ * cell, y_m + (nm - 1 - i_) * cell), cell, cell, facecolor=col, edgecolor="white", linewidth=0.25, zorder=4))
for a_, b_ in pairs_hl:
    for (i_, j_) in [(a_, b_), (b_, a_)]:
        axs.add_patch(Rectangle((x_m + j_ * cell, y_m + (nm - 1 - i_) * cell), cell, cell, facecolor="none", edgecolor=RED, linewidth=0.6, zorder=5))
# --- 5: two siblings and the distance between them
sx = x_start + 4 * (cw + gap) + cw / 2
axs.plot([sx - 4.4, sx + 4.4], [ic_c, ic_c], color=INK, lw=0.7, zorder=3)
for dx in (-4.4, 4.4): axs.add_patch(Circle((sx + dx, ic_c), 0.75, facecolor=RED, edgecolor="white", linewidth=0.4, zorder=4))
axs.text(sx, ic_c + 1.3, "0.8–0.9 km", fontsize=5.6, ha="center", va="bottom", color=INK)
# simulation bracket under cards 3-5
bx0 = x_start + 3 * (cw + gap); bx1 = x_start + 4 * (cw + gap) + cw; yb = 1.7
axs.plot([bx0, bx0, bx1, bx1], [yb + 0.9, yb, yb, yb + 0.9], color=SLATE, lw=0.7, zorder=2)
axs.text((bx0 + bx1) / 2, yb - 0.25, "Validated by simulation: dropout, pedigrees, power analysis", fontsize=5.4, color="#475467", ha="center", va="top")
# overflow check: no body text may exceed its card
fig.canvas.draw(); inv = axs.transData.inverted()
for t, xl, xr in text_objs:
    e = t.get_window_extent(); (xa_, _), (xb_, _) = inv.transform([(e.x0, e.y0), (e.x1, e.y1)])
    if xa_ < xl + 0.6 or xb_ > xr - 0.6: print("OVERFLOW:", t.get_text(), round(xa_ - xl, 2), round(xr - xb_, 2))

# ============================================================== b: map
sat = json.load(open("spatial/satellite_kanyaboli.json")); im = Image.open("spatial/satellite_kanyaboli.png")
fx = lambda lon: (lon - sat["west"]) / (sat["east"] - sat["west"]) * im.width; fy = lambda lat: (sat["north"] - lat) / (sat["north"] - sat["south"]) * im.height
im = im.crop((int(fx(X0)), int(fy(Y1)), int(fx(X1)) + 1, int(fy(Y0)) + 1)); im = im.resize((3400, round(3400 * im.height / im.width)), Image.LANCZOS)
ax.imshow(np.asarray(im), extent=(X0, X1, Y0, Y1), origin="upper", interpolation="lanczos", zorder=0)
ax.add_patch(plt.Rectangle((X0, Y0), X1 - X0, Y1 - Y0, facecolor="white", alpha=0.18, edgecolor="none", zorder=0.5))     # light veil so markers read against the imagery
HALO = [pe.withStroke(linewidth=1.6, foreground="#111827", alpha=0.55)]
ax.add_patch(plt.Polygon(wedge_poly.exterior.coords[:], closed=True, facecolor="white", alpha=0.14, edgecolor="none", zorder=1))
ax.add_patch(plt.Polygon(wedge_poly.exterior.coords[:], closed=True, facecolor="none", edgecolor="white", linewidth=1.0, zorder=1, path_effects=HALO))
for a_ in np.linspace(WA0, WA1, 5)[1:-1]:
    ax.plot(*zip(*[to_ll.transform(AX, AY), to_ll.transform(AX + WR * np.cos(np.radians(a_)), AY + WR * np.sin(np.radians(a_)))]), color="white", lw=0.8, zorder=1, path_effects=HALO)
for rk in (1000, 2000, 3000, 4000):
    ax.plot(*zip(*sector_ll(rk)[1:]), color="white", lw=0.6, ls=(0, (4, 2)), zorder=1, path_effects=HALO)
c38.plot(ax=ax, facecolor="none", edgecolor="#FFD43B", linewidth=1.0, linestyle=(0, (3, 1.6)), zorder=2, path_effects=HALO)
ax.text(34.1905, 0.0638, "ATSB cluster C38", fontsize=5.3, color="#FFD43B", ha="left", va="center", style="italic", zorder=3, path_effects=[pe.withStroke(linewidth=1.4, foreground="#111827", alpha=0.8)])
ax.scatter(H.lon, H.lat, s=area(H.n), c=H.n, cmap=cmap, norm=norm, edgecolor="white", linewidth=0.45, alpha=0.95, zorder=4)
for r in H[H.n >= 15].itertuples():
    ax.text(r.lon, r.lat, str(r.n), ha="center", va="center", fontsize=5.0, fontweight="bold", zorder=5, color="white")
ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.set_aspect(1 / np.cos(np.radians(0.09)), adjustable="box")
ax.set_xticks([34.15, 34.16, 34.17, 34.18, 34.19, 34.20, 34.21, 34.22]); ax.set_yticks([0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12])
ax.set_xticklabels([f"{v:.2f}°E" for v in ax.get_xticks()], color="#4b5563"); ax.set_yticklabels([f"{v:.2f}°N" for v in ax.get_yticks()], color="#4b5563")
ax.tick_params(length=2, width=0.5, color=FRAME)
for s_ in ax.spines.values(): s_.set_color(FRAME)
ax.text(34.1575, 0.0625, "Lake\nKanyaboli", fontsize=6.5, color="white", ha="center", va="center", style="italic", fontweight="bold", zorder=3, linespacing=1.0)
km = 1 / 111.32
xs_, ys_ = X0 + 0.0045, Y0 + 0.0045
for i, col in enumerate([INK, "white"]): ax.add_patch(Rectangle((xs_ + i * km, ys_), km, 0.0006, facecolor=col, edgecolor=INK, linewidth=0.5, zorder=6))
ax.add_patch(Rectangle((xs_ - 0.0022, ys_ - 0.0009), 2 * km + 0.0044, 0.0033, facecolor="white", alpha=0.85, edgecolor="none", zorder=5.5))
for i, t in enumerate(["0", "1", "2 km"]): ax.text(xs_ + i * km, ys_ + 0.0010, t, fontsize=5.5, ha="center", color=INK, zorder=6)
ax.annotate("", xy=(0.385, 0.16), xytext=(0.385, 0.095), xycoords="axes fraction", textcoords="axes fraction", arrowprops=dict(arrowstyle="-|>", color="white", lw=0.9, mutation_scale=7, path_effects=HALO), zorder=6)
ax.text(0.41, 0.11, "N", transform=ax.transAxes, ha="center", va="top", fontsize=6.5, fontweight="bold", color="white", path_effects=HALO)
sizes = [1, 5, 10, 20, 40]
sh = [Line2D([], [], marker="o", ls="", markersize=np.sqrt(area(v)), markerfacecolor=cmap(norm(v)), markeredgecolor="#1f2937", markeredgewidth=0.35, label=str(v)) for v in sizes]
lg = ax.legend(handles=sh, title="Mosquitoes per house", loc="lower right", frameon=True, fancybox=False, framealpha=0.97, edgecolor="#dde2e7", fontsize=5.8, title_fontsize=5.8,
               ncol=5, columnspacing=1.3, handletextpad=0.35, borderpad=0.7, labelspacing=0.2, bbox_to_anchor=(0.995, 0.012)); lg._legend_box.align = "left"; ax.add_artist(lg)
ax.text(0.015, 0.975, f"{len(m)} genotyped mosquitoes from {len(H)} houses", transform=ax.transAxes, fontsize=7, fontweight="bold", color=INK, va="top", bbox=dict(boxstyle="square,pad=0.35", facecolor="white", alpha=0.88, edgecolor="none"), zorder=7)
ax.text(0.015, 0.918, "Numbers: houses with 15 or more mosquitoes. Rings: 1 km", transform=ax.transAxes, fontsize=5.4, color=INK, va="top", bbox=dict(boxstyle="square,pad=0.3", facecolor="white", alpha=0.88, edgecolor="none"), zorder=7)
ax.text(0.008, 0.010, "Imagery: Esri, Maxar, Earthstar Geographics", transform=ax.transAxes, fontsize=4.4, color="white", va="bottom", path_effects=[pe.withStroke(linewidth=1.2, foreground="#111827", alpha=0.8)], zorder=7)
axk = ax.inset_axes([0.78, 0.805, 0.21, 0.185]); axk.set_facecolor("#e4eef6")
world[world.ADMIN != "Kenya"].plot(ax=axk, facecolor="#e9edf0", edgecolor="#cdd3d9", linewidth=0.3); ken_hi.plot(ax=axk, facecolor="#c9d3dc", edgecolor="#6f8091", linewidth=0.45)
axk.scatter([34.19], [0.088], marker="o", s=14, color=RED, edgecolor="white", linewidth=0.4, zorder=5)
axk.set_xlim(33.0, 43.0); axk.set_ylim(-5.4, 5.8); axk.set_aspect("equal"); axk.set_xticks([]); axk.set_yticks([])
for s_ in axk.spines.values(): s_.set_color(FRAME); s_.set_linewidth(0.5)
axk.text(0.96, 0.05, "Kenya", transform=axk.transAxes, fontsize=5.5, color=INK, va="bottom", ha="right", fontweight="bold")

# ============================================================== c: mosquitoes per collection date
t = m.groupby("day").size()
xs = mdates.date2num(t.index)
axc.bar(xs, t.values, color=ORIG, width=0.8)
for xv, tot in zip(xs, t.values): axc.text(xv, tot + 2, str(tot), ha="center", va="bottom", fontsize=4.8, color=INK)
axc.set_ylim(0, 160); axc.xaxis_date(); axc.set_xticks(xs); show = {"25 Feb": "25\nFeb", "27 Feb": "27", "4 Mar": "4\nMar", "6 Mar": "6", "12 Mar": "12"}
axc.set_xticklabels([show.get(x_.strftime("%-d %b"), "") for x_ in t.index], fontsize=5.2, linespacing=1.0)
axc.set_ylabel("Genotyped mosquitoes"); axc.set_xlabel("Collection date (2025)", labelpad=2)
axc.spines[["top", "right"]].set_visible(False)

# ============================================================== d: share of mosquitoes by house size
names = ["1", "2–4", "5–9", "10–19", "20+"]
cls = pd.cut(H.n, bins=[0, 1, 4, 9, 19, 1000], labels=names)
nh = cls.value_counts().reindex(names); nmq = H.groupby(cls, observed=False).n.sum().reindex(names)
y = np.arange(len(names))[::-1]; share = nmq / nmq.sum() * 100
axd.barh(y, share, height=0.64, color=[cmap(norm(v)) for v in [1, 3, 7, 14, 30]], edgecolor="#1f2937", linewidth=0.3)
for yi, sh_, a_, b_ in zip(y, share, nh, nmq): axd.text(sh_ + 0.8, yi, f"{sh_:.0f}%  ({b_})", va="center", fontsize=5.3, color=INK)
axd.set_yticks(y); axd.set_yticklabels([f"{n_}  ({h_} houses)" for n_, h_ in zip(names, nh)], fontsize=5.2)
axd.set_xlim(0, 50); axd.set_xlabel("% of genotyped mosquitoes", labelpad=2); axd.set_title("Mosquitoes per house", fontsize=6.3, loc="left", pad=3, color=INK)
axd.spines[["top", "right"]].set_visible(False)

# ------------------------------------------------------------- align c and d to the map's frame; panel letters in figure coordinates
fig.canvas.draw()
pb = ax.get_position(); pc, pd_ = axc.get_position(), axd.get_position()
h_tot = pb.height; hc, hd = h_tot * 0.35, h_tot * 0.43
axc.set_position([pc.x0, pb.y1 - hc, pc.width, hc]); axd.set_position([pd_.x0, pb.y0 + 0.03, pd_.width, hd])
ps = axs.get_position()
def letter(x, y, s_): fig.text(x, y, s_, fontsize=9, fontweight="bold", ha="left", va="top")
letter(0.008, ps.y1 + 0.003, "a"); letter(0.008, pb.y1 + 0.004, "b")
letter(pc.x0 - 0.085, pb.y1 + 0.004, "c"); letter(pc.x0 - 0.085, pb.y0 + 0.03 + hd + 0.04, "d")
fig.savefig("results/fig_study_map.png", dpi=600, bbox_inches="tight", pad_inches=0.06); fig.savefig("results/fig_study_map.pdf", bbox_inches="tight", pad_inches=0.06)
