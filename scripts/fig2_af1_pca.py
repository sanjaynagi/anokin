"""Figure 2: AnoKin in the continental (MalariaGEN Af1) PCA space. PCA is fitted on the Af1 reference samples at the DArTseq positions; AnoKin
(DArTseq) and the 42 Af1 samples from ATSB cluster C38 are projected (same procedure as notebook 09, section 3). Reference samples are coloured by
the published Af1 PCA cohort (Boddé et al., Science adu3596 Table S1); unlabelled reference samples are grey.
Run from the project root:  pixi run python scripts/fig2_af1_pca.py
Inputs: results/af1_{ref,c38}_geno_*.npz, results/af1_{ref,c38}_samples.csv, data/geno_filtered.csv, data/master_metadata.csv, data/science_adu3596_table_s1.xlsx
Outputs: results/af1_pca_coords.csv, results/fig_af1_pca_main.{png,pdf}
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA

RES, DATA = Path("results"), Path("data")
CHROMS = ["2RL", "3RL", "X"]

def load_af1(mode):
    parts = []
    for c in CHROMS:
        z = np.load(RES / f"af1_{mode}_geno_{c}.npz", allow_pickle=True)
        df = pd.DataFrame(z["geno"].astype(float), index=z["alleleid"], columns=z["samples"]); df[df < 0] = np.nan; parts.append(df)
    g = pd.concat(parts)
    s = pd.read_csv(RES / f"af1_{mode}_samples.csv").set_index("sample_id").loc[g.columns]
    return g, s

ref_g, ref_s = load_af1("ref"); c38_g, c38_s = load_af1("c38")
ano = pd.read_csv(DATA / "geno_filtered.csv", index_col=0)
meta = pd.read_csv(DATA / "master_metadata.csv").drop_duplicates("sample_id").set_index("sample_id")
meta = meta.loc[ano.columns.intersection(meta.index)]; ano = ano[meta.index]
markers = ref_g.index.intersection(ano.index).intersection(c38_g.index)
ref_g, c38_g, ano = ref_g.loc[markers], c38_g.loc[markers], ano.loc[markers]

p = ref_g.mean(axis=1) / 2
keep = (p > 0.05) & (p < 0.95) & (ano.isna().mean(axis=1) < 0.2) & (ref_g.isna().mean(axis=1) < 0.2)
def standardise(g):
    X = g.loc[keep].T.values.astype(float); pk = p[keep].values
    return np.nan_to_num((X - 2 * pk) / np.sqrt(2 * pk * (1 - pk)), nan=0.0)
pca = PCA(n_components=10, random_state=42)
ref_pc = pca.fit_transform(standardise(ref_g)); c38_pc = pca.transform(standardise(c38_g)); ano_pc = pca.transform(standardise(ano))
ev = 100 * pca.explained_variance_ratio_
print(f"markers used: {keep.sum()} | Af1 ref {ref_g.shape[1]} | C38 {c38_g.shape[1]} | AnoKin {ano.shape[1]} | PC1-4 variance (%): {ev[:4].round(2)}")

pub = pd.read_excel(DATA / "science_adu3596_table_s1.xlsx", sheet_name="TAB2 Sample,Seq,CohortInfo").set_index("VBS_sample_id")
coh = ref_s.join(pub[["PCA_cohort"]], how="left").PCA_cohort.reindex(ref_g.columns)
rows = [pd.DataFrame(ref_pc[:, :6], index=ref_g.columns).assign(group="Af1 reference", cohort=coh.values),
        pd.DataFrame(c38_pc[:, :6], index=c38_g.columns).assign(group="Af1 C38", cohort=np.nan),
        pd.DataFrame(ano_pc[:, :6], index=ano.columns).assign(group="AnoKin", cohort=np.nan)]
pd.concat(rows).rename(columns={i: f"PC{i+1}" for i in range(6)}).to_csv(RES / "af1_pca_coords.csv", index_label="sample_id")

# ---------------------------------------------------------------- figure
FONT = next((f for f in ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"] if any(f == x.name for x in font_manager.fontManager.ttflist)), "DejaVu Sans")
mpl.rcParams.update({"font.family": FONT, "font.size": 6, "axes.linewidth": 0.5, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5, "axes.labelsize": 6,
                     "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "legend.fontsize": 6})
INK, MUTED = "#1f2937", "#6b7280"
COL = {"Central": "#1f6fa8", "Equatorial": "#E69F00", "North Ghana": "#2a9d8f", "South Benin": "#C8442F", "South Mozambique": "#8a5fb0", "Southeastern": "#8c6d46"}
lab = coh.notna().to_numpy()

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), dpi=300, gridspec_kw={"wspace": 0.22, "left": 0.07, "right": 0.985, "top": 0.97, "bottom": 0.215})
for ax, (a, b), letter in zip(axes, [(0, 1), (2, 3)], "ab"):
    ax.scatter(ref_pc[~lab, a], ref_pc[~lab, b], s=5, color="#d3d8de", linewidths=0, zorder=1)
    for k, c in COL.items():
        mk = (coh == k).to_numpy()
        ax.scatter(ref_pc[mk, a], ref_pc[mk, b], s=6, color=c, alpha=0.85, linewidths=0, zorder=2)
    ax.scatter(ano_pc[:, a], ano_pc[:, b], s=5, marker="x", color=INK, alpha=0.55, linewidths=0.4, zorder=3)
    ax.scatter(c38_pc[:, a], c38_pc[:, b], s=14, marker="D", facecolor="#FFE000", edgecolor=INK, linewidth=0.4, zorder=4)
    ax.set_xlabel(f"PC{a+1} ({ev[a]:.1f}%)", labelpad=2); ax.set_ylabel(f"PC{b+1} ({ev[b]:.1f}%)", labelpad=2)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(pad=1.5)
    ax.text(-0.115, 1.0, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="top", ha="left")

axes[0].annotate("AnoKin and\nC38", xy=(-6.5, -3), xytext=(-25, 9), fontsize=6, color=INK, arrowprops=dict(arrowstyle="-", lw=0.5, color=INK), ha="left")
handles = [Line2D([], [], marker="o", ls="", ms=3.2, color=c, label=k) for k, c in COL.items()]
handles += [Line2D([], [], marker="o", ls="", ms=3.2, color="#d3d8de", label="Af1, no published cohort"),
            Line2D([], [], marker="x", ls="", ms=3.2, color=INK, mew=0.5, label=f"AnoKin ({ano.shape[1]})"),
            Line2D([], [], marker="D", ls="", ms=3.4, mfc="#FFE000", mec=INK, mew=0.4, label=f"Af1 cluster C38 ({c38_g.shape[1]})")]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, handletextpad=0.1, columnspacing=1.0, fontsize=5.8, bbox_to_anchor=(0.5, -0.01))
fig.savefig(RES / "fig_af1_pca_main.png", dpi=600, bbox_inches="tight", pad_inches=0.06); fig.savefig(RES / "fig_af1_pca_main.pdf", bbox_inches="tight", pad_inches=0.06)
