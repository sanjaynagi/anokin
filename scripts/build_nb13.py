"""Generate notebooks/13_relationship_classification.ipynb."""
import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# 13 — Likelihood-based relationship classification

Fixed kinship thresholds cannot separate relationship classes in *An. funestus*: with so few chromosomes realised kinship is very variable (notebook 11), so full siblings overlap with half siblings, avuncular and grandparent pairs.
But a genome with few crossovers also has **very long IBD segments**, and a pair's pattern of sharing along the genome carries information that genome-wide kinship throws away.
In particular full siblings have regions where *both* chromosomes are shared (IBD2) while parent-offspring, half-sibling, avuncular and grandparent pairs never do.

**Approach.** Learn the class-conditional distribution of per-pair features from ped-sim pedigrees pushed through the same dropout pipeline, and classify by posterior probability.
- *Features per pair* (computed on the 9,346 autosomal AnoKin markers, windows of about 100 markers, about 2 Mb): GRM kinship; IBS0 rate; the fraction of windows with no opposite homozygotes (IBD >= 1); the fraction with near-identical genotypes (IBD2-like);
  local-kinship summaries across windows (their spread and the fractions of high and low windows); and the heterozygosity of the two samples (relative to Hardy-Weinberg), so the model can account for dropout severity.
- *Classes*: parent-offspring (PO), full sibling (FS), second degree (half sibling, grandparent, avuncular pooled), third degree (first cousin), fourth degree or more (half-cousin, second cousin). Only pairs with GRM kinship >= 0.0442 are classified (the candidate filter of notebook 05).
- *Training*: 700 replicates per pedigree type from `scripts/pedsim_build_training.py` with two independent dropout draws each (Dbar 0.09, the AnoKin-matched severity of notebook 10b). *Test*: the independent 150-replicate set of notebook 11 with a fresh dropout draw.
- *Models*: gradient-boosted classifiers (balanced class weights, so the posteriors assume equal class priors) using (a) GRM kinship alone, (b) kinship + IBS0 rate, (c) all features; an oracle that sees the true realised kinship and true IBD2 fraction (the ceiling); and the fixed-threshold rule.
""")

code("""
import gzip, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sns.set_style("whitegrid"); plt.rcParams["figure.dpi"] = 120
RES = Path("results"); PED = RES / "pedsim"; DATA = Path("data")
T1, T2, T3 = 0.177, 0.0884, 0.0442
DBAR, WMARK = 0.09, 100
RELS = ["po", "fs", "hs", "grandparent", "avuncular", "cousin1", "halfcousin1", "cousin2"]
FINE = {"po": "PO", "fs": "FS", "hs": "HS", "grandparent": "GP", "avuncular": "AV", "cousin1": "C1", "halfcousin1": "HC1", "cousin2": "C2"}
COARSE = {"UNR": "UNR", "PO": "PO", "FS": "FS", "HS": "2nd", "GP": "2nd", "AV": "2nd", "C1": "3rd", "HC1": "4th+", "C2": "4th+"}
CLASSES = ["PO", "FS", "2nd", "3rd", "4th+"]

mk = pd.read_csv(PED / "markers.csv")
P_AF = mk.p.values.astype(np.float32); M = len(mk)
INV = {"2Rt": ("2RL", 18120000, 29460000), "2Ra": ("2RL", 25458000, 29454000), "2Rh": ("2RL", 29517507, 39362207),
       "3Ra": ("3RL", 2219305, 12234590), "3Rb": ("3RL", 21361107, 34095918), "3La": ("3RL", 57224763, 76882000)}   # Science adu3596 Table S2
in_inv = np.zeros(M, bool)
for c_, s_, e_ in INV.values(): in_inv |= (mk.chrom.values == c_) & (mk.pos.values >= s_) & (mk.pos.values <= e_)

def make_layout(keep):
    # markers kept, grouped into windows of about 100 consecutive markers within each chromosome
    rows = np.where(keep)[0]; sub = mk.iloc[rows]; ws, wl, off = [], [], 0
    for c, g in sub.groupby("chrom", sort=False):
        n = len(g); nw = max(1, n // WMARK); b_ = np.linspace(0, n, nw + 1).astype(int)
        ws += list(off + b_[:-1]); wl += list(np.diff(b_)); off += n
    P = P_AF[rows]
    return dict(rows=rows, P=P, wstart=np.array(ws), wlen=np.array(wl), M=len(rows), HE=np.mean(2 * P * (1 - P)))
LAYOUTS = {"all markers": make_layout(np.ones(M, bool)), "inversions masked": make_layout(~in_inv)}
for k, l in LAYOUTS.items(): print(f"{k}: {l['M']} markers, {len(l['wstart'])} windows")

geno_a = pd.read_csv(DATA / "geno_dropout_filtered.csv", index_col=0)
G_real = np.nan_to_num(geno_a.reindex(mk.AlleleID).values.astype(float), nan=-1).astype(np.int8)       # markers x samples, AnoKin
het_a = (G_real == 1).sum(0) / np.maximum((G_real >= 0).sum(0), 1); miss_a = (G_real < 0).mean()
""")

code("""
def simulate_dropout(G, rng, Dbar=DBAR):
    h = rng.choice(het_a, size=G.shape[1], replace=True)
    d = np.clip(1 - (1 - Dbar) * h / het_a.mean(), 0, 0.95)
    drop = (G == 1) & (rng.random(G.shape) < d[None, :])
    out = G.copy(); out[drop] = np.where(rng.random(drop.sum()) < 0.5, 2, 0)
    out[rng.random(G.shape) < miss_a] = -1
    return out

def read_vcf(path):
    names, rows = None, np.empty((M, 0), dtype=np.int8); lines = []
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("##"): continue
            if line.startswith("#CHROM"): names = line.rstrip("\\n").split("\\t")[9:]; continue
            lines.append(np.char.count(np.array(line.rstrip("\\n").split("\\t")[9:], dtype="U3"), "1").astype(np.int8))
    return names, np.array(lines)                                                     # markers x samples, alt dosage

def longest_run(b):
    # longest run of True along axis 0 (consecutive windows), per column
    out = np.zeros(b.shape[1], int); cur = np.zeros(b.shape[1], int)
    for r in b: cur = np.where(r, cur + 1, 0); out = np.maximum(out, cur)
    return out

def pair_features(G, I, J, lay, chunk=800):
    G = G[lay["rows"]]; P, wstart, wlen, Mx = lay["P"], lay["wstart"], lay["wlen"], lay["M"]
    out = []
    he = (G == 1).sum(0) / np.maximum((G >= 0).sum(0), 1) / lay["HE"]                  # per-sample heterozygosity relative to Hardy-Weinberg
    sd = np.sqrt(2 * P * (1 - P))[:, None]
    for a in range(0, len(I), chunk):
        i, j = I[a:a + chunk], J[a:a + chunk]
        gi, gj = G[:, i], G[:, j]
        both = (gi >= 0) & (gj >= 0)
        zi = np.where(gi >= 0, (gi - 2 * P[:, None]) / sd, 0).astype(np.float32); zj = np.where(gj >= 0, (gj - 2 * P[:, None]) / sd, 0).astype(np.float32)
        prod = zi * zj
        opp = both & (((gi == 0) & (gj == 2)) | ((gi == 2) & (gj == 0))); same = both & (gi == gj)
        w_opp = np.add.reduceat(opp.astype(np.int32), wstart, axis=0); w_same = np.add.reduceat(same.astype(np.int32), wstart, axis=0)
        w_both = np.add.reduceat(both.astype(np.int32), wstart, axis=0); w_phi = np.add.reduceat(prod, wstart, axis=0) / wlen[:, None] / 2
        ibs2 = w_same / np.maximum(w_both, 1)
        out.append(pd.DataFrame(dict(phi=prod.sum(0) / Mx / 2, ibs0_rate=opp.sum(0) / np.maximum(both.sum(0), 1), w_ibs0_zero=(w_opp == 0).mean(0), w_ibs0_le1=(w_opp <= 1).mean(0),
                                     w_ibs2_hi=(ibs2 >= 0.9).mean(0), w_ibs2_mean=ibs2.mean(0), w_phi_sd=w_phi.std(0), w_phi_hi=(w_phi >= 0.35).mean(0), w_phi_lo=(w_phi <= 0.05).mean(0),
                                     run_ibd2like=longest_run(ibs2 >= 0.9), run_ibd2core=longest_run(ibs2 >= 0.95), run_ibd_ge1=longest_run(w_opp == 0), run_ibd_le1=longest_run(w_opp <= 1),
                                     het_min=np.minimum(he[i], he[j]), het_max=np.maximum(he[i], he[j]))))
    return pd.concat(out, ignore_index=True)

def pairs_for(rel, n):
    L = []
    for c in range(1, n + 1):
        if rel == "po": L.append((f"po{c}_g1-b1-i1", f"po{c}_g2-b1-i1", "PO"))
        elif rel == "fs": L.append((f"fs{c}_g2-b1-i1", f"fs{c}_g2-b1-i2", "FS"))
        elif rel == "hs": L.append((f"hs{c}_g2-b1-i1", f"hs{c}_g2-b2-i1", "HS"))
        elif rel == "grandparent": L.append((f"gp{c}_g1-b1-i1", f"gp{c}_g3-b1-i1", "GP"))
        elif rel == "avuncular": L.append((f"av{c}_g2-b2-i1", f"av{c}_g3-b1-i1", "AV"))
        elif rel == "cousin1": L.append((f"c1{c}_g3-b1-i1", f"c1{c}_g3-b2-i1", "C1"))
        elif rel == "halfcousin1": L.append((f"hc1{c}_g3-b1-i1", f"hc1{c}_g3-b2-i1", "HC1"))
        elif rel == "cousin2":
            L += [(f"c2{c}_g4-b{a}-i1", f"c2{c}_g4-b{b}-i1", "C2") for a, b in [(1, 3), (1, 4), (2, 3), (2, 4)]]
            L += [(f"c2{c}_g4-b{a}-i1", f"c2{c}_g4-b{b}-i1", "C1") for a, b in [(1, 2), (3, 4)]]
    return L

mk_pos = {c: np.sort(g.pos.values) for c, g in mk.groupby("chrom", sort=False)}
def true_ibd(seg_path, pairs):
    s = pd.read_csv(seg_path, sep="\\t", header=None, names=["s1", "s2", "chrom", "start", "end", "type", "gs", "ge", "gl"])
    nm = np.zeros(len(s))
    for c, pos in mk_pos.items():
        m = (s.chrom == c).values; nm[m] = np.searchsorted(pos, s.end[m], side="right") - np.searchsorted(pos, s.start[m], side="left")
    s["n"] = nm; s["key"] = [tuple(sorted(x)) for x in zip(s.s1, s.s2)]
    k1 = s[s.type == "IBD1"].groupby("key").n.sum() / M; k2 = s[s.type == "IBD2"].groupby("key").n.sum() / M
    keys = [tuple(sorted((a, b))) for a, b, _ in pairs]
    return np.array([k1.get(k, 0.0) for k in keys]), np.array([k2.get(k, 0.0) for k in keys])

def build(directory, ncopy, dropout_reps, seed, layouts=None):
    layouts = layouts or LAYOUTS
    rng = np.random.default_rng(seed); frames = {k: [] for k in layouts}
    for rel in RELS:
        names, G0 = read_vcf(directory / f"funestus_pois_{rel}.vcf.gz"); idx = {n: i for i, n in enumerate(names)}
        pairs = pairs_for(rel, ncopy); k1, k2 = true_ibd(directory / f"funestus_pois_{rel}.seg", pairs)
        I = np.array([idx[a] for a, b, _ in pairs]); J = np.array([idx[b] for a, b, _ in pairs])
        # unrelated pairs: individuals from different replicates of the same pedigree type descend from different founders
        cid = np.array([n.split("_")[0] for n in names]); ua = rng.integers(0, len(names), 400); ub = rng.integers(0, len(names), 400); okp = cid[ua] != cid[ub]; ua, ub = ua[okp], ub[okp]
        for r in range(dropout_reps):
            Gd = simulate_dropout(G0, rng)
            for lname, lay in layouts.items():
                F = pair_features(Gd, I, J, lay)
                F["fine"] = [f for _, _, f in pairs]; F["true_k1"] = k1; F["true_k2"] = k2; F["true_phi"] = k1 / 4 + k2 / 2; F["rep"] = r; F["def"] = rel
                F["copy_id"] = [a.split("_")[0] for a, _, _ in pairs]; frames[lname].append(F)
                U = pair_features(Gd, ua, ub, lay); U["fine"] = "UNR"; U["true_k1"] = 0.0; U["true_k2"] = 0.0; U["true_phi"] = 0.0; U["rep"] = r; U["def"] = rel; U["copy_id"] = "unrelated"; frames[lname].append(U)
    out = {}
    for lname, fr in frames.items():
        D = pd.concat(fr, ignore_index=True); D["cls"] = D.fine.map(COARSE); out[lname] = D
    return out
""")

md("## 1. Build the training and held-out test sets")
code("""
train_by = build(PED / "train", 700, 2, seed=101)
test_by = build(PED / "geno", 150, 1, seed=202)
train_all, test_all = train_by["all markers"], test_by["all markers"]
train = train_all[(train_all.phi >= T3) & (train_all.cls != "UNR")].reset_index(drop=True); test = test_all[(test_all.phi >= T3) & (test_all.cls != "UNR")].reset_index(drop=True)
print(f"training pairs {len(train_all[train_all.cls != 'UNR']):,} -> {len(train):,} above the candidate filter (GRM >= {T3}); test {len(test_all[test_all.cls != 'UNR']):,} -> {len(test):,}")
print("pairs passing the filter, by class (train / test):")
display(pd.concat([train.cls.value_counts().reindex(CLASSES), test.cls.value_counts().reindex(CLASSES)], axis=1, keys=["train", "test"]))
print("share of each fine type passing the filter (test):"); display(test_all[test_all.cls != "UNR"].assign(pass_=test_all.phi >= T3).groupby("fine").pass_.mean().round(3).to_frame("passing").T)
""")

md("""
## 2. Does the IBD pattern carry information that kinship does not?

Distributions of the new features by true relationship in the test set (pairs above the candidate filter).
""")
code("""
FEATS_FRAC = ["phi", "ibs0_rate", "w_ibs0_zero", "w_ibs0_le1", "w_ibs2_hi", "w_ibs2_mean", "w_phi_sd", "w_phi_hi", "w_phi_lo", "het_min", "het_max"]
RUNF = ["run_ibd2like", "run_ibd2core", "run_ibd_ge1", "run_ibd_le1"]
FEATS_ALL = FEATS_FRAC + RUNF
summ = test.groupby("fine")[["phi", "ibs0_rate", "w_ibs0_zero", "w_ibs2_hi", "w_phi_sd", "true_k2"]].median().loc[["PO", "FS", "HS", "GP", "AV", "C1", "HC1", "C2"]]
display(summ.round(3))
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
for rel in ["PO", "FS", "HS", "GP", "AV"]:
    d = test[test.fine == rel]
    ax[0].scatter(d.phi, d.w_ibs2_hi, s=9, alpha=0.6, label=rel); ax[1].scatter(d.phi, d.w_ibs0_zero, s=9, alpha=0.6); ax[2].scatter(d.true_k2, d.w_ibs2_hi, s=9, alpha=0.6)
ax[0].set_xlabel("GRM kinship"); ax[0].set_ylabel("fraction of windows IBD2-like (IBS2 >= 0.9)"); ax[0].legend(fontsize=8); ax[0].set_title("IBD2-like windows vs kinship")
ax[1].set_xlabel("GRM kinship"); ax[1].set_ylabel("fraction of windows with no opposite homozygote"); ax[1].set_title("IBD >= 1 windows vs kinship")
ax[2].set_xlabel("true IBD2 fraction (ped-sim)"); ax[2].set_ylabel("IBD2-like windows (observed, with dropout)"); ax[2].set_title("IBD2 signal vs truth")
plt.tight_layout(); plt.savefig(RES / "fig_relclass_features.png", dpi=150, bbox_inches="tight"); plt.show()
""")

md("## 3. Classifiers")
code("""
def fit(feats, tr, seed=0):
    m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=250, class_weight="balanced", random_state=seed, early_stopping=True, validation_fraction=0.15, n_iter_no_change=20)
    return m.fit(tr[feats], tr.cls)

MODELS = {"threshold rule (GRM kinship)": None,
          "GRM kinship alone": ["phi"], "kinship + IBS0 rate": ["phi", "ibs0_rate"],
          "kinship + IBD window fractions + heterozygosity": FEATS_FRAC,
          "kinship + IBD pattern + heterozygosity": FEATS_ALL,
          "oracle (true kinship + true IBD2)": ["true_phi", "true_k2"]}
fitted = {k: fit(f, train) for k, f in MODELS.items() if f}

def threshold_class(phi):
    return np.select([phi > T1, phi > T2, phi > T3], ["FS", "2nd", "3rd"], "4th+")      # PO and FS are not separable by kinship alone: both are called 'FS'

def predict(name, df):
    if MODELS[name] is None: return None, threshold_class(df.phi.values)
    m = fitted[name]; pr = pd.DataFrame(m.predict_proba(df[MODELS[name]]), columns=m.classes_, index=df.index)[CLASSES]
    return pr, pr.idxmax(1).values
rows, CM, PROBS = [], {}, {}
for name in MODELS:
    pr, pred = predict(name, test)
    if pr is not None: PROBS[name] = pr
    y = test.cls.values; cm = pd.crosstab(pd.Series(y, name="true"), pd.Series(pred, name="predicted")).reindex(index=CLASSES, columns=CLASSES, fill_value=0); CM[name] = cm
    rec = {c: (cm.loc[c, c] / max(cm.loc[c].sum(), 1)) for c in CLASSES}
    row = dict(model=name, accuracy=(pred == y).mean(), balanced_accuracy=np.mean(list(rec.values())), **{f"recall_{c}": v for c, v in rec.items()})
    if MODELS[name]: row["log_loss"] = -np.mean(np.log(np.clip(pr.values[np.arange(len(y)), [CLASSES.index(c) for c in y]], 1e-6, 1)))
    rows.append(row)
res = pd.DataFrame(rows); display(res.round(3)); res.round(4).to_csv(RES / "relclass_performance.csv", index=False)
""")
code("""
for name in ["threshold rule (GRM kinship)", "GRM kinship alone", "kinship + IBD pattern + heterozygosity", "oracle (true kinship + true IBD2)"]:
    print(name); display(CM[name])
fine_pred = PROBS["kinship + IBD pattern + heterozygosity"].idxmax(1)
print("Where do the fine relationship types land (all-feature model; rows = true type, columns = predicted class):")
display(pd.crosstab(test.fine, fine_pred).reindex(index=["PO", "FS", "HS", "GP", "AV", "C1", "HC1", "C2"], columns=CLASSES, fill_value=0))
""")
code("""
# The CKMR-relevant question: identifying full siblings. FS vs everything else, by model (balanced posteriors).
rows = []
y_fs = (test.cls == "FS").values
for name in MODELS:
    if MODELS[name] is None:
        pred_fs = threshold_class(test.phi.values) == "FS"; rows.append(dict(model=name, auc=np.nan, precision_at_pred=(y_fs & pred_fs).sum() / max(pred_fs.sum(), 1), recall=(y_fs & pred_fs).sum() / y_fs.sum(), called=int(pred_fs.sum()), true_FS=int(y_fs.sum())))
        continue
    p = PROBS[name]["FS"].values; pred_fs = p >= 0.5
    rows.append(dict(model=name, auc=roc_auc_score(y_fs, p), precision_at_pred=(y_fs & pred_fs).sum() / max(pred_fs.sum(), 1), recall=(y_fs & pred_fs).sum() / y_fs.sum(), called=int(pred_fs.sum()), true_FS=int(y_fs.sum())))
fsd = pd.DataFrame(rows); display(fsd.round(3)); fsd.round(4).to_csv(RES / "relclass_fs_detection.csv", index=False)
# expected FS count: the sum of posteriors against the true count (a posterior-weighted k for CKMR)
for name in ["GRM kinship alone", "kinship + IBD pattern + heterozygosity", "oracle (true kinship + true IBD2)"]:
    print(f"{name}: sum of P(FS) = {PROBS[name]['FS'].sum():.1f} vs true FS pairs {int(y_fs.sum())}; sum of P(PO) = {PROBS[name]['PO'].sum():.1f} vs true {int((test.cls == 'PO').sum())}")
""")
code("""
# Calibration of P(FS): predicted probability bins vs observed frequency of FS (test set; balanced classes, so this is calibration under equal priors)
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for name, c in [("GRM kinship alone", "C1"), ("kinship + IBD pattern + heterozygosity", "C2"), ("oracle (true kinship + true IBD2)", "C3")]:
    p = PROBS[name]["FS"].values; b = pd.cut(p, [0, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0], include_lowest=True)
    g = pd.DataFrame(dict(p=p, y=y_fs)).groupby(b, observed=True).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    ax[0].plot(g.p, g.y, marker="o", color=c, label=name)
ax[0].plot([0, 1], [0, 1], "k:"); ax[0].set_xlabel("predicted P(FS)"); ax[0].set_ylabel("observed fraction FS"); ax[0].legend(fontsize=8); ax[0].set_title("Calibration of P(FS)")
perf = res.set_index("model")[[f"recall_{c}" for c in CLASSES]].drop("oracle (true kinship + true IBD2)").T
perf.plot.bar(ax=ax[1]); ax[1].set_ylabel("recall"); ax[1].set_title("Per-class recall"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(RES / "fig_relclass_performance.png", dpi=150, bbox_inches="tight"); plt.show()
""")

md("""
## 4. Application to the AnoKin pairs

Features are computed for the 71 candidate pairs of notebook 05 from the real genotypes (same markers, windows and allele frequencies). Posteriors assume equal class priors (the classifier was trained on balanced classes);
other priors are applied by Bayes' rule below. Pairs flagged for adjacent wells or excess heterozygosity (notebook 05) are shown with their flags.
""")
code("""
kp = pd.read_csv(DATA / "kin_pairs.csv")
sid = {s: i for i, s in enumerate(geno_a.columns)}
I = kp.sample_1.map(sid).values; J = kp.sample_2.map(sid).values
Fr = pair_features(G_real, I, J, LAYOUTS["all markers"])
real = pd.concat([kp[["sample_1", "sample_2", "kinship", "relationship", "adjacent_wells", "excess_het"]].reset_index(drop=True), Fr.drop(columns=["phi"]).rename(columns={})], axis=1)
real["phi"] = Fr.phi.values
m_all = fitted["kinship + IBD pattern + heterozygosity"]; m_k = fitted["GRM kinship alone"]
pa = pd.DataFrame(m_all.predict_proba(Fr[FEATS_ALL]), columns=m_all.classes_)[CLASSES]; pk = pd.DataFrame(m_k.predict_proba(Fr[["phi"]]), columns=m_k.classes_)[CLASSES]
out = pd.concat([real[["sample_1", "sample_2", "phi", "relationship", "adjacent_wells", "excess_het"]], real[["w_ibs0_zero", "w_ibs2_hi", "het_min", "het_max"]], pa.add_prefix("P_"), pk.add_prefix("Pk_")], axis=1)
out["best"] = pa.idxmax(axis=1).values; out["best_P"] = pa.max(axis=1).values
out = out.sort_values("phi", ascending=False).reset_index(drop=True)
out.round(4).to_csv(RES / "relclass_anokin_pairs.csv", index=False)
print("Top 12 candidate pairs:"); display(out.head(12)[["sample_1", "sample_2", "phi", "relationship", "adjacent_wells", "excess_het", "w_ibs2_hi", "P_PO", "P_FS", "P_2nd", "P_3rd", "P_4th+", "best", "Pk_FS", "Pk_2nd"]].round(3))
print("Sum of posteriors over the 71 candidate pairs (all-feature model):"); print(pa.sum().round(2).to_dict())
""")
code("""
# Posterior-weighted CKMR count: draw each pair's class from its posterior, count FS (and PO+FS), and convert to N = n(n-1)/(2k)
rng = np.random.default_rng(5); n_a = G_real.shape[1]
flag = (out.adjacent_wells | out.excess_het).values
PA = out[[f"P_{c}" for c in CLASSES]].values
def draw(P, mask):
    cum = P.cumsum(1); u = rng.random((4000, len(P)))[:, :, None]; lab = (u > cum[None]).sum(2); lab = np.minimum(lab, len(CLASSES) - 1)
    return lab
lab = draw(PA, None)
rows = []
for name, sel in [("all 71 candidate pairs", np.ones(len(out), bool)), ("excluding flagged pairs (adjacent wells / excess heterozygosity)", ~flag)]:
    kfs = (lab[:, sel] == CLASSES.index("FS")).sum(1); kpf = ((lab[:, sel] == CLASSES.index("FS")) | (lab[:, sel] == CLASSES.index("PO"))).sum(1)
    for lbl, k in [("FS", kfs), ("PO + FS", kpf)]:
        ok = k > 0; N = n_a * (n_a - 1) / (2 * np.maximum(k, 1))
        rows.append(dict(pairs=name, count=lbl, expected_k=k.mean(), k_2_5=np.percentile(k, 2.5), k_97_5=np.percentile(k, 97.5), N_hat_at_mean_k=n_a * (n_a - 1) / (2 * k.mean()), N_2_5=np.percentile(N[ok], 2.5), N_97_5=np.percentile(N[ok], 97.5)))
ck = pd.DataFrame(rows); display(ck.round(1)); ck.round(3).to_csv(RES / "relclass_anokin_ckmr.csv", index=False)
print("For comparison: threshold rule k (GRM > 0.177) = 4, N-hat 87,258 (section 12).")
# sensitivity to the class prior: odds of FS vs second-degree pairs among candidates
rows = []
for odds in (1, 3, 10):                       # prior second-degree pairs per FS pair
    prior = np.array([1, 1, odds, odds, odds], float); prior /= prior.sum()
    Pp = pa.values * (prior / 0.2)                       # the classifier was trained with equal class priors (0.2 each)
    Pp = Pp / Pp.sum(1, keepdims=True)
    rows.append(dict(prior_2nd_per_FS=odds, expected_FS=Pp[:, CLASSES.index("FS")].sum(), expected_FS_unflagged=Pp[~flag, CLASSES.index("FS")].sum()))
ps = pd.DataFrame(rows); display(ps.round(2)); ps.round(3).to_csv(RES / "relclass_prior_sensitivity.csv", index=False)
""")

md("""
## 5. Robustness: inversion-masked markers

About a quarter of the usable AnoKin markers lie inside the published inversions (2Rt/2Ra/2Rh/3Ra/3Rb/3La, Science adu3596 Table S2). Karyotype-driven allele sharing could create spurious window patterns that the inversion-free
simulations never saw. The same features are recomputed on the markers outside the inversions (about 5,200; both the simulated pedigrees and the real data), the classifier is retrained, and the AnoKin pairs are reclassified.
""")
code("""
trm_all, tem_all = train_by["inversions masked"], test_by["inversions masked"]
trm = trm_all[(trm_all.phi >= T3) & (trm_all.cls != "UNR")].reset_index(drop=True); tem = tem_all[(tem_all.phi >= T3) & (tem_all.cls != "UNR")].reset_index(drop=True)
rows = []
for name, feats in [("GRM kinship alone", ["phi"]), ("kinship + IBD pattern + heterozygosity", FEATS_ALL)]:
    m = fit(feats, trm); pr = pd.DataFrame(m.predict_proba(tem[feats]), columns=m.classes_)[CLASSES]; pred = pr.idxmax(axis=1).values; y = tem.cls.values
    cm = pd.crosstab(pd.Series(y, name="true"), pd.Series(pred, name="predicted")).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    rows.append(dict(markers="inversions masked", model=name, pairs=len(tem), accuracy=(pred == y).mean(), recall_PO=cm.loc["PO", "PO"] / cm.loc["PO"].sum(), recall_FS=cm.loc["FS", "FS"] / cm.loc["FS"].sum(),
                     FS_auc=roc_auc_score((y == "FS"), pr["FS"].values), PO_FS_confusions=int(cm.loc["PO", "FS"] + cm.loc["FS", "PO"])))
    if feats == FEATS_ALL: m_mask = m
mrob = pd.DataFrame(rows)
allm = res.set_index("model").loc[["GRM kinship alone", "kinship + IBD pattern + heterozygosity"]].reset_index()
for i, rw in allm.iterrows():
    cm = CM[rw.model]; mrob.loc[len(mrob)] = dict(markers="all markers", model=rw.model, pairs=len(test), accuracy=rw.accuracy, recall_PO=rw.recall_PO, recall_FS=rw.recall_FS,
                                                   FS_auc=roc_auc_score(y_fs, PROBS[rw.model]["FS"].values), PO_FS_confusions=int(cm.loc["PO", "FS"] + cm.loc["FS", "PO"]))
display(mrob.sort_values(["model", "markers"]).round(3)); mrob.round(4).to_csv(RES / "relclass_inversion_masked.csv", index=False)
Fm = pair_features(G_real, I, J, LAYOUTS["inversions masked"]); pm = pd.DataFrame(m_mask.predict_proba(Fm[FEATS_ALL]), columns=m_mask.classes_)[CLASSES]
cmp_ = pd.concat([out.reset_index(drop=True)[["sample_1", "sample_2", "phi"]].head(0)], axis=1)
real_cmp = pd.DataFrame(dict(sample_1=kp.sample_1, sample_2=kp.sample_2, relationship=kp.relationship, phi_all=Fr.phi.values, phi_masked=Fm.phi.values,
                             P_FS_all=pa.FS.values, P_FS_masked=pm.FS.values, P_PO_all=pa.PO.values, P_PO_masked=pm.PO.values, P_2nd_all=pa["2nd"].values, P_2nd_masked=pm["2nd"].values)).sort_values("phi_all", ascending=False)
print("AnoKin pairs: all markers vs inversion-masked markers"); display(real_cmp.head(10).round(3)); real_cmp.round(4).to_csv(RES / "relclass_anokin_inversion_masked.csv", index=False)
""")

md("""
## 6. Do the IBD-pattern features hold up on real data?

Everything above is validated on simulated pedigrees. The checks below test the features against real data: (a) are real unrelated pairs distributed like simulated ones (a mismatch would create false IBD signals)? (b) does the real signal in candidate pairs look like contiguous IBD blocks?
(c) is there random genotyping error that the simulation lacks? (d) how many markers are needed? (e) on real Siaya pairs, where WGS gives the true IBD pattern at high density, do features from only the DArT-equivalent sites recover it?
""")
code("""
# (a) real vs simulated unrelated pairs
kp0 = pd.read_csv(DATA / "kin_pairs.csv"); sid0 = {s_: i for i, s_ in enumerate(geno_a.columns)}
bad = set(kp0.sample_1) | set(kp0.sample_2)
Hr = (G_real == 1).sum(0) / np.maximum((G_real >= 0).sum(0), 1) / LAYOUTS["all markers"]["HE"]
okk = [i for s_, i in sid0.items() if s_ not in bad and Hr[i] <= 1.2]
rng6 = np.random.default_rng(1)
Iu = rng6.choice(okk, 6000); Ju = rng6.choice(okk, 6000); kk = Iu != Ju
real_unr = pair_features(G_real, Iu[kk], Ju[kk], LAYOUTS["all markers"])
sim_unr = test_all[test_all.fine == "UNR"]
colsU = ["phi", "ibs0_rate", "w_ibs0_zero", "w_ibs2_hi", "w_ibs2_mean", "w_phi_sd", "w_phi_hi", "run_ibd2like", "run_ibd_ge1"]
tab = pd.concat([real_unr[colsU].quantile([0.5, 0.99]).T.add_prefix("real_"), sim_unr[colsU].quantile([0.5, 0.99]).T.add_prefix("sim_")], axis=1)
tab["real_max"] = real_unr[colsU].max(); tab["sim_max"] = sim_unr[colsU].max()
print(f"real unrelated AnoKin pairs {len(real_unr):,} vs simulated unrelated pairs with dropout {len(sim_unr):,}"); display(tab.round(3)); tab.round(4).to_csv(RES / "relclass_trust_unrelated.csv")
""")
code("""
# (b) contiguity: longest run of consecutive windows (about 2 Mb each; 92 in total), real pairs vs simulated types
def window_tracks(G, I, J, lay=LAYOUTS["all markers"]):
    G = G[lay["rows"]]; ws = lay["wstart"]; gi, gj = G[:, I], G[:, J]; both = (gi >= 0) & (gj >= 0)
    opp = both & (((gi == 0) & (gj == 2)) | ((gi == 2) & (gj == 0))); same = both & (gi == gj)
    wo = np.add.reduceat(opp.astype(np.int32), ws, axis=0); wsame = np.add.reduceat(same.astype(np.int32), ws, axis=0); wb = np.add.reduceat(both.astype(np.int32), ws, axis=0)
    return wo, wsame / np.maximum(wb, 1)
rows = [dict(group="real unrelated pairs", n=len(real_unr), ibd2like_run_median=real_unr.run_ibd2like.median(), ibd2like_run_max=real_unr.run_ibd2like.max(), ibd_ge1_run_median=real_unr.run_ibd_ge1.median(), ibd_ge1_run_max=real_unr.run_ibd_ge1.max())]
for f_ in ["PO", "FS", "HS", "GP", "AV", "C1"]:
    d = test_all[test_all.fine == f_]
    rows.append(dict(group=f"simulated {f_}", n=len(d), ibd2like_run_median=d.run_ibd2like.median(), ibd2like_run_p5=d.run_ibd2like.quantile(0.05), ibd2like_run_p95=d.run_ibd2like.quantile(0.95), ibd_ge1_run_median=d.run_ibd_ge1.median(), ibd_ge1_run_p5=d.run_ibd_ge1.quantile(0.05), ibd_ge1_run_p95=d.run_ibd_ge1.quantile(0.95)))
kp0 = kp0.copy(); Fk = pair_features(G_real, kp0.sample_1.map(sid0).values, kp0.sample_2.map(sid0).values, LAYOUTS["all markers"])
for i in range(9):
    rows.append(dict(group=f"real {kp0.relationship[i]} {kp0.sample_1[i][-6:]} x {kp0.sample_2[i][-6:]} (adjacent wells: {kp0.adjacent_wells[i]}, excess het: {kp0.excess_het[i]})", n=1, ibd2like_run_median=Fk.run_ibd2like[i], ibd_ge1_run_median=Fk.run_ibd_ge1[i]))
t3 = Fk[kp0.relationship.values == "3rd"]; rows.append(dict(group="real third-degree pairs (62)", n=len(t3), ibd2like_run_median=t3.run_ibd2like.median(), ibd2like_run_max=t3.run_ibd2like.max(), ibd_ge1_run_median=t3.run_ibd_ge1.median(), ibd_ge1_run_max=t3.run_ibd_ge1.max()))
runs = pd.DataFrame(rows); display(runs.round(1)); runs.round(2).to_csv(RES / "relclass_trust_runs.csv", index=False)
wo, ib2 = window_tracks(G_real, kp0.sample_1.map(sid0).values[:5], kp0.sample_2.map(sid0).values[:5]); wu, iu_ = window_tracks(G_real, Iu[kk][:1], Ju[kk][:1])
fig, axes = plt.subplots(6, 1, figsize=(13, 10), sharex=True)
for ax, c_, ttl in zip(axes[:4], range(4), ["FS (excess heterozygosity)", "FS (clean, cross-plate)", "FS (adjacent wells)", "FS (clean)"]):
    ax.plot(ib2[:, c_], lw=1.2); ax.axhline(0.9, color="grey", ls=":"); ax.set_ylim(0.6, 1.02); ax.set_ylabel("IBS2"); ax.set_title(f"{ttl}  {kp0.sample_1[c_][-6:]} x {kp0.sample_2[c_][-6:]}", fontsize=9)
    a2 = ax.twinx(); a2.bar(range(len(wo)), wo[:, c_], color="C3", alpha=0.4); a2.set_ylabel("IBS0 count", color="C3")
axes[4].plot(ib2[:, 4], lw=1.2); axes[4].set_ylim(0.6, 1.02); axes[4].set_title("'second-degree' artefact pair (adjacent wells)", fontsize=9); a2 = axes[4].twinx(); a2.bar(range(len(wo)), wo[:, 4], color="C3", alpha=0.4)
axes[5].plot(iu_[:, 0], lw=1.2); axes[5].set_ylim(0.6, 1.02); axes[5].set_title("real unrelated pair", fontsize=9); a2 = axes[5].twinx(); a2.bar(range(len(wu)), wu[:, 0], color="C3", alpha=0.4); axes[5].set_xlabel("window (2RL then 3RL)")
plt.tight_layout(); plt.savefig(RES / "fig_relclass_tracks.png", dpi=130, bbox_inches="tight"); plt.show()
""")
code("""
# (c) random genotyping error: opposite homozygotes inside true-IBD2 windows (IBS2 >= 0.97). Real clean FS pairs vs simulated FS with added random error
wo4, ib4 = window_tracks(G_real, kp0.sample_1.map(sid0).values[:4], kp0.sample_2.map(sid0).values[:4])
rows = []
for c_, nm in enumerate(["917698 x 915794 (excess het)", "915423 x 916899 (clean)", "915332 x 914830 (adjacent wells)", "915455 x 846123 (clean)"]):
    m_ = ib4[:, c_] >= 0.97; rows.append(dict(source=f"real FS-level pair {nm}", core_windows=int(m_.sum()), ibs0_per_core_window=wo4[m_, c_].mean() if m_.any() else np.nan))
names, G0 = read_vcf(PED / "geno" / "funestus_pois_fs.vcf.gz"); idx = {n: i for i, n in enumerate(names)}
pf = pairs_for("fs", 150); si = np.array([idx[a] for a, _, _ in pf]); sj = np.array([idx[b] for _, b, _ in pf]); rng7 = np.random.default_rng(3)
def add_err(G, rate):
    out = G.copy(); m_ = (rng7.random(G.shape) < rate) & (G >= 0); out[m_] = (out[m_] + rng7.integers(1, 3, m_.sum())) % 3; return out
Gdrop = simulate_dropout(G0, rng7)
for rate in (0.0, 0.001, 0.002, 0.005):
    w1, w2 = window_tracks(add_err(Gdrop, rate), si, sj); m_ = w2 >= 0.97
    rows.append(dict(source=f"simulated FS, dropout + random genotype error {rate}", core_windows=int(m_.sum()), ibs0_per_core_window=w1[m_].mean()))
err = pd.DataFrame(rows); display(err.round(3)); err.round(4).to_csv(RES / "relclass_trust_error.csv", index=False)
""")
code("""
# (d) how many markers are needed? Retrain on random subsets of the markers (window size kept at about 2 Mb)
def make_layout_f(keep, wmark):
    rows_ = np.where(keep)[0]; sub = mk.iloc[rows_]; ws, wl, off = [], [], 0
    for c, g in sub.groupby("chrom", sort=False):
        n = len(g); nw = max(1, n // wmark); b_ = np.linspace(0, n, nw + 1).astype(int); ws += list(off + b_[:-1]); wl += list(np.diff(b_)); off += n
    P = P_AF[rows_]; return dict(rows=rows_, P=P, wstart=np.array(ws), wlen=np.array(wl), M=len(rows_), HE=np.mean(2 * P * (1 - P)))
rs = np.random.default_rng(7); LAY_LC = {}
for f in (1.0, 0.5, 0.25, 0.125):
    keep = np.ones(M, bool) if f == 1.0 else np.isin(np.arange(M), rs.choice(M, int(M * f), replace=False))
    LAY_LC[f] = make_layout_f(keep, max(8, int(round(100 * f))))
trL = build(PED / "train", 700, 2, seed=101, layouts=LAY_LC); teL = build(PED / "geno", 150, 1, seed=202, layouts=LAY_LC)
rows = []
for f in LAY_LC:
    tr_ = trL[f][(trL[f].phi >= T3) & (trL[f].cls != "UNR")]; te_ = teL[f][(teL[f].phi >= T3) & (teL[f].cls != "UNR")]
    for name, feats in [("kinship alone", ["phi"]), ("all features", FEATS_ALL), ("without IBS0 features", [x for x in FEATS_ALL if "ibs0" not in x and x != "run_ibd_le1" and x != "run_ibd_ge1"])]:
        m = fit(feats, tr_); pr = pd.DataFrame(m.predict_proba(te_[feats]), columns=m.classes_)[CLASSES]; pred = pr.idxmax(axis=1).values; y = te_.cls.values
        cm = pd.crosstab(pd.Series(y), pd.Series(pred)).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
        rows.append(dict(markers=LAY_LC[f]["M"], model=name, accuracy=(pred == y).mean(), FS_auc=roc_auc_score(y == "FS", pr["FS"]), FS_recall=cm.loc["FS", "FS"] / cm.loc["FS"].sum(), PO_FS_confusions=int(cm.loc["PO", "FS"] + cm.loc["FS", "PO"])))
lc = pd.DataFrame(rows); display(lc.pivot_table(index=["markers", "model"], values=["accuracy", "FS_auc", "FS_recall", "PO_FS_confusions"]).round(3)); lc.round(4).to_csv(RES / "relclass_learning_curve.csv", index=False)
""")
code("""
# (e) real-data concordance with WGS: Siaya Af1 samples. IBD windows from ~700k WGS markers (the 'truth') vs features from only the DArT-equivalent sites (no dropout, real LD and structure)
from scipy.stats import spearmanr
smp = pd.read_csv(RES / "af1_siaya_samples.csv").set_index("sample_id")
wz = [np.load(RES / f"af1_siaya_wgs_{c}.npz", allow_pickle=True) for c in ["2RL", "3RL"]]; ids_s = wz[0]["samples"].astype(str)
Gw = np.concatenate([z["geno"] for z in wz]); chr_w = np.concatenate([[c] * len(z["geno"]) for c, z in zip(["2RL", "3RL"], wz)]); pos_w = np.concatenate([z["pos"] for z in wz])
dz = [np.load(RES / f"af1_siaya_dart_{c}.npz", allow_pickle=True) for c in ["2RL", "3RL"]]
Gd_s = np.concatenate([z["geno"] for z in dz]); aid = np.concatenate([z["alleleid"] for z in dz]).astype(str)
ixs = pd.read_csv(RES / "af1_site_intersection.csv").set_index("AlleleID"); sel_ = ixs.loc[aid, "dropout_filtered"].values.astype(bool); aid = aid[sel_]; Gd_s = Gd_s[sel_]
dm = ixs.loc[aid, ["chrom", "pos"]].reset_index(); o_ = np.lexsort((dm.pos.values, dm.chrom.map({"2RL": 0, "3RL": 1}).values)); dm = dm.iloc[o_].reset_index(drop=True); Gd_s = Gd_s[o_]
sm_ = smp.loc[ids_s]; kp_ = ((sm_.mean_cov >= 10) & (sm_.contam_pct <= 3)).values; ids_s = ids_s[kp_]; Gw = Gw[:, kp_]; Gd_s = Gd_s[:, kp_]
Pd = np.clip(np.nanmean(np.where(Gd_s >= 0, Gd_s, np.nan).astype(float), axis=1) / 2, 1e-3, 1 - 1e-3).astype(np.float32)
ws_, wl_, off, wpos = [], [], 0, []
for c in ["2RL", "3RL"]:
    g = dm[dm.chrom == c]; n = len(g); nw = max(1, int(round(n / (Gd_s.shape[0] / 92)))); b_ = np.linspace(0, n, nw + 1).astype(int)
    ws_ += list(off + b_[:-1]); wl_ += list(np.diff(b_)); wpos += [(c, int(g.pos.values[x])) for x in b_[:-1]]; off += n
lay_s = dict(rows=np.arange(Gd_s.shape[0]), P=Pd, wstart=np.array(ws_), wlen=np.array(wl_), M=Gd_s.shape[0], HE=np.mean(2 * Pd * (1 - Pd)))
wg_start = []
for c in ["2RL", "3RL"]:
    pc = np.where(chr_w == c)[0]
    for (cc, p0) in [w for w in wpos if w[0] == c]: wg_start.append(pc[0] + np.searchsorted(pos_w[pc], p0))
wg_start = np.array(wg_start)
def king_wgs(G, block=200_000):
    n = G.shape[1]; hh = np.zeros((n, n)); ibs0 = np.zeros((n, n)); nh = np.zeros(n)
    for a in range(0, G.shape[0], block):
        g = G[a:a + block].T; h = (g == 1).astype(np.float32); h0 = (g == 0).astype(np.float32); h2 = (g == 2).astype(np.float32)
        hh += h @ h.T; x = h0 @ h2.T; ibs0 += x + x.T; nh += h.sum(1)
    k = (hh - 2 * ibs0) / (nh[:, None] + nh[None, :]); np.fill_diagonal(k, 0.5); return k
inv_w = np.zeros(len(pos_w), bool)
for c_, s_, e_ in INV.values(): inv_w |= (chr_w == c_) & (pos_w >= s_) & (pos_w <= e_)
Kw = king_wgs(Gw[~inv_w]); iu_s = np.triu_indices(len(ids_s), 1); kv = Kw[iu_s]
rng8 = np.random.default_rng(5); close = np.where(kv > 0.0884)[0]; unr = rng8.choice(np.where(kv < 0.0442)[0], 3000, replace=False)
sel_idx = np.r_[close, unr]; Is, Js = iu_s[0][sel_idx], iu_s[1][sel_idx]; kin_w = kv[sel_idx]; isclose = np.arange(len(Is)) < len(close)
Fd = pair_features(Gd_s, Is, Js, lay_s)
ibs0w, ibs2w = [], []
for a in range(0, len(Is), 200):
    gi, gj = Gw[:, Is[a:a + 200]], Gw[:, Js[a:a + 200]]; both = (gi >= 0) & (gj >= 0)
    opp = both & (((gi == 0) & (gj == 2)) | ((gi == 2) & (gj == 0))); same = both & (gi == gj)
    wo_ = np.add.reduceat(opp.astype(np.int32), wg_start, axis=0); wsm = np.add.reduceat(same.astype(np.int32), wg_start, axis=0); wb_ = np.add.reduceat(both.astype(np.int32), wg_start, axis=0)
    ibs0w.append(wo_ / np.maximum(wb_, 1)); ibs2w.append(wsm / np.maximum(wb_, 1))
ibs0w, ibs2w = np.concatenate(ibs0w, axis=1), np.concatenate(ibs2w, axis=1)
k2w = ((ibs2w >= 0.97) & (ibs0w < 0.002)).mean(0); k0w = (ibs0w >= 0.01).mean(0)
rows = [dict(check="WGS-defined IBD2 window fraction, close pairs / unrelated pairs", value=f"median {np.median(k2w[isclose]):.3f} (n={isclose.sum()}) / max {k2w[~isclose].max():.3f}"),
        dict(check="Spearman: DArT-equivalent IBD2-like window fraction vs WGS IBD2 fraction (close pairs)", value=f"{spearmanr(Fd.w_ibs2_hi[isclose], k2w[isclose])[0]:.3f}"),
        dict(check="Spearman: DArT-equivalent IBD>=1 window fraction vs WGS (1 - IBD0 fraction)", value=f"{spearmanr(Fd.w_ibs0_zero[isclose], 1 - k0w[isclose])[0]:.3f}"),
        dict(check="Spearman: DArT-equivalent GRM kinship vs WGS kinship", value=f"{spearmanr(Fd.phi[isclose], kin_w[isclose])[0]:.3f}"),
        dict(check="DArT-equivalent IBD2-like window fraction in unrelated pairs: 99th percentile / max", value=f"{Fd.w_ibs2_hi[~isclose].quantile(0.99):.3f} / {Fd.w_ibs2_hi[~isclose].max():.3f}")]
# the classifier trained on simulation, applied to the real Siaya pairs (DArT-equivalent features)
m_main = fitted["kinship + IBD pattern + heterozygosity"]; cand = Fd.phi.values >= T3
prs = pd.DataFrame(m_main.predict_proba(Fd.loc[cand, FEATS_ALL]), columns=m_main.classes_)[CLASSES]; pred_s = prs.idxmax(axis=1).values; k2c = k2w[cand]
fsT = test_all[test_all.fine == "FS"]
rows += [dict(check="simulated full siblings: true IBD2 fraction P(<0.02) / P(<0.10) / median", value=f"{(fsT.true_k2 < 0.02).mean():.2f} / {(fsT.true_k2 < 0.10).mean():.2f} / {fsT.true_k2.median():.3f}"),
         dict(check=f"real Siaya pairs predicted FS (n={(pred_s == 'FS').sum()}): WGS IBD2 fraction P(<0.02) / P(<0.10) / median", value=f"{(k2c[pred_s == 'FS'] < 0.02).mean():.2f} / {(k2c[pred_s == 'FS'] < 0.10).mean():.2f} / {np.median(k2c[pred_s == 'FS']):.3f}"),
         dict(check=f"real pairs with clear WGS IBD2 (>= 0.02; only full siblings have IBD2; n={(k2c >= 0.02).sum()}): fraction predicted FS", value=f"{(pred_s[k2c >= 0.02] == 'FS').mean():.3f}"),
         dict(check="real Siaya pairs predicted PO", value=str(int((pred_s == "PO").sum())))]
conc = pd.DataFrame(rows); display(conc); conc.to_csv(RES / "relclass_siaya_concordance.csv", index=False)
""")

md("## Summary")
code("""
r = res.set_index("model")
print(f"- Overall accuracy on held-out pairs: threshold rule {r.loc['threshold rule (GRM kinship)','accuracy']:.2f}; kinship alone {r.loc['GRM kinship alone','accuracy']:.2f}; all features {r.loc['kinship + IBD pattern + heterozygosity','accuracy']:.2f}; oracle {r.loc['oracle (true kinship + true IBD2)','accuracy']:.2f}.")
print(f"- Full-sibling recall / FS-called precision: " + "; ".join(f"{row.model}: {row.recall:.2f} / {row.precision_at_pred:.2f}" for row in fsd.itertuples()))
""")

nb = nbf.v4.new_notebook(cells=C)
nb.metadata = {"kernelspec": {"display_name": "AnoKin", "language": "python", "name": "anokin"}, "language_info": {"name": "python"}}
nbf.write(nb, "notebooks/13_relationship_classification.ipynb")
print("wrote notebook with", len(C), "cells")
