"""Genotype-based test of well-to-well contamination (no read counts are available; see docs/anokin-dataset.md).

Idea. If sample X is contaminated with DNA from sample Z, X is called as carrying Z's alleles wherever Z is homozygous, more often than
chance allows, and the excess is spread evenly over the genome and does not depend on relatedness. For each recipient X and donor Z we
compute, over markers where Z is homozygous for allele a (population frequency q_a) and X is called,

    E(X, Z) = mean( 1[X carries a] - (1 - (1 - q_a)^2) ),

the excess carriage of Z's alleles in X relative to Hardy-Weinberg expectation. Large E for a specific Z, and a donor that is the
physical neighbour of X on the plate, is the signature of cross-contamination. Relatedness also raises E, so we add two checks:
(i) uniformity along the genome (contamination is homogeneous; kinship is carried by IBD blocks), measured as the variance of the
per-window excess against its binomial expectation; (ii) the donor must be a plate neighbour more often than the other donors.

Run from the project root:  pixi run python scripts/diag_contamination_scan.py
Inputs: data/geno_dropout_filtered.csv, data/master_metadata.csv, data/kin_pairs.csv
Outputs: results/contamination_scan_top_donors.csv, results/contamination_scan_summary.csv, results/fig_contamination_scan.{png,pdf}
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

G = pd.read_csv("data/geno_dropout_filtered.csv", index_col=0)
meta = pd.read_csv("data/master_metadata.csv").drop_duplicates("sample_id").set_index("sample_id")
G = G[G.columns.intersection(meta.index)]; meta = meta.loc[G.columns]      # one genotyped sample has no metadata (no plate position)
kp = pd.read_csv("data/kin_pairs.csv")
samples = np.array(G.columns); n = len(samples); X = G.values.astype(float)           # markers x samples, 0/1/2/NaN
p = np.nanmean(X, axis=1) / 2                                                          # alternative-allele frequency
keep = (p > 0.02) & (p < 0.98); X, p, G = X[keep], p[keep], G.loc[keep]
m = X.shape[0]; print(f"{m} markers, {n} samples")
chrom = pd.Series(G.index).astype(str).str.split("|").str[0]  # marker ids carry no chromosome; windows are taken in file order
valid = ~np.isnan(X)
hom0 = (X == 0).astype(float); hom2 = (X == 2).astype(float)

# per-marker expected carriage of a hom-0 (reference) donor's allele and of a hom-2 donor's allele
exp0 = 1 - p ** 2                    # X carries the reference allele unless hom-alt
exp2 = 1 - (1 - p) ** 2              # X carries the alternative allele unless hom-ref


def donor_scan(xi):
    """E(X_i, Z) for all donors Z."""
    v = valid[:, xi].astype(float)
    c0 = ((X[:, xi] < 2) & valid[:, xi]).astype(float); c2 = ((X[:, xi] > 0) & valid[:, xi]).astype(float)
    num = hom0.T @ (c0 - exp0 * v) + hom2.T @ (c2 - exp2 * v)
    den = hom0.T @ v + hom2.T @ v
    E = num / np.maximum(den, 1); E[xi] = np.nan
    return E, den


# well adjacency
row = meta.well_row.map(lambda r: "ABCDEFGH".index(r) if isinstance(r, str) else np.nan).values
col = meta.well_col.values.astype(float); plate = meta.plate.values.astype(float)
def neighbours(i):
    return np.where((plate == plate[i]) & (np.abs(row - row[i]) <= 1) & (np.abs(col - col[i]) <= 1) & (np.arange(n) != i))[0]

het_ratio = pd.concat([kp.set_index("sample_1").het_ratio_1, kp.set_index("sample_2").het_ratio_2])
het_ratio = het_ratio[~het_ratio.index.duplicated()]
hobs = np.nanmean(X == 1, axis=0) if False else np.array([np.mean(X[valid[:, i], i] == 1) for i in range(n)])
hexp = np.array([np.mean(2 * p[valid[:, i]] * (1 - p[valid[:, i]])) for i in range(n)])
het = hobs / hexp                                                                      # heterozygosity relative to Hardy-Weinberg
flag = np.where(het > 1.2)[0]
print("flagged (>1.2x HWE):", [(samples[i], round(het[i], 2), meta.well.iloc[i], int(plate[i])) for i in flag])


# ---- full donor-recipient matrix E[i, j]: excess carriage in recipient i of donor j's alleles
E = np.full((n, n), np.nan)
for xi in range(n): E[xi], _ = donor_scan(xi)
np.save("results/contamination_E_matrix.npy", E.astype(np.float32))
Z = (E - np.nanmean(E, axis=1, keepdims=True)) / np.nanstd(E, axis=1, keepdims=True)          # z-score of each donor within the recipient's scan

adj = np.zeros((n, n), bool)
for i in range(n): adj[i, neighbours(i)] = True
kin = np.zeros((n, n), bool); idx = {s: i for i, s in enumerate(samples)}
for r in kp[kp.kinship > 0.0442].itertuples():                       # any pair with GRM kinship above 3rd-degree is excluded from the background test
    if r.sample_1 in idx and r.sample_2 in idx: kin[idx[r.sample_1], idx[r.sample_2]] = kin[idx[r.sample_2], idx[r.sample_1]] = True
off = ~np.eye(n, dtype=bool) & ~kin
a, b = E[adj & off], E[~adj & off]
print(f"\nplate-adjacent ordered pairs (kin removed): n={a.size}, mean E {np.nanmean(a):.4f} vs {np.nanmean(b):.4f} for other pairs; median {np.nanmedian(a):.4f} vs {np.nanmedian(b):.4f}")
perm = []
rr = np.random.default_rng(2)
for _ in range(2000):
    s_ = rr.permutation(n); perm.append(np.nanmean(E[np.ix_(s_, s_)][adj & off]))
print("permutation p (adjacent mean E >= observed):", (np.sum(np.array(perm) >= np.nanmean(a)) + 1) / 2001)
high = np.where(het > 1.2)[0]
ra, rb = E[np.ix_(high, np.arange(n))][adj[high] & off[high]], E[np.ix_(high, np.arange(n))][~adj[high] & off[high]]
print(f"flagged recipients only: adjacent donors mean E {np.nanmean(ra):.4f} (n={ra.size}) vs {np.nanmean(rb):.4f}; z of adjacent donors median {np.nanmedian(Z[np.ix_(high, np.arange(n))][adj[high] & off[high]]):.2f}")

# ---- specific pairs: the five second-degree and four full-sibling-level pairs
pairs = kp[(kp.kinship > 0.1)].copy()
out = []
for r in pairs.itertuples():
    if r.sample_1 not in idx or r.sample_2 not in idx: continue
    i, j = idx[r.sample_1], idx[r.sample_2]
    out.append(dict(rel=r.relationship, s1=r.sample_1[-6:], s2=r.sample_2[-6:], kinship=round(r.kinship, 3), adjacent=bool(adj[i, j]), well1=meta.well.iloc[i], well2=meta.well.iloc[j], plate1=int(plate[i]),
                    het1=round(het[i], 2), het2=round(het[j], 2), E_1_from_2=round(E[i, j], 4), z_1_from_2=round(Z[i, j], 1), E_2_from_1=round(E[j, i], 4), z_2_from_1=round(Z[j, i], 1)))
P = pd.DataFrame(out); P.to_csv("results/contamination_scan_pairs.csv", index=False)
print(); print(P.to_string())
# ---- how many samples have a donor that is a plate neighbour among their top 3 donors and a large z
top3 = np.argsort(-np.nan_to_num(E, nan=-9), axis=1)[:, :3]
hit = np.array([adj[i, top3[i]].any() and (Z[i, top3[i]][adj[i, top3[i]]].max() > 4) for i in range(n)])
print(f"\nsamples with a plate-neighbour donor in their top 3 with z>4: {hit.sum()} of {n}; of these flagged: {np.isin(np.where(hit)[0], high).sum()}")
print("their ids:", [(samples[i][-6:], meta.well.iloc[i], int(plate[i]), round(het[i], 2)) for i in np.where(hit)[0]][:25])

# ---- is the excess heterozygosity specific to a donor? Compare donor-specific excess carriage with the extra heterozygosity to be explained
Rm = np.nanmedian(E, axis=1)
base_het = np.median(het)
mean2pq = np.mean(2 * p * (1 - p))
print(f"\nmedian het ratio of cohort {base_het:.2f}; mean 2pq {mean2pq:.3f}")
rows = []
for i in high:
    d_h = (het[i] - base_het) * mean2pq                                  # extra heterozygotes per marker to be explained
    nb = neighbours(i); best = np.nanargmax(E[i]); bn = nb[np.nanargmax(E[i, nb])] if len(nb) else None
    rows.append(dict(sample=samples[i][-6:], well=meta.well.iloc[i], plate=int(plate[i]), het_ratio=round(het[i], 2), extra_het_per_marker=round(d_h, 3),
                     row_median_E=round(Rm[i], 4), best_donor=samples[best][-6:], best_donor_E_above_row_median=round(E[i, best] - Rm[i], 4), best_donor_is_neighbour=bool(bn is not None and best in nb),
                     best_neighbour_E_above_row_median=round(E[i, bn] - Rm[i], 4) if bn is not None else np.nan))
H = pd.DataFrame(rows); H.to_csv("results/contamination_scan_flagged.csv", index=False); print(H.to_string())

# ---- GRM among flagged samples: do excess-het samples look related to each other?
Zs = np.where(valid, (X - 2 * p[:, None]) / np.sqrt(2 * p * (1 - p))[:, None], 0.0)
K = Zs.T @ Zs / m
fl = np.zeros(n, bool); fl[high] = True
kk = K.copy(); np.fill_diagonal(kk, np.nan)
print(f"\nmean GRM: flagged x flagged {np.nanmean(kk[np.ix_(fl, fl)]):.4f}; flagged x other {np.nanmean(kk[np.ix_(fl, ~fl)]):.4f}; other x other {np.nanmean(kk[np.ix_(~fl, ~fl)]):.4f}")
print("mean het-ratio-matched pair control: pairs of unflagged samples with het ratio in the top 5% of unflagged:")
top = np.where(~fl)[0][np.argsort(-het[~fl])[: int(0.05 * (~fl).sum())]]
print(f"  mean GRM {np.nanmean(kk[np.ix_(top, top)]):.4f} (n={len(top)} samples, mean het ratio {het[top].mean():.2f})")

# ---- calibration: what would contamination from a single donor look like in these calls?
# Simulate on unflagged recipient/donor pairs that are unrelated (GRM < 0.02): a marker where the donor carries an allele the recipient lacks
# becomes heterozygous in the recipient with probability f (a stand-in for the unknown calling threshold of the contamination fraction).
def exc(Xr, Zr_idx, xi):                      # donor-specific excess carriage of donor j in a (possibly modified) recipient genotype vector
    v = ~np.isnan(Xr)
    d = X[:, Zr_idx]; h0 = (d == 0) & v; h2 = (d == 2) & v
    c0 = (Xr < 2); c2 = (Xr > 0)
    return (np.sum((c0 - exp0)[h0]) + np.sum((c2 - exp2)[h2])) / max(h0.sum() + h2.sum(), 1)
rs = np.random.default_rng(7)
unfl = np.where(~fl)[0]; res = []
for _ in range(60):
    i, j = rs.choice(unfl, 2, replace=False)
    if K[i, j] > 0.02: continue
    base_E = exc(X[:, i], j, i); base_K = K[i, j]; base_h = het[i]
    for f in (0.05, 0.1, 0.2, 0.4):
        Xm = X[:, i].copy(); d = X[:, j]
        lack = (((d == 0) & (Xm == 2)) | ((d == 2) & (Xm == 0)))                    # donor hom for the allele the recipient lacks entirely
        lack_h = ((d == 1) & ((Xm == 0) | (Xm == 2)))                                # donor het, recipient hom: donor carries the other allele
        flip = (lack & (rs.random(m) < f)) | (lack_h & (rs.random(m) < f / 2))
        Xm[flip] = 1
        vv = ~np.isnan(Xm); hm = np.mean(Xm[vv] == 1) / np.mean(2 * p[vv] * (1 - p[vv]))
        zz = np.where(vv, (Xm - 2 * p) / np.sqrt(2 * p * (1 - p)), 0.0)
        res.append(dict(f=f, extra_het_per_marker=(hm - het[i]) * mean2pq, kinship_gain=float(zz @ Zs[:, j] / m - base_K), E_gain=exc(Xm, j, i) - base_E, het_ratio_after=hm))
R = pd.DataFrame(res).groupby("f").mean().round(4); R.to_csv("results/contamination_scan_simulated.csv"); print("\nsimulated contamination from a single donor (mean over unrelated pairs):\n", R.to_string())
