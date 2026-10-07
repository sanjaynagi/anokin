"""Build ped-sim inputs for the AnoKin pedigree simulations (notebook 11).

Creates, under results/pedsim/:
  markers.csv                      autosomal AnoKin markers (chrom, pos, alt allele frequency)
  founders_<genome>.vcf            phased synthetic founders (independent haplotypes drawn from the allele frequencies, no LD)
  <genome>.simmap                  sex-averaged genetic map (chr, pos, cM)
  <rel>.def                        pedigree definitions (PO, FS, HS, grandparent, avuncular, cousins, ...); unrelated pairs are drawn from different replicates' founders (ped-sim crashes on founder-only definitions)

Genomes
  funestus : An. funestus autosomes 2RL and 3RL, map lengths from the published linkage map
             (Wondji et al. 2005, Genetics 171:1779: chromosome 2 = 158 cM, 3R 90.9 + 3L 89.1 = 180 cM), uniform rate over the euchromatin;
             pericentric and intercalary heterochromatin (Science adu3596 Table S2) get no recombination. Real AnoKin marker positions.
  human    : stylised 22-chromosome autosomal genome (approximate GRCh38 chromosome sizes, uniform 1.2 cM/Mb, about 35 Morgans in total);
             the same number of markers placed uniformly, with allele frequencies resampled from the AnoKin spectrum. A comparator, not a real map.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

OUT = Path("results/pedsim"); OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2026)
N_FOUNDERS = int(sys.argv[1]) if len(sys.argv) > 1 else 1300

# ---- AnoKin autosomal markers and allele frequencies ----
ix = pd.read_csv("results/af1_site_intersection.csv")
ix = ix[ix.chrom.isin(["2RL", "3RL"]) & ix.dropout_filtered].drop_duplicates(["chrom", "pos"])
geno = pd.read_csv("data/geno_dropout_filtered.csv", index_col=0)
p = (geno.mean(axis=1, skipna=True) / 2).reindex(ix.AlleleID).values
ix = ix.assign(p=p).dropna(subset=["p"])
ix = ix[(ix.p > 0.0) & (ix.p < 1.0)].sort_values(["chrom", "pos"]).reset_index(drop=True)
ix[["AlleleID", "chrom", "pos", "p"]].to_csv(OUT / "markers.csv", index=False)
print(f"{len(ix)} autosomal markers (2RL {int((ix.chrom == '2RL').sum())}, 3RL {int((ix.chrom == '3RL').sum())}); mean 2p(1-p) = {np.mean(2 * ix.p * (1 - ix.p)):.4f}")

# ---- genomes ----
CHROM_LEN = {"2RL": 102_882_611, "3RL": 84_634_641}
MAP_CM = {"2RL": 158.0, "3RL": 90.9 + 89.1}
NORECOMB = {"2RL": [(56_780_000, 58_190_000)],                                        # pericentric
            "3RL": [(44_390_000, 45_395_000), (46_730_000, 47_550_000), (48_920_000, 50_790_000), (51_904_000, 52_750_000)]}

def euchromatic_cm(pos, length, cm_total, holes):
    """Genetic position (cM) of physical positions: uniform over the sequence outside the no-recombination intervals."""
    holes = sorted(holes)
    eu_len = length - sum(e - s for s, e in holes)
    rate = cm_total / eu_len                                                         # cM per bp
    removed = np.zeros_like(pos, dtype=float)
    for s, e in holes:
        removed += np.clip(pos, s, e) - s
    return rate * (pos - removed)

def write_map(path, chroms, positions, cms):
    with open(path, "w") as f:
        f.write("#chr\tpos\tcM\n")
        for c, ps, cm in zip(chroms, positions, cms):
            for a, b in zip(ps, cm): f.write(f"{c}\t{int(a)}\t{b:.6f}\n")

# funestus
fun_pos = {c: ix[ix.chrom == c].pos.values.astype(np.int64) for c in ["2RL", "3RL"]}
fun_p = {c: ix[ix.chrom == c].p.values for c in ["2RL", "3RL"]}
chroms = ["2RL", "3RL"]
pos_with_ends = {c: np.concatenate([[1], fun_pos[c], [CHROM_LEN[c]]]) for c in chroms}
write_map(OUT / "funestus.simmap", chroms, [pos_with_ends[c] for c in chroms],
          [euchromatic_cm(pos_with_ends[c].astype(float), CHROM_LEN[c], MAP_CM[c], NORECOMB[c]) for c in chroms])

# map-length sensitivity: the published map rests on 42 markers, so scale it by 0.5 and 2
for tag, f in [("x0.5", 0.5), ("x2", 2.0)]:
    write_map(OUT / f"funestus_{tag}.simmap", chroms, [pos_with_ends[c] for c in chroms],
              [f * euchromatic_cm(pos_with_ends[c].astype(float), CHROM_LEN[c], MAP_CM[c], NORECOMB[c]) for c in chroms])
pd.DataFrame({"chrom": np.concatenate([[c] * len(fun_pos[c]) for c in chroms]), "pos": np.concatenate([fun_pos[c] for c in chroms])}).to_csv(OUT / "markers_funestus.csv", index=False)

# stylised human genome (approximate GRCh38 sizes in Mb)
H_MB = [248.96, 242.19, 198.30, 190.21, 181.54, 170.81, 159.35, 145.14, 138.39, 133.80, 135.09, 133.28, 114.36, 107.04,
        101.99, 90.34, 83.26, 80.37, 58.62, 64.44, 46.71, 50.82]
M_total = len(ix)
h_len = {str(i + 1): int(mb * 1e6) for i, mb in enumerate(H_MB)}
alloc = np.round(np.array(H_MB) / sum(H_MB) * M_total).astype(int)
h_pos, h_p = {}, {}
p_pool = ix.p.values
for (c, L), n in zip(h_len.items(), alloc):
    h_pos[c] = np.sort(rng.choice(np.arange(1_000, L - 1_000), size=n, replace=False)).astype(np.int64)
    h_p[c] = rng.choice(p_pool, size=n, replace=True)
h_chroms = list(h_len)
pd.DataFrame({"chrom": np.concatenate([[c] * len(h_pos[c]) for c in h_len]), "pos": np.concatenate([h_pos[c] for c in h_len])}).to_csv(OUT / "markers_human.csv", index=False)
h_with = {c: np.concatenate([[1], h_pos[c], [h_len[c]]]) for c in h_chroms}
write_map(OUT / "human.simmap", h_chroms, [h_with[c] for c in h_chroms], [1.2 * h_with[c] / 1e6 for c in h_chroms])
print(f"human genome: {sum(h_len.values())/1e6:.0f} Mb, {1.2 * sum(h_len.values()) / 1e6:.0f} cM, {sum(len(v) for v in h_pos.values())} markers")

# sex-specific (male = female = sex-averaged) maps and interference parameters, needed to simulate with crossover interference
for g in ["funestus", "human"]:
    lines = (OUT / f"{g}.simmap").read_text().splitlines()
    with open(OUT / f"{g}_sex.simmap", "w") as f:
        f.write("#chr\tpos\tmale_cM\tfemale_cM\n")
        for l in lines[1:]:
            c, a, b = l.split("\t"); f.write(f"{c}\t{a}\t{b}\t{b}\n")
# funestus interference is not characterised: use representative human sex-averaged Housworth-Stahl parameters (nu ~ 7.5, p ~ 0.06) as a stand-in
with open(OUT / "intf_funestus.tsv", "w") as f:
    f.write("#chr\tmale_nu\tmale_p\tfemale_nu\tfemale_p\n")
    for c in chroms: f.write(f"{c}\t7.5\t0.06\t7.5\t0.06\n")

# ---- phased synthetic founders ----
def write_vcf(path, chroms, positions, freqs, n_samples):
    import gzip
    ids = [f"f{i}" for i in range(n_samples)]
    with gzip.open(path, "wt") as f:
        f.write("##fileformat=VCFv4.2\n")
        for c in chroms: f.write(f"##contig=<ID={c}>\n")
        f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(ids) + "\n")
        for c in chroms:
            for pos, pf in zip(positions[c], freqs[c]):
                h = rng.random((n_samples, 2)) < pf
                gt = np.where(h[:, 0], "1", "0").astype(object) + "|" + np.where(h[:, 1], "1", "0").astype(object)
                f.write(f"{c}\t{pos}\t.\tA\tG\t.\t.\t.\tGT\t" + "\t".join(gt) + "\n")

write_vcf(OUT / "founders_funestus.vcf.gz", chroms, fun_pos, fun_p, N_FOUNDERS)
print(f"wrote founder VCF ({N_FOUNDERS} diploid founders, gzipped; the human comparator needs IBD segments only)")

# ---- pedigree definitions (printed samples are the pair to compare) ----
NCOPY = int(sys.argv[2]) if len(sys.argv) > 2 else 400            # replicates for the IBD-segment-only runs
NCOPY_GENO = int(sys.argv[3]) if len(sys.argv) > 3 else 150       # replicates for the genotype runs (needs ~8 founders each)
defs = {
    "po": f"def po {NCOPY} 2\n1 1\n2 1\n",
    "fs": f"def fs {NCOPY} 2\n2 2\n",
    "hs": f"def hs {NCOPY} 2\n2 1 2 1:1 2:1\n",
    "grandparent": f"def gp {NCOPY} 3\n1 1\n2 0 1\n3 1\n",
    "avuncular": f"def av {NCOPY} 3\n2 1 2  1n\n3 1 1\n",
    "cousin1": f"def c1 {NCOPY} 3\n2 0 2\n3 1 2\n",
    "halfcousin1": f"def hc1 {NCOPY} 3\n2 0 2 1:1 2:1\n3 1 2\n",
    "cousin2": f"def c2 {NCOPY} 4\n3 0 4\n4 1 4\n",
}
(OUT / "geno").mkdir(exist_ok=True)
for name, txt in defs.items():
    (OUT / f"{name}.def").write_text(txt)
    (OUT / "geno" / f"{name}.def").write_text(txt.replace(f" {NCOPY} ", f" {NCOPY_GENO} ", 1))
print("wrote", ", ".join(defs), f"(segment runs: {NCOPY} copies; genotype runs: {NCOPY_GENO} copies)")
