"""Training pedigrees for the relationship classifier (notebook 13). Run from the project root after scripts/pedsim_inputs.py and scripts/pedsim_build.sh.

Generates 700 replicates of each pedigree type (genotypes at the AnoKin autosomal marker positions, funestus_pois genetic map) from a fresh pool of synthetic founders,
with different seeds from the held-out test runs in results/pedsim/geno (150 replicates). Outputs results/pedsim/train/funestus_pois_<rel>.{vcf.gz,seg}.
"""
import gzip, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

D = Path("results/pedsim"); OUT = D / "train"; OUT.mkdir(exist_ok=True)
NCOPY = int(sys.argv[1]) if len(sys.argv) > 1 else 700
N_FOUNDERS = int(NCOPY * 8 + 400)
RELS = ["po", "fs", "hs", "grandparent", "avuncular", "cousin1", "halfcousin1", "cousin2"]
NAME = {"po": "po", "fs": "fs", "hs": "hs", "grandparent": "gp", "avuncular": "av", "cousin1": "c1", "halfcousin1": "hc1", "cousin2": "c2"}
rng = np.random.default_rng(777)

mk = pd.read_csv(D / "markers.csv")                                    # AlleleID, chrom, pos, p (AnoKin autosomal markers, sorted)
vcf = OUT / "founders.vcf.gz"
with gzip.open(vcf, "wt") as f:
    f.write("##fileformat=VCFv4.2\n##contig=<ID=2RL>\n##contig=<ID=3RL>\n")
    f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(f"f{i}" for i in range(N_FOUNDERS)) + "\n")
    for c, pos, p in zip(mk.chrom, mk.pos, mk.p):
        h = rng.random((N_FOUNDERS, 2)) < p
        gt = np.where(h[:, 0], "1", "0").astype(object) + "|" + np.where(h[:, 1], "1", "0").astype(object)
        f.write(f"{c}\t{pos}\t.\tA\tG\t.\t.\t.\tGT\t" + "\t".join(gt) + "\n")
print(f"founders: {N_FOUNDERS}", flush=True)

TEMPLATE = {"po": "def po {n} 2\n1 1\n2 1\n", "fs": "def fs {n} 2\n2 2\n", "hs": "def hs {n} 2\n2 1 2 1:1 2:1\n",
            "grandparent": "def gp {n} 3\n1 1\n2 0 1\n3 1\n", "avuncular": "def av {n} 3\n2 1 2  1n\n3 1 1\n",
            "cousin1": "def c1 {n} 3\n2 0 2\n3 1 2\n", "halfcousin1": "def hc1 {n} 3\n2 0 2 1:1 2:1\n3 1 2\n", "cousin2": "def c2 {n} 4\n3 0 4\n4 1 4\n"}
for i, rel in enumerate(RELS):
    (OUT / f"{rel}.def").write_text(TEMPLATE[rel].format(n=NCOPY))
    cmd = ["tools/ped-sim/ped-sim", "-d", str(OUT / f"{rel}.def"), "-m", str(D / "funestus.simmap"), "-i", str(vcf), "-o", str(OUT / f"funestus_pois_{rel}"),
           "--seed", str(3000 + i), "--err_rate", "0", "--miss_rate", "0", "--pois"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0: print("FAILED", rel, r.stderr[-300:]); sys.exit(1)
    print(rel, "ok", flush=True)
vcf.unlink()                                                             # the founders are no longer needed
