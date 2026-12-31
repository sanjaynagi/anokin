"""Run ped-sim for notebook 11. Run from the project root.

1. IBD-segment-only runs (no input VCF, so no large genotype files) for every genome model x relationship (400 replicates each):
     results/pedsim/<model>_<rel>.seg
   Models: funestus_pois (published map, Poisson crossovers), funestus_x0.5 / funestus_x2 (map length scaled, Poisson),
           funestus_intf (published map with the human sex-averaged interference parameters as a stand-in), human_intf (stylised human genome, interference).
2. Genotype runs for the primary model only (funestus_pois, 150 replicates, gzipped output):
     results/pedsim/geno/funestus_pois_<rel>.vcf.gz and .seg
Genotyping error and missingness are switched off (--err_rate 0 --miss_rate 0): the truth is clean and noise comes from the dropout model in the notebook.
"""
import subprocess, sys
from pathlib import Path

PS = "tools/ped-sim/ped-sim"; D = Path("results/pedsim")
INTF = "tools/ped-sim/interfere/sex_av_nu_p_campbell.tsv"
RELS = ["po", "fs", "hs", "grandparent", "avuncular", "cousin1", "halfcousin1", "cousin2"]
MODELS = {  # name: (map, crossover option)
    "funestus_pois": ("funestus.simmap", ["--pois"]),
    "funestus_x0.5": ("funestus_x0.5.simmap", ["--pois"]),
    "funestus_x2": ("funestus_x2.simmap", ["--pois"]),
    "funestus_intf": ("funestus_sex.simmap", ["--intf", str(D / "intf_funestus.tsv")]),
    "human_intf": ("human_sex.simmap", ["--intf", INTF]),
}

def run(cmd, label):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("FAILED", label, r.returncode, r.stderr[-300:]); sys.exit(1)
    print(label, "ok", flush=True)

for m, (mp, cx) in MODELS.items():
    for i, rel in enumerate(RELS):
        run([PS, "-d", str(D / f"{rel}.def"), "-m", str(D / mp), "-o", str(D / f"{m}_{rel}"), "--seed", str(1000 + i), *cx], f"segments {m} {rel}")

(D / "geno").mkdir(exist_ok=True)
mp, cx = MODELS["funestus_pois"]
for i, rel in enumerate(RELS):
    run([PS, "-d", str(D / "geno" / f"{rel}.def"), "-m", str(D / mp), "-i", str(D / "founders_funestus.vcf.gz"), "-o", str(D / "geno" / f"funestus_pois_{rel}"),
         "--seed", str(2000 + i), "--err_rate", "0", "--miss_rate", "0", *cx], f"genotypes funestus_pois {rel}")
