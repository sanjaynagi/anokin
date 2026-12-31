"""Sensitivity of realised-kinship variance to the funestus map length: published map used in the paper (Wondji et al. 2005; 338 cM autosomal)
versus the denser map of Wondji et al. 2007 (BMC Genomics 8:34; chromosome 2 = 64 cM, chromosome 3 = 55 cM, 119 cM autosomal), Poisson crossovers.
Segment-only ped-sim runs (400 replicates per type). Run from the project root after scripts/pedsim_inputs.py: pixi run python scripts/pedsim_map_sensitivity.py
Writes results/pedsim_map2007_variance.csv"""
import subprocess, numpy as np, pandas as pd
from pathlib import Path
D = Path("results/pedsim"); PS = "tools/ped-sim/ped-sim"
RELS = ["fs", "hs", "grandparent", "avuncular", "cousin1"]; PAIR = {"fs": lambda c: (f"fs{c}_g2-b1-i1", f"fs{c}_g2-b1-i2"), "hs": lambda c: (f"hs{c}_g2-b1-i1", f"hs{c}_g2-b2-i1"),
      "grandparent": lambda c: (f"gp{c}_g1-b1-i1", f"gp{c}_g3-b1-i1"), "avuncular": lambda c: (f"av{c}_g2-b2-i1", f"av{c}_g3-b1-i1"), "cousin1": lambda c: (f"c1{c}_g3-b1-i1", f"c1{c}_g3-b2-i1")}
EXP = {"fs": 0.25, "hs": 0.125, "grandparent": 0.125, "avuncular": 0.125, "cousin1": 0.0625}
mk = pd.read_csv(D / "markers_funestus.csv"); mk = {c: np.sort(g.pos.values) for c, g in mk.groupby("chrom", sort=False)}; M = sum(len(v) for v in mk.values())
base = pd.read_csv(D / "funestus.simmap", sep="\t")
tot = base.groupby("#chr").cM.max().sum(); print("published map autosomal cM:", round(tot, 1))
rows = []
for name, scale in [("published (Wondji 2005), 338 cM", 1.0), ("Wondji 2007, 119 cM", 119.0 / tot)]:
    mp = base.copy(); mp["cM"] = mp.cM * scale; fn = D / f"funestus_scale{scale:.3f}.simmap"; mp.to_csv(fn, sep="\t", index=False)
    for i, rel in enumerate(RELS):
        out = D / f"tmp_{rel}_{scale:.3f}"
        r = subprocess.run([PS, "-d", str(D / f"{rel}.def"), "-m", str(fn), "-o", str(out), "--seed", str(1000 + i), "--pois"], capture_output=True, text=True); assert r.returncode == 0, r.stderr[-200:]
        s = pd.read_csv(f"{out}.seg", sep="\t", header=None, names=["s1", "s2", "chrom", "start", "end", "type", "gs", "ge", "gl"]); nm = np.zeros(len(s))
        for c, pos in mk.items():
            m_ = (s.chrom == c).values; nm[m_] = np.searchsorted(pos, s.end[m_], side="right") - np.searchsorted(pos, s.start[m_], side="left")
        s["v"] = nm * np.where(s.type == "IBD2", 0.5, 0.25); s["key"] = [tuple(sorted(x)) for x in zip(s.s1, s.s2)]; tot_k = s.groupby("key").v.sum() / M
        v = np.array([tot_k.get(tuple(sorted(PAIR[rel](c))), 0.0) for c in range(1, 401)])
        row = dict(map=name, relationship=rel, expected=EXP[rel], mean=v.mean(), sd=v.std(), p2_5=np.percentile(v, 2.5), p97_5=np.percentile(v, 97.5))
        if rel == "fs": row.update(frac_above_0_177=(v > 0.177).mean(), frac_in_band_0_177_0_354=((v > 0.177) & (v <= 0.354)).mean(), misclassified=1 - ((v > 0.177) & (v <= 0.354)).mean())
        if rel == "hs": row.update(frac_above_0_177=(v > 0.177).mean(), frac_below_0_0442=(v < 0.0442).mean())
        rows.append(row)
        for ext in ("seg", "log", "def"):
            Path(f"{out}.{ext}").unlink(missing_ok=True)
df = pd.DataFrame(rows); df.round(4).to_csv("results/pedsim_map2007_variance.csv", index=False); pd.set_option("display.width", 220); print(df.round(3).to_string(index=False))
