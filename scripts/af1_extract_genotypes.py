"""Extract Af1 genotypes at DArTseq marker positions (run on hyperion).

Reads results/af1_site_intersection.csv (strand-corrected DArT alleles, Af1 filter
status) and writes, per contig, a (markers x samples) matrix of DArT-alt-allele
dosage (0/1/2, -1 = missing) for a set of Af1 samples.

Usage: af1_extract_genotypes.py c38|ref   (c38 = trial cluster 38 samples; ref = balanced
continental reference, <=25 per country/admin1 region). Outputs: af1_<mode>_*.
"""
import sys, time
import numpy as np, pandas as pd, dask
import malariagen_data as m

MODE = sys.argv[1]
assert MODE in ("c38", "ref")
N_PER_REGION, SEED, THREADS = 25, 42, 8
dask.config.set(scheduler="threads", num_workers=THREADS)

af1 = m.Af1()
meta = af1.sample_metadata()
meta = meta.copy()
meta["region"] = np.where(meta.taxon == "funestus", meta.country + "|" + meta.admin1_name.fillna("NA"), "other|" + meta.taxon)
if MODE == "c38":
    sel = meta[(meta.location == "C38") & (meta.taxon == "funestus")].drop_duplicates("sample_id")  # ATSB trial cluster 38
else:
    sel = pd.concat([d.sample(min(len(d), N_PER_REGION), random_state=SEED) for _, d in meta.groupby("region")])
print(f"selected {len(sel)} samples from {sel.region.nunique()} regions", flush=True)
sel.to_csv(f"results/af1_{MODE}_samples.csv", index=False)

# map selected sample_ids to positions in the (all-sample) zarr
all_ids = af1.sample_metadata()["sample_id"].tolist()
pos_of = {s: i for i, s in enumerate(all_ids)}
sidx = np.sort(np.array([pos_of[s] for s in sel.sample_id]))
ordered_ids = [all_ids[i] for i in sidx]

r = pd.read_csv("results/af1_site_intersection.csv")
r = r[r.af1_pass & ((r.ref_g == r.af1_ref) | (r.alt_g == r.af1_ref))]
print(f"{len(r)} usable markers", flush=True)

for c in ["X", "3RL", "2RL"]:
    t = time.time()
    sub = r[r.chrom == c].sort_values("af1_idx")
    ds = af1.snp_calls(region=c)
    # sanity: positions line up
    assert (ds["variant_position"].values[sub.af1_idx.values] == sub.pos.values).all()
    g = ds["call_genotype"].isel(variants=sub.af1_idx.values, samples=sidx).values  # (v, s, 2)
    alle = ds["variant_allele"].values[sub.af1_idx.values].astype(str)               # (v, 4)
    alt_i = np.array([list(a).index(x) for a, x in zip(alle, sub.alt_g)])
    dos = (g == alt_i[:, None, None]).sum(-1).astype(np.int8)
    dos[(g < 0).any(-1)] = -1
    np.savez_compressed(f"results/af1_{MODE}_geno_{c}.npz", geno=dos, alleleid=sub.AlleleID.values,
                        samples=np.array(ordered_ids))
    print(f"{c}: {dos.shape} done in {time.time()-t:.0f}s", flush=True)
