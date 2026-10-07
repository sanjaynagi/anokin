"""Stream Af1 genotypes for the Siaya (western Kenya) An. funestus samples (run on hyperion).

One pass over 2RL and 3RL in variant chunks. Per chunk keeps:
  (a) a thinned set of common, biallelic, filter-passing SNPs ("wgs": MAF>=0.05, call rate>=0.9, 1/THIN of qualifying sites; THIN=1 keeps all)
  (b) the usable DArTseq-equivalent sites from results/af1_site_intersection.csv ("dart"): DArT-alt-allele dosage
Genotypes are stored as alt-allele dosage 0/1/2, -1 = missing. Autosomes only (X is haploid in males).
Outputs: results/af1_siaya_samples.csv, results/af1_siaya_{wgs,dart}_{contig}.npz
"""
import os, sys, time
import numpy as np, pandas as pd, dask
import malariagen_data as m

THREADS, THIN, CHUNK, SEED = 16, 1, 300_000, 42
dask.config.set(scheduler="threads", num_workers=THREADS)

af1 = m.Af1()
meta = af1.sample_metadata()
sel = meta[(meta.admin1_name == "Siaya") & (meta.taxon == "funestus")].copy()
print(f"{len(sel)} Siaya funestus samples; sets: {sel.sample_set.value_counts().to_dict()}; "
      f"locations: {sel.location.value_counts().to_dict()}", flush=True)
sel.to_csv("results/af1_siaya_samples.csv", index=False)
pos_of = {s: i for i, s in enumerate(meta.sample_id)}
sidx = np.sort(np.array([pos_of[s] for s in sel.sample_id]))
ordered = np.array([meta.sample_id.iloc[i] for i in sidx])

ix = pd.read_csv("results/af1_site_intersection.csv")
ix = ix[ix.af1_pass & ((ix.ref_g == ix.af1_ref) | (ix.alt_g == ix.af1_ref))]

for c in ["3RL", "2RL"]:
    if os.path.exists(f"results/af1_siaya_wgs_{c}.npz"):
        print(c, "already done", flush=True); continue
    ds = af1.snp_calls(region=c)
    nv = ds.sizes["variants"]
    vpos = ds["variant_position"].values
    vpass = ds["variant_filter_pass_funestus"].values
    gt_all = ds["call_genotype"]
    valle = ds["variant_allele"]
    dd = ix[ix.chrom == c].sort_values("af1_idx")
    rng = np.random.default_rng(SEED)
    keep_pos, keep_geno, d_idx, d_geno = [], [], [], []
    t0 = time.time()
    for a in range(0, nv, CHUNK):
        b = min(a + CHUNK, nv)
        gt = gt_all.isel(variants=slice(a, b), samples=sidx).values            # (v, s, 2) int8
        called = (gt >= 0).all(-1)                                              # (v, s)
        dos = np.where(called, (gt == 1).sum(-1), -1).astype(np.int8)
        # (a) thinned common biallelic sites
        biall = gt.max(axis=(1, 2)) <= 1
        cr = called.mean(1)
        n_alleles = 2 * called.sum(1)
        p = np.where(n_alleles > 0, np.where(called, dos, 0).sum(1) / np.maximum(n_alleles, 1), np.nan)
        q = vpass[a:b] & biall & (cr >= 0.9) & (p >= 0.05) & (p <= 0.95)
        q &= rng.random(b - a) < 1.0 / THIN
        keep_pos.append(vpos[a:b][q]); keep_geno.append(dos[q])
        # (b) DArT-equivalent sites in this chunk
        sub = dd[(dd.af1_idx >= a) & (dd.af1_idx < b)]
        if len(sub):
            loc = sub.af1_idx.values - a
            alle = valle.isel(variants=slice(a, b)).values[loc].astype(str)
            alt_i = np.array([list(x).index(y) for x, y in zip(alle, sub.alt_g)])
            dg = np.where(called[loc], (gt[loc] == alt_i[:, None, None]).sum(-1), -1).astype(np.int8)
            d_idx.append(sub.AlleleID.values); d_geno.append(dg)
        print(f"{c} {b}/{nv} kept_wgs={sum(len(x) for x in keep_pos)} dart={sum(len(x) for x in d_idx)} t={time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(f"results/af1_siaya_dart_{c}.npz", geno=np.concatenate(d_geno), alleleid=np.concatenate(d_idx), samples=ordered)
    np.savez_compressed(f"results/af1_siaya_wgs_{c}.npz", geno=np.concatenate(keep_geno), pos=np.concatenate(keep_pos), samples=ordered)
    print(f"{c} done in {time.time()-t0:.0f}s", flush=True)
