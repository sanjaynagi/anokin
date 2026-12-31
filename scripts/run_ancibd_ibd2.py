"""Run the 3-state unphased diploid GP HMM (helixx.ancibd_gp_ibd2, commit cb8d690)
across AnoKin (836 samples), ped-sim ground-truth pedigrees (Dbar = 0.09 dropout),
and Siaya Af1 Kenyan WGS (464 samples).

Run in an environment with helixx installed (https://github.com/sanjaynagi/helixx, commit cb8d690):
  python scripts/run_ancibd_ibd2.py

Outputs under results/:
  ibd2_anokin_segs.csv, ibd2_anokin_pairs.csv, ibd2_anokin_tracks.npz,
  ibd2_pedsim_pairs.csv, ibd2_siaya_pairs.csv
"""
import gzip
import time
from pathlib import Path

import helixx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
PED = RES / "pedsim"
DATA = ROOT / "data"

helixx.set_progress(mode="never")

INV = {
    "2Rt": ("2RL", 18120000, 29460000),
    "2Ra": ("2RL", 25458000, 29454000),
    "2Rh": ("2RL", 29517507, 39362207),
    "3Ra": ("3RL", 2219305, 12234590),
    "3Rb": ("3RL", 21361107, 34095918),
    "3La": ("3RL", 57224763, 76882000),
}


def mask_inv(chrom, pos):
    m = np.zeros(len(pos), dtype=bool)
    for c_, s_, e_ in INV.values():
        if chrom == c_:
            m |= (pos >= s_) & (pos <= e_)
    return m


def overlaps_inv(chrom, s, e):
    return any(chrom == c_ and e >= s_ and s <= e_ for c_, s_, e_ in INV.values())


def noninv_bp(chrom, s, e):
    ivs = sorted([(max(s, s_), min(e, e_)) for c_, s_, e_ in INV.values() if chrom == c_ and e_ >= s and s_ <= e])
    if not ivs:
        return e - s
    merged = [ivs[0]]
    for a, b in ivs[1:]:
        if a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return max(0, (e - s) - sum(b - a for a, b in merged))


def compute_af(G):
    valid = (G >= 0).sum(1)
    p = np.where(valid > 0, np.where(G >= 0, G, 0).sum(1) / np.maximum(2 * valid, 1), 0.5)
    return np.ascontiguousarray(np.clip(p, 1e-3, 1 - 1e-3), dtype=np.float64)


def make_gp_hard(G):
    M, N = G.shape
    gp = np.full((M, N, 3), np.nan, dtype=np.float64)
    gp[G == 0] = [1.0, 0.0, 0.0]
    gp[G == 1] = [0.0, 1.0, 0.0]
    gp[G == 2] = [0.0, 0.0, 1.0]
    return np.ascontiguousarray(gp)


def make_gp_dropout(G, p, d_s):
    M, N = G.shape
    gp = np.full((M, N, 3), np.nan, dtype=np.float64)
    p0 = ((1.0 - p) ** 2)[:, None]
    p1 = (2.0 * p * (1.0 - p))[:, None]
    p2 = (p ** 2)[:, None]
    dh = (0.5 * d_s)[None, :]
    d0 = p0 + p1 * dh
    d2 = p2 + p1 * dh
    m0, m1, m2 = G == 0, G == 1, G == 2
    gp[..., 0] = np.where(m0, p0 / d0, np.where(m1, 0.0, np.where(m2, 0.0, np.nan)))
    gp[..., 1] = np.where(m0, (p1 * dh) / d0, np.where(m1, 1.0, np.where(m2, (p1 * dh) / d2, np.nan)))
    gp[..., 2] = np.where(m0, 0.0, np.where(m1, 0.0, np.where(m2, p2 / d2, np.nan)))
    return np.ascontiguousarray(gp)


def read_vcf(path):
    names, lines = None, []
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                names = line.rstrip("\n").split("\t")[9:]
                continue
            lines.append(np.char.count(np.array(line.rstrip("\n").split("\t")[9:], dtype="U3"), "1").astype(np.int8))
    return names, np.array(lines)


def main():
    mk = pd.read_csv(PED / "markers.csv")
    sm = pd.read_csv(PED / "funestus.simmap", sep="\t").rename(columns={"#chr": "chrom"})
    mk = mk.merge(sm, on=["chrom", "pos"], how="left")
    map_by_c = {c: (g.pos.values.astype(np.float64), g.cM.values.astype(np.float64)) for c, g in sm.groupby("chrom")}

    def interp_cm(chrom, pos):
        xp, fp = map_by_c[chrom]
        return np.ascontiguousarray(np.interp(pos.astype(np.float64), xp, fp), dtype=np.float64)

    # 1. AnoKin (836 samples, 349,030 pairs)
    geno_df = pd.read_csv(DATA / "geno_dropout_filtered.csv", index_col=0)
    samples_a = geno_df.columns.astype(str).tolist()
    Ga = np.nan_to_num(geno_df.reindex(mk.AlleleID).values, nan=-1).astype(np.int8)
    het_a = (Ga == 1).sum(0) / np.maximum((Ga >= 0).sum(0), 1)
    miss_a = (Ga < 0).mean()
    d_anokin = np.clip(1.0 - (1.0 - 0.09) * het_a / het_a.mean(), 0.0, 0.95)
    sid_a = {s: i for i, s in enumerate(samples_a)}
    kp = pd.read_csv(DATA / "kin_pairs.csv")
    kp_map = {
        tuple(sorted((str(r.sample_1), str(r.sample_2)))): (
            r.relationship, float(r.kinship), bool(r.adjacent_wells), bool(r.excess_het), bool(r.artefact_suspect)
        )
        for r in kp.itertuples()
    }

    t0 = time.perf_counter()
    anokin_segs, gp_by_c = [], {}
    for c in ["2RL", "3RL"]:
        ix = np.where(mk.chrom.values == c)[0]
        pos = np.ascontiguousarray(mk.pos.values[ix].astype(np.uint64))
        cm = np.ascontiguousarray(mk.cM.values[ix].astype(np.float64))
        p = np.ascontiguousarray(mk.p.values[ix].astype(np.float64))
        gp = make_gp_dropout(Ga[ix], p, d_anokin)
        gp_by_c[c] = (gp, pos, cm, p)
        for s in helixx.ancibd_gp_ibd2(gp, pos, cm, af=p, error_rate=0.002, min_cm=8.0, min_snps=220):
            sa, sb = samples_a[s["sample_a"]], samples_a[s["sample_b"]]
            key = (sa, sb) if sa < sb else (sb, sa)
            info = kp_map.get(key, ("UNR", np.nan, False, False, False))
            anokin_segs.append(dict(
                chrom=c, kind=s["kind"], sa=key[0], sb=key[1],
                rel=info[0], grm=info[1], adj=info[2], xhet=info[3], suspect=info[4],
                start_pos=s["start_pos"], end_pos=s["end_pos"],
                start_cm=s["start_cm"], end_cm=s["end_cm"],
                len_cm=s["length_cm"], n_snps=s["n_snps"],
                max_post=s["max_post"], mean_post=s["mean_post"],
                ov_inv=overlaps_inv(c, s["start_pos"], s["end_pos"]),
                noninv_mb=noninv_bp(c, s["start_pos"], s["end_pos"]) / 1e6,
            ))
    print(f"AnoKin complete in {time.perf_counter()-t0:.2f}s ({len(anokin_segs)} segments)")
    df_a = pd.DataFrame(anokin_segs)
    df_a.to_csv(RES / "ibd2_anokin_segs.csv", index=False)

    p1 = df_a[df_a.kind == "IBD1"].groupby(["sa", "sb"]).len_cm.sum()
    p2 = df_a[df_a.kind == "IBD2"].groupby(["sa", "sb"]).len_cm.sum()
    p1_n = df_a[df_a.kind == "IBD1"].groupby(["sa", "sb"]).size()
    p2_n = df_a[df_a.kind == "IBD2"].groupby(["sa", "sb"]).size()
    ak_rows = []
    for k in sorted(set(kp_map.keys()) | set(p1.index) | set(p2.index)):
        info = kp_map.get(k, ("UNR", np.nan, False, False, False))
        ak_rows.append(dict(
            sa=k[0], sb=k[1], rel=info[0], grm=info[1], adj=info[2], xhet=info[3], suspect=info[4],
            ibd1_cm=p1.get(k, 0.0), ibd2_cm=p2.get(k, 0.0),
            n_ibd1=int(p1_n.get(k, 0)), n_ibd2=int(p2_n.get(k, 0)),
        ))
    pd.DataFrame(ak_rows).to_csv(RES / "ibd2_anokin_pairs.csv", index=False)

    track_pairs = [
        ("FS_clean_1", "ep0000915423", "ep0000916899"),
        ("FS_clean_2", "ep0000846123", "ep0000915455"),
        ("FS_adj",     "ep0000914830", "ep0000915332"),
        ("FS_xhet",    "ep0000915794", "ep0000917698"),
        ("2nd_flag",   "ep0000915627", "ep0000919824"),
        ("3rd_top",    "ep0000843559", "ep0000844550"),
    ]
    tracks = {}
    for label, sa, sb in track_pairs:
        i, j = sid_a[sa], sid_a[sb]
        for c in ["2RL", "3RL"]:
            gp, pos, cm, p = gp_by_c[c]
            tracks[f"{label}_{c}_post"] = helixx.ancibd_gp_posteriors(gp, pos, cm, i, j, af=p, error_rate=0.002).astype(np.float32)
            if label == "FS_clean_1":
                tracks[f"pos_{c}"] = pos
                tracks[f"cm_{c}"] = cm
    np.savez_compressed(RES / "ibd2_anokin_tracks.npz", **tracks)

    # 2. ped-sim ground truth (Dbar = 0.09 dropout, Bayes GP)
    def simulate_dropout(G, rng, Dbar=0.09):
        h = rng.choice(het_a, size=G.shape[1], replace=True)
        d = np.clip(1 - (1 - Dbar) * h / het_a.mean(), 0, 0.95)
        drop = (G == 1) & (rng.random(G.shape) < d[None, :])
        out = G.copy()
        out[drop] = np.where(rng.random(drop.sum()) < 0.5, 2, 0)
        out[rng.random(G.shape) < miss_a] = -1
        return out, d

    def true_cm_maps(seg_path):
        s = pd.read_csv(seg_path, sep="\t", header=None, names=["s1", "s2", "chrom", "start", "end", "type", "gs", "ge", "gl"])
        s["key"] = [tuple(sorted((a, b))) for a, b in zip(s.s1, s.s2)]
        return s.groupby("key").gl.sum().to_dict(), s[s.type == "IBD2"].groupby("key").gl.sum().to_dict()

    def pairs_for(rel, n=150):
        L = []
        for c in range(1, n + 1):
            if rel == "po": L.append((f"po{c}_g1-b1-i1", f"po{c}_g2-b1-i1"))
            elif rel == "fs": L.append((f"fs{c}_g2-b1-i1", f"fs{c}_g2-b1-i2"))
            elif rel == "hs": L.append((f"hs{c}_g2-b1-i1", f"hs{c}_g2-b2-i1"))
            elif rel == "grandparent": L.append((f"gp{c}_g1-b1-i1", f"gp{c}_g3-b1-i1"))
            elif rel == "avuncular": L.append((f"av{c}_g2-b2-i1", f"av{c}_g3-b1-i1"))
            elif rel == "cousin1": L.append((f"c1{c}_g3-b1-i1", f"c1{c}_g3-b2-i1"))
        return [tuple(sorted(x)) for x in L]

    rng = np.random.default_rng(42)
    ped_rows = []
    for rel in ["po", "fs", "hs", "grandparent", "avuncular", "cousin1"]:
        names, G0 = read_vcf(PED / "geno" / f"funestus_pois_{rel}.vcf.gz")
        Gd, d_s = simulate_dropout(G0, rng)
        all_cm, ibd2_cm = true_cm_maps(PED / "geno" / f"funestus_pois_{rel}.seg")
        c1, c2 = {}, {}
        for c in ["2RL", "3RL"]:
            ix = np.where(mk.chrom.values == c)[0]
            pos = np.ascontiguousarray(mk.pos.values[ix].astype(np.uint64))
            cm = np.ascontiguousarray(mk.cM.values[ix].astype(np.float64))
            p = np.ascontiguousarray(mk.p.values[ix].astype(np.float64))
            gp = make_gp_dropout(Gd[ix], p, d_s)
            for s in helixx.ancibd_gp_ibd2(gp, pos, cm, af=p, error_rate=0.002, min_cm=8.0, min_snps=220):
                key = tuple(sorted((names[s["sample_a"]], names[s["sample_b"]])))
                (c1 if s["kind"] == "IBD1" else c2)[key] = (c1 if s["kind"] == "IBD1" else c2).get(key, 0.0) + s["length_cm"]
        for k in pairs_for(rel, 150):
            ped_rows.append(dict(rel=rel, sa=k[0], sb=k[1], true_ibd1=all_cm.get(k, 0.0), true_ibd2=ibd2_cm.get(k, 0.0), call_ibd1=c1.get(k, 0.0), call_ibd2=c2.get(k, 0.0)))
    pd.DataFrame(ped_rows).to_csv(RES / "ibd2_pedsim_pairs.csv", index=False)
    print("ped-sim complete")

    # 3. Siaya Kenyan WGS (464 samples, 107,416 pairs)
    smp = pd.read_csv(RES / "af1_siaya_samples.csv").set_index("sample_id")
    ixs = pd.read_csv(RES / "af1_site_intersection.csv").set_index("AlleleID")
    wgs, dart = {}, {}
    for c in ["2RL", "3RL"]:
        wz = np.load(RES / f"af1_siaya_wgs_{c}.npz", allow_pickle=True)
        dz = np.load(RES / f"af1_siaya_dart_{c}.npz", allow_pickle=True)
        if c == "2RL":
            ids = wz["samples"].astype(str)
            sm_ = smp.loc[ids]
            kp_ = ((sm_.mean_cov >= 10) & (sm_.contam_pct <= 3)).values
            ids = ids[kp_].tolist()
        wgs[c] = (wz["geno"][:, kp_], wz["pos"].astype(np.uint64))
        aid = dz["alleleid"].astype(str)
        sel = ixs.loc[aid, "dropout_filtered"].values.astype(bool)
        aid = aid[sel]
        Gd = dz["geno"][sel][:, kp_]
        pd_ = ixs.loc[aid, "pos"].values.astype(np.uint64)
        o = np.argsort(pd_)
        dart[c] = (Gd[o], pd_[o])

    N = len(ids)
    hh, ibs0, nh = np.zeros((N, N)), np.zeros((N, N)), np.zeros(N)
    for c in ["2RL", "3RL"]:
        Gw, pos_w = wgs[c]
        Gsub = Gw[~mask_inv(c, pos_w)]
        for a in range(0, Gsub.shape[0], 150_000):
            g = Gsub[a:a + 150_000].T
            h, h0, h2 = (g == 1).astype(np.float32), (g == 0).astype(np.float32), (g == 2).astype(np.float32)
            hh += h @ h.T
            x = h0 @ h2.T
            ibs0 += x + x.T
            nh += h.sum(1)
    Kw = (hh - 2 * ibs0) / (nh[:, None] + nh[None, :])
    np.fill_diagonal(Kw, 0.5)
    iu = np.triu_indices(N, 1)
    kv = Kw[iu]
    s_map = {
        tuple(sorted((ids[i], ids[j]))): ("1st" if k >= 0.177 else ("2nd" if k >= 0.0884 else "3rd"), float(k))
        for i, j, k in zip(iu[0], iu[1], kv) if k >= 0.0442
    }
    close_idx = np.where(kv >= 0.0442)[0]
    Is_c, Js_c = iu[0][close_idx], iu[1][close_idx]
    wk2_l, wk0_l = [], []
    for c in ["2RL", "3RL"]:
        Gw, pos_w = wgs[c]
        _, pos_d = dart[c]
        nw = max(1, int(round(len(pos_d) / ((len(dart["2RL"][1]) + len(dart["3RL"][1])) / 92))))
        b_ = np.linspace(0, len(pos_d), nw + 1).astype(int)
        wg_start = np.searchsorted(pos_w, pos_d[b_[:-1]])
        i0, i2 = [], []
        for a in range(0, len(Is_c), 200):
            gi, gj = Gw[:, Is_c[a:a + 200]], Gw[:, Js_c[a:a + 200]]
            both = (gi >= 0) & (gj >= 0)
            opp = both & (((gi == 0) & (gj == 2)) | ((gi == 2) & (gj == 0)))
            same = both & (gi == gj)
            wo = np.add.reduceat(opp.astype(np.int32), wg_start, axis=0)
            ws = np.add.reduceat(same.astype(np.int32), wg_start, axis=0)
            wb = np.add.reduceat(both.astype(np.int32), wg_start, axis=0)
            i0.append(wo / np.maximum(wb, 1))
            i2.append(ws / np.maximum(wb, 1))
        i0, i2 = np.concatenate(i0, 1), np.concatenate(i2, 1)
        wk2_l.append((i2 >= 0.97) & (i0 < 0.002))
        wk0_l.append(i0 >= 0.01)
    wk2 = np.concatenate(wk2_l, 0).mean(0)
    wk1 = 1.0 - np.concatenate(wk0_l, 0).mean(0)
    close_keys = [tuple(sorted((ids[i], ids[j]))) for i, j in zip(Is_c, Js_c)]

    Gd_all = np.concatenate([dart["2RL"][0], dart["3RL"][0]], 0)
    Gd_drop, d_sim = simulate_dropout(Gd_all, np.random.default_rng(123), Dbar=0.09)
    n2 = dart["2RL"][0].shape[0]
    dart_drop = {"2RL": (Gd_drop[:n2], dart["2RL"][1]), "3RL": (Gd_drop[n2:], dart["3RL"][1])}

    def run_siaya(dsrc, mode="hard", thin=1, drop_d=None, err=0.002):
        c1, c2 = {}, {}
        for c in ["2RL", "3RL"]:
            G, pos = dsrc[c]
            if thin > 1:
                G, pos = G[::thin], pos[::thin]
            pos_c = np.ascontiguousarray(pos, dtype=np.uint64)
            cm_c = interp_cm(c, pos_c)
            af_c = compute_af(G)
            gp = make_gp_hard(G) if mode == "hard" else make_gp_dropout(G, af_c, drop_d)
            for s in helixx.ancibd_gp_ibd2(gp, pos_c, cm_c, af=af_c, error_rate=err, min_cm=8.0, min_snps=220):
                key = tuple(sorted((ids[s["sample_a"]], ids[s["sample_b"]])))
                store = c1 if s["kind"] == "IBD1" else c2
                store[key] = store.get(key, 0.0) + s["length_cm"]
        return c1, c2

    sw1, sw2 = run_siaya(wgs, mode="hard", thin=20, err=0.005)
    sd1, sd2 = run_siaya(dart, mode="hard", err=0.001)
    sb1, sb2 = run_siaya(dart_drop, mode="drop", drop_d=d_sim, err=0.002)

    wk1_map, wk2_map = dict(zip(close_keys, wk1)), dict(zip(close_keys, wk2))
    s_rows = []
    for k in sorted(set(close_keys) | set(sw2.keys()) | set(sb2.keys())):
        cl, kg = s_map.get(k, ("UNR", np.nan))
        s_rows.append(dict(
            sa=k[0], sb=k[1], cls=cl, wgs_king=kg,
            wgs_win_ibd1=wk1_map.get(k, np.nan), wgs_win_ibd2=wk2_map.get(k, np.nan),
            wgs_ibd1=sw1.get(k, 0.0), wgs_ibd2=sw2.get(k, 0.0),
            dart_clean_ibd1=sd1.get(k, 0.0), dart_clean_ibd2=sd2.get(k, 0.0),
            dart_drop_ibd1=sb1.get(k, 0.0), dart_drop_ibd2=sb2.get(k, 0.0),
        ))
    df_s = pd.DataFrame(s_rows)
    df_s.to_csv(RES / "ibd2_siaya_pairs.csv", index=False)
    sc = df_s[df_s.cls != "UNR"]
    print(f"Siaya complete: rho(IBD2, WGS win)={spearmanr(sc.dart_drop_ibd2, sc.wgs_win_ibd2)[0]:.3f}")


if __name__ == "__main__":
    main()
