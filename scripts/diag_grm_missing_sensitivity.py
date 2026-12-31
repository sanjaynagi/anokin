"""Sensitivity of AnoKin GRM kinship to the handling of missing genotypes (mean imputation, as used, vs pairwise-complete normalisation).
Run from the project root: pixi run python scripts/diag_grm_missing_sensitivity.py   (reads data/geno_dropout_filtered.csv, data/kin_pairs.csv)
"""
import numpy as np, pandas as pd
geno = pd.read_csv("data/geno_dropout_filtered.csv", index_col=0)
g = geno.values.astype(float); ids = np.array(geno.columns)
p = np.nanmean(g, axis=1)/2; ok = (p>0.01)&(p<0.99)
g = g[ok]; p = p[ok]
z = (g-2*p[:,None])/np.sqrt(2*p[:,None]*(1-p[:,None]))
M = (~np.isnan(z)).astype(float); Z = np.nan_to_num(z, nan=0.0)
K_mean = Z.T@Z/ok.sum()/2                       # as in the manuscript: missing -> 0, divide by all markers
shared = M.T@M
K_pw = (Z.T@Z)/shared/2                         # pairwise-complete normalisation
miss = 1-M.mean(0)
print(f"markers {ok.sum()}  samples {len(ids)}  missing overall {1-M.mean():.4f}")
print("per-sample missingness: median %.4f, mean %.4f, 95th %.4f, max %.4f" % (np.median(miss), miss.mean(), np.quantile(miss,.95), miss.max()))
iu = np.triu_indices(len(ids),1)
for name,K in [("mean-imputed (used)",K_mean),("pairwise-complete",K_pw)]:
    v=K[iu]; print(f"{name:22s} bg mean {v.mean():+.5f}  robustSD {1.4826*np.median(np.abs(v-np.median(v))):.5f}  >0.177: {(v>0.177).sum()}  >0.0884: {(v>0.0884).sum()}  >0.0442: {(v>0.0442).sum()}")
fs = K_mean[iu]>0.0884
kp = pd.read_csv("data/kin_pairs.csv"); idx={s:i for i,s in enumerate(ids)}
rows=[]
for _,r in kp.iterrows():
    if r.kinship>0.0884:
        i,j=idx[r.sample_1],idx[r.sample_2]
        rows.append((r.sample_1[-6:],r.sample_2[-6:],K_mean[i,j],K_pw[i,j],shared[i,j]/ok.sum(),miss[i],miss[j]))
print(pd.DataFrame(rows,columns=["s1","s2","K_mean","K_pairwise","shared_frac","miss1","miss2"]).round(4).to_string(index=False))
d=(K_pw-K_mean)[iu]; frac=(shared/ok.sum())[iu]
print("ratio K_pw/K_mean among pairs>0.0884 ≈ 1/shared_frac; shared frac overall: min %.3f median %.3f"%(frac.min(),np.median(frac)))
print("\n--- pairs whose class changes at 0.0884 / 0.0442 ---")
sh=(shared/ok.sum())
cross=np.where((K_pw[iu]>0.0884)&(K_mean[iu]<=0.0884))[0]
for c in cross:
    i,j=iu[0][c],iu[1][c]; print(ids[i][-6:],ids[j][-6:],"mean %.4f pw %.4f shared %.3f miss %.3f/%.3f"%(K_mean[i,j],K_pw[i,j],sh[i,j],miss[i],miss[j]))
c3=np.where((K_pw[iu]>0.0442)&(K_mean[iu]<=0.0442))[0]
mm=np.maximum(miss[iu[0][c3]],miss[iu[1][c3]])
print(len(c3),"pairs cross 0.0442; max-missingness of pair: median %.3f; share with a sample >10%% missing: %.2f"%(np.median(mm),(mm>0.10).mean()))
print("samples with >10%% missing: %d; >5%%: %d"%((miss>0.10).sum(),(miss>0.05).sum()))
# mean ratio of K_pw to K_mean on top-tail pairs
t=K_mean[iu]>0.0442; print("ratio pw/mean for pairs >0.0442 under mean: median %.3f, range %.3f-%.3f"%tuple(np.r_[np.median(K_pw[iu][t]/K_mean[iu][t]),np.min(K_pw[iu][t]/K_mean[iu][t]),np.max(K_pw[iu][t]/K_mean[iu][t])]))
# does background (unrelated) depend on missingness?
v=K_mean[iu]; mx=np.maximum(miss[iu[0]],miss[iu[1]])
hi=mx>0.10
print("background SD (robust) low-miss pairs %.5f vs high-miss pairs %.5f"%(1.4826*np.median(np.abs(v[~hi]-np.median(v[~hi]))),1.4826*np.median(np.abs(v[hi]-np.median(v[hi])))))
