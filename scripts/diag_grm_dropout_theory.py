"""Simulation check of the derivation in Supplementary Note 2: symmetric allelic dropout gives a KING-robust background of about -(d_i+d_j)/2, while the GRM off-diagonal is unaffected.
Run from the project root: pixi run python scripts/diag_grm_dropout_theory.py
"""
import numpy as np
rng=np.random.default_rng(1)
M,n=20000,120
p=rng.uniform(0.05,0.5,M)
x=rng.binomial(2,p[:,None],(M,n)).astype(float)       # unrelated, HWE
d=rng.uniform(0.0,0.18,n)                             # per-sample symmetric dropout prob, mean 0.09
def degrade(x,d,asym=0.5):
    y=x.copy(); het=(x==1)
    drop=het&(rng.random(x.shape)<d[None,:])
    to_hom=rng.random(x.shape)<asym                   # prob. dropped het -> 2 (ref-hom); asym=0.5 symmetric
    y[drop&to_hom]=2; y[drop&~to_hom]=0; return y
def king(y):
    het=(y==1).astype(float); h0=(y==0).astype(float); h2=(y==2).astype(float)
    hh=het.T@het; ib=h0.T@h2+h2.T@h0
    nh=het.sum(0); return (hh-2*ib)/(nh[:,None]+nh[None,:])
def grm(y):
    pp=y.mean(1)/2; z=(y-2*pp[:,None])/np.sqrt(2*pp[:,None]*(1-pp[:,None])); return z.T@z/len(pp)/2
iu=np.triu_indices(n,1); pair_d=(d[:,None]+d[None,:])[iu]
for asym in (0.5,0.8,1.0):
    y=degrade(x,d,asym); K=king(y)[iu]; G=grm(y)[iu]
    pred=-pair_d/(2-pair_d)
    print(f"asym={asym}: KING bg mean {K.mean():+.4f} (pred symmetric {pred.mean():+.4f}, corr(K,pred) {np.corrcoef(K,pred)[0,1]:.3f}) | GRM bg mean {G.mean():+.5f}, SD {G.std():.4f}, corr(G,d_i+d_j) {np.corrcoef(G,pair_d)[0,1]:+.3f}")
y0=x; print("no dropout: KING bg %+.4f GRM bg %+.5f SD %.4f"%(king(y0)[iu].mean(),grm(y0)[iu].mean(),grm(y0)[iu].std()))
# related pair signal: full sibs via simulate
