import pickle, numpy as np, pandas as pd, varian, itertools
z=np.load('dataset_v2_a.npz',allow_pickle=True); y=z['y']; g=z['baby_id']
iL,iV,iU=varian.indeks(42); yU=y[iU]; gU=g[iU]
arm=pickle.load(open('arm.pkl','rb'))
anak,inv=np.unique(gU,return_inverse=True); nA=len(anak)
def hitung(L):
    W=np.array([w for _,w in L]); W=W/W.sum()
    P=np.array([(m['pU']>=m['amb']).astype(int) for m,_ in L])           # model x sekuens
    tp=((P==1)&(yU==1)); fp=((P==1)&(yU==0)); fn=((P==0)&(yU==1))
    C=lambda M: np.array([np.bincount(inv,weights=r,minlength=nA) for r in M]).T   # anak x model
    return C(tp),C(fp),C(fn),W
B=2000; rng=np.random.default_rng(2026)
Wb=rng.multinomial(nA,np.ones(nA)/nA,size=B).astype(float)   # B x anak
def f1boot(L):
    tp,fp,fn,W=hitung(L); TP,FP,FN=Wb@tp,Wb@fp,Wb@fn
    F=2*TP/(2*TP+FP+FN); return F@W
utama=['BASELINE','GRID','RS','GA','CSA','ACO']
lain=['RF_gabungan','RF_deret','LR_gabungan','MLP_gabungan','PERSISTENSI','HAZ_TERAKHIR','GRID_tanpa_statis','BASELINE_tanpa_statis','BASELINE_statis_terbatas','GRID_statis_terbatas']
F={a:f1boot(arm[a]) for a in utama+lain}
# titik (tanpa bootstrap)
one=np.ones((1,nA))
def titik(L):
    tp,fp,fn,W=hitung(L); TP,FP,FN=one@tp,one@fp,one@fn; return float(((2*TP/(2*TP+FP+FN))@W)[0])
rows=[]
for a in utama+lain:
    rows.append(dict(arm=a,F1=titik(arm[a]),SE_sampling=F[a].std(ddof=1),CI95_lo=np.percentile(F[a],2.5),CI95_hi=np.percentile(F[a],97.5)))
T1=pd.DataFrame(rows).set_index('arm'); print(T1.round(4).to_string()); T1.to_csv('tabel_bootstrap_arm.csv')
# berpasangan
M=0.02; rows=[]
pairs=list(itertools.combinations(utama,2))+[('GRID',x) for x in lain]+[('RF_gabungan','BASELINE'),('BASELINE','PERSISTENSI')]
for a,b in pairs:
    D=F[a]-F[b]; dhat=titik(arm[a])-titik(arm[b]); se=D.std(ddof=1)
    p_beda=min(1,2*min(np.mean(D<=0),np.mean(D>=0)))
    p_ekv=max(np.mean(D>=M),np.mean(D<=-M))        # TOST bootstrap
    rows.append(dict(A=a,B=b,selisih=dhat,CI95_lo=np.percentile(D,2.5),CI95_hi=np.percentile(D,97.5),CI90_lo=np.percentile(D,5),CI90_hi=np.percentile(D,95),p_beda=p_beda,p_ekuivalen=p_ekv,grup='utama' if (a in utama and b in utama) else 'lain'))
T=pd.DataFrame(rows)
from statsmodels.stats.multitest import multipletests
for grp in ['utama']:
    k=T.grup==grp
    T.loc[k,'p_beda_holm']=multipletests(T.loc[k,'p_beda'],method='holm')[1]
    T.loc[k,'p_ekv_holm']=multipletests(T.loc[k,'p_ekuivalen'],method='holm')[1]
pd.set_option('display.width',250); print(T.round(4).to_string()); T.to_csv('tabel_bootstrap_pasangan.csv',index=False)
# sensitivitas margin
for M2 in [0.01,0.015,0.02,0.03]:
    ok=[f'{a}-{b}' for a,b in itertools.combinations(utama,2) if max(np.mean(F[a]-F[b]>=M2),np.mean(F[a]-F[b]<=-M2))<0.05]
    print(f'margin ±{M2}: ekuivalen (p<0.05, tanpa koreksi) {len(ok)}/15')
