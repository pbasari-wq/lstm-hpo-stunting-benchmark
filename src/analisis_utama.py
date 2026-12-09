import json, numpy as np, pandas as pd, varian, optimasi as o, muat
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, brier_score_loss, recall_score, precision_score, matthews_corrcoef
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
rng=np.random.default_rng(2026)
z=np.load('dataset_v2_a.npz',allow_pickle=True); g=z['baby_id']; X=z['X']; S=z['statis']; y=z['y']
iL,iV,iU=varian.indeks(42); yV,yU=y[iV],y[iU]; gU=g[iU]
d=varian.data(42)
konf=json.load(open('konfigurasi_a.json')); lab={l:k for k,ls in konf.items() for l in ls}
A=muat.muat('A_seragam')
byk={}
for m in A: byk.setdefault(muat.kunci(m['t']['k']),{})[m['t']['benih']]=m
GRIDK=muat.kunci(dict(HL=1,NL=64,AF='tanh',DO=0.5,OP='adam',LR=0.00075))
# ---- daftar model per arm: (pU, ambang, bobot)
arm={}
arm['BASELINE']=[(byk[lab['BASELINE']][s],1/10) for s in range(10)]
arm['GRID']=[(byk[GRIDK][s],1/10) for s in range(10)]
for a in ['RS','GA','CSA','ACO']:
    arm[a]=[(byk[lab[f'{a}{r}']][s],1/100) for r in range(10) for s in range(10)]
# ---- baseline lain
def ambang_dan_simpan(nama,pV,pU,lst): lst.append((dict(pV=pV,pU=pU,amb=o.cari_ambang(yV,pV)),None))
lain={}
Xf=X.reshape(len(X),-1)
from sklearn.impute import SimpleImputer; from sklearn.preprocessing import StandardScaler
def siap(F):
    imp=SimpleImputer(strategy='median').fit(F[iL]); sc=StandardScaler().fit(imp.transform(F[iL]))
    return [sc.transform(imp.transform(F[i])) for i in (iL,iV,iU)]
pw=d['pos_weight']
FEAT={'gabungan':np.hstack([Xf,S]),'statis':S,'deret':Xf}
for fn,F in FEAT.items():
    FL,FV,FU=siap(F)
    m=LogisticRegression(max_iter=5000,class_weight={0:1,1:pw}).fit(FL,y[iL])
    lain[f'LR_{fn}']=[(dict(pV=m.predict_proba(FV)[:,1],pU=m.predict_proba(FU)[:,1]),1)]
    lain[f'RF_{fn}']=[];
    for s in range(10):
        m=RandomForestClassifier(500,min_samples_leaf=5,class_weight='balanced',random_state=s,n_jobs=2).fit(FL,y[iL])
        lain[f'RF_{fn}'].append((dict(pV=m.predict_proba(FV)[:,1],pU=m.predict_proba(FU)[:,1]),1/10))
    if fn=='gabungan':
        lain['MLP_gabungan']=[]
        for s in range(10):
            # MLP tanpa bobot kelas (sklearn tak mendukung) -> ambang validasi menangani ketidakseimbangan
            m=MLPClassifier((64,32),alpha=1e-3,max_iter=500,early_stopping=True,random_state=s).fit(FL,y[iL])
            lain['MLP_gabungan'].append((dict(pV=m.predict_proba(FV)[:,1],pU=m.predict_proba(FU)[:,1]),1/10))
for nm,L in lain.items():
    for mm,_ in L: mm['amb']=o.cari_ambang(yV,mm['pV'])
    arm[nm]=[(mm,w) for mm,w in L]
# persistensi: status stunting pada kunjungan terakhir (X kolom 5)
pers=dict(pV=X[iV,2,5].astype(float),pU=X[iU,2,5].astype(float),amb=0.5); arm['PERSISTENSI']=[(pers,1)]
# HAZ terakhir < ambang yang dioptimalkan di validasi
hz=dict(pV=-X[iV,2,3],pU=-X[iU,2,3]); hz['amb']=o.cari_ambang(yV,hz['pV']); arm['HAZ_TERAKHIR']=[(hz,1)]
# ablasi LSTM
B=muat.muat('B_ablasi')
for m in B:
    v=m['t']['varian']; nm=('BASELINE' if muat.kunci(m['t']['k'])==muat.kunci(o.BAKU) else 'GRID')+'_'+v
    if v=='statis_terbatas':
        dd=varian.data(42,'statis_terbatas'); m['amb']=o.cari_ambang(dd['y_validasi'],m['pV'])
    arm.setdefault(nm,[]).append((m,1/10))
import pickle; pickle.dump(arm,open('arm.pkl','wb'))
# ---- metrik rata-rata per arm
def metrik(m):
    p=(m['pU']>=m['amb']).astype(int)
    return dict(F1=f1_score(yU,p),Sens=recall_score(yU,p),Prec=precision_score(yU,p,zero_division=0),MCC=matthews_corrcoef(yU,p),
        AUROC=roc_auc_score(yU,m['pU']),AUPR=average_precision_score(yU,m['pU']),Brier=brier_score_loss(yU,np.clip(m['pU'],0,1)))
rows=[]
for nm,L in arm.items():
    M=pd.DataFrame([metrik(m) for m,_ in L]); w=np.array([x for _,x in L]); w=w/w.sum()
    r={k:float((M[k]*w).sum()) for k in M}; r['arm']=nm; r['n_model']=len(L); rows.append(r)
T=pd.DataFrame(rows).set_index('arm'); pd.set_option('display.width',200)
print(T.round(4).to_string())
T.to_csv('tabel_arm.csv')
