import pickle, json, numpy as np, pandas as pd, varian, muat, optimasi as o
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score
from scipy.stats import spearmanr
z=np.load('dataset_v2_a.npz',allow_pickle=True); y=z['y']; X=z['X']
iL,iV,iU=varian.indeks(42); yU,yV=y[iU],y[iV]
arm=pickle.load(open('arm.pkl','rb'))
lg=lambda p: np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
print('== KALIBRASI (rata-rata atas model) ==')
for a in ['BASELINE','GRID','CSA','RF_gabungan','LR_gabungan']:
    r=[]
    for m,_ in arm[a]:
        p=np.clip(m['pU'],1e-6,1-1e-6); L=lg(p)[:,None]
        cs=LogisticRegression(C=1e6).fit(L,yU); slope=cs.coef_[0][0]
        ci=LogisticRegression(C=1e6).fit(np.zeros_like(L),yU,sample_weight=None)  # placeholder
        # intercept-in-the-large: rerata(y) - rerata(p) dan O/E
        pl=LogisticRegression(C=1e6).fit(lg(m['pV'])[:,None],yV); pr=pl.predict_proba(L)[:,1]
        r.append(dict(brier=brier_score_loss(yU,p),slope=slope,OE=yU.mean()/p.mean(),brier_platt=brier_score_loss(yU,pr),OE_platt=yU.mean()/pr.mean()))
    print(a, pd.DataFrame(r).mean().round(3).to_dict())
print('prevalensi uji', yU.mean().round(3))
print('== INSIDEN vs PERSISTEN di data uji ==')
s3=X[iU,2,5]; inc=(s3==0)&(yU==1); per=(s3==1)&(yU==1); rec=(s3==1)&(yU==0)
print('positif target',yU.sum(),'sudah stunting di t3',per.sum(),'insiden baru',inc.sum(),'pulih (t3 stunting, target tidak)',rec.sum())
for a in ['BASELINE','GRID','CSA','RF_gabungan','PERSISTENSI']:
    sens_inc=np.mean([((m['pU']>=m['amb'])[inc]).mean() for m,_ in arm[a]])
    sens_per=np.mean([((m['pU']>=m['amb'])[per]).mean() for m,_ in arm[a]])
    fp_rec=np.mean([((m['pU']>=m['amb'])[rec]).mean() for m,_ in arm[a]])
    print(f'{a:12} sens insiden {sens_inc:.3f}  sens persisten {sens_per:.3f}  tebak-stunting pd anak yg pulih {fp_rec:.3f}')
print('== STABILITAS ANTAR PARTISI ==')
konf=json.load(open('konfigurasi_a.json')); lab={l:k for k,ls in konf.items() for l in ls}
peta=pd.read_csv('peta_ruang.csv'); kn=lambda r: muat.kunci(dict(HL=int(r['HL']),NL=int(r['NL']),AF=r['AF'],DO=float(r['DO']),OP=r['OP'],LR=float(r['LR'])))
v42={kn(r):r['f1_validasi'] for r in peta.to_dict('records')}
C=muat.muat('C_partisi'); rows=[]
for m in C:
    d=varian.data(m['t']['split']); pr=(m['pU']>=m['amb']).astype(int)
    rows.append(dict(split=m['t']['split'],k=muat.kunci(m['t']['k']),benih=m['t']['benih'],f1v=f1_score(d['y_validasi'],(m['pV']>=m['amb']).astype(int)),f1=f1_score(d['y_uji'],pr)))
R=pd.DataFrame(rows); A=R.groupby(['split','k'])[['f1v','f1']].mean().reset_index()
GRIDK=muat.kunci(dict(HL=1,NL=64,AF='tanh',DO=0.5,OP='adam',LR=0.00075))
grp=lambda k: 'BASELINE' if 'BASELINE' in konf[k] else None
out=[]
for s,dd in A.groupby('split'):
    dd=dd.set_index('k'); rho=spearmanr([v42[k] for k in dd.index],dd.f1v).statistic
    rank=int((dd.f1v>dd.loc[GRIDK,'f1v']).sum())+1
    rec=dict(split=s,n_uji=len(varian.indeks(s)[2]),rho_val42_vs_vals=round(rho,3),peringkat_GRID_dr41=rank,BASELINE=dd.loc[lab['BASELINE'],'f1'],GRID=dd.loc[GRIDK,'f1'])
    for a in ['RS','GA','CSA','ACO']: rec[a]=np.mean([dd.loc[lab[f'{a}{r}'],'f1'] for r in range(10)])
    rec['terbaik_val_split_ini']=dd.loc[dd.f1v.idxmax(),'f1']; rec['rentang_f1_panel']=dd.f1.max()-dd.f1.min()
    out.append(rec)
O=pd.DataFrame(out); print(O.round(4).to_string()); print('rata-rata', O.drop(columns='split').mean().round(4).to_dict())
O.to_csv('tabel_partisi.csv',index=False)
