import json, numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score
def cari_ambang(y, p):
    calon=np.unique(np.quantile(p,np.linspace(0.02,0.98,97)))
    return max(calon,key=lambda a:f1_score(y,(p>=a).astype(int),zero_division=0))
z=np.load('dataset_v2_a.npz',allow_pickle=True); X,y,g=z['X'],z['y'],z['baby_id']
iL,sisa=next(GroupShuffleSplit(1,test_size=0.30,random_state=42).split(X,y,g))
jV,jU=next(GroupShuffleSplit(1,test_size=0.5,random_state=42).split(X[sisa],y[sisa],g[sisa]))
iV,iU=sisa[jV],sisa[jU]; yV,yU=y[iV],y[iU]; gU=g[iU]
print('n uji',len(iU),'anak',len(np.unique(gU)),'pos',yU.sum())
konf=json.load(open('konfigurasi_a.json')); lab={l:k for k,ls in konf.items() for l in ls}
key=lambda k: json.dumps(k,sort_keys=True)
byk={}
for b in open('hasil/A_seragam.jsonl'):
    r=json.loads(b)
    if r.get('gagal') or r['t']['split']!=42: continue
    pV,pU=np.array(r['pV']),np.array(r['pU'])
    byk.setdefault(key(r['t']['k']),{})[r['t']['benih']]=dict(pU=pU,amb=cari_ambang(yV,pV),pV=pV)
GRIDK=key(dict(HL=1,NL=64,AF='tanh',DO=0.5,OP='adam',LR=0.00075))
arm={'BASELINE':[byk[lab['BASELINE']][s] for s in range(10)],'GRID':[byk[GRIDK][s] for s in range(10)]}
for a in ['RS','GA','CSA','ACO']: arm[a]=[byk[lab[f'{a}{r}']][s] for r in range(10) for s in range(10)]
anak,inv=np.unique(gU,return_inverse=True); nA=len(anak)
rng=np.random.default_rng(2026); Wb=rng.multinomial(nA,np.ones(nA)/nA,size=2000).astype(float)
C=lambda v: np.bincount(inv,weights=v,minlength=nA)
s3=X[iU,2,5]; inc=(s3==0)&(yU==1); per=(s3==1)&(yU==1)
out={}
for a,L in arm.items():
    P=np.array([(m['pU']>=m['amb']).astype(float) for m in L])
    tp=np.mean([C(p*(yU==1)) for p in P],0); fn=np.mean([C((1-p)*(yU==1)) for p in P],0)
    tn=np.mean([C((1-p)*(yU==0)) for p in P],0); fp=np.mean([C(p*(yU==0)) for p in P],0)
    sens=tp.sum()/(tp.sum()+fn.sum()); spec=tn.sum()/(tn.sum()+fp.sum())
    S=(Wb@tp)/(Wb@tp+Wb@fn); Sp=(Wb@tn)/(Wb@tn+Wb@fp)
    si=np.mean([p[inc].mean() for p in P]); sp_=np.mean([p[per].mean() for p in P])
    TP,FP,FN,TN=[np.mean([((p==1)&(yU==1)).sum() for p in P]),np.mean([((p==1)&(yU==0)).sum() for p in P]),np.mean([((p==0)&(yU==1)).sum() for p in P]),np.mean([((p==0)&(yU==0)).sum() for p in P])]
    out[a]=dict(sens=sens,sens_lo=np.percentile(S,2.5),sens_hi=np.percentile(S,97.5),spec=spec,spec_lo=np.percentile(Sp,2.5),spec_hi=np.percentile(Sp,97.5),inc=si,per=sp_,TP=TP,FP=FP,FN=FN,TN=TN)
    print(a,{k:round(v,3) for k,v in out[a].items()})
print('inc',inc.sum(),'per',per.sum())
# persistence
pp=s3.astype(float); print('PERS sens',pp[yU==1].mean().round(3),'spec',(1-pp[yU==0]).mean().round(3),'inc',pp[inc].mean(),'per',pp[per].mean())
# calibration bins for GRID & BASELINE (pooled over seeds), with Platt
from sklearn.linear_model import LogisticRegression
lg=lambda p: np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
cal={}
for a in ['BASELINE','GRID']:
    raw=[];pl=[]
    for m in arm[a]:
        f=LogisticRegression(C=1e6).fit(lg(m['pV'])[:,None],yV); raw.append(m['pU']); pl.append(f.predict_proba(lg(m['pU'])[:,None])[:,1])
    cal[a]=dict(raw=np.mean(raw,0).tolist(),platt=np.mean(pl,0).tolist())
cal['y']=yU.tolist()
json.dump(dict(tabel=out,cal=cal),open('tambahan.json','w'))
