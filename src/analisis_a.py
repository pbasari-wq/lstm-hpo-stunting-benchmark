import json, numpy as np, varian, optimasi as o
from sklearn.metrics import f1_score
d=varian.data(42); yV,yU=d['y_validasi'],d['y_uji']
konf=json.load(open('konfigurasi_a.json'))
R={}
for b in open('hasil/A_seragam.jsonl'):
    r=json.loads(b); k=json.dumps(r['t']['k'],sort_keys=True)
    pV,pU=np.array(r['pV']),np.array(r['pU']); a=o.cari_ambang(yV,pV)
    R.setdefault(k,{})[r['t']['benih']]=dict(pV=pV,pU=pU,amb=a,f1=f1_score(yU,(pU>=a).astype(int)),f1v=f1_score(yV,(pV>=a).astype(int)))
lab={l:k for k,ls in konf.items() for l in ls}
bm=lambda l:np.array([R[lab[l]][s]['f1'] for s in range(10)])
print('BASELINE 10 benih', bm('BASELINE').mean().round(4), 'naskah 0.7184')
grid=[l for l in lab if l.startswith('TOP') and json.loads(lab[l])==dict(HL=1,NL=64,AF='tanh',DO=0.5,OP='adam',LR=0.00075)][0]
print('GRID =',grid, bm(grid).mean().round(4),'naskah 0.7199')
# seleksi stabil? val F1 per benih untuk TOP30
top=[f'TOP{i}' for i in range(1,31)]
V=np.array([[R[lab[t]][s]['f1v'] for s in range(10)] for t in top]); Tt=np.array([[R[lab[t]][s]['f1'] for s in range(10)] for t in top])
from scipy.stats import spearmanr
print('val F1 benih0 vs rerata benih1-9 (Spearman, TOP30):', spearmanr(V[:,0],V[:,1:].mean(1)))
print('rerata val F1 (10 benih) vs rerata test F1, TOP30:', spearmanr(V.mean(1),Tt.mean(1)))
print('peringkat GRID menurut rerata val 10 benih:', int(np.argsort(-V.mean(1)).tolist().index(top.index(grid)))+1,'dari 30')
print('6 seri optimum: rerata test F1 10 benih', [round(Tt[i].mean(),4) for i in range(6)])
for arm in ['GA','CSA','ACO','RS']:
    M=np.array([bm(f'{arm}{r}') for r in range(10)])  # run x benih
    run_mean=M.mean(1)
    within=M.var(1,ddof=1).mean(); between=run_mean.var(ddof=1)
    print(f'{arm}: F1 {run_mean.mean():.4f}  SD antar-run (pencarian) {np.sqrt(between):.4f}  SD dalam-konfig (pelatihan) {np.sqrt(within):.4f}')
for arm in ['BASELINE',grid]: print(arm, f'{bm(arm).mean():.4f} SD pelatihan {bm(arm).std(ddof=1):.4f}')
