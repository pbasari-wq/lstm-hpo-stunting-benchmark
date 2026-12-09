"""Menjalankan ulang pencarian GA/CSA/ACO/RS dengan singgahan KOSONG per run
(run independen), kebugaran diambil dari peta 3.375 konfigurasi (identik dengan
pelatihan benih 0). Tidak ada pelatihan; hanya menghitung usulan & evaluasi unik."""
import json, numpy as np, pandas as pd, optimasi as o
peta = pd.read_csv('../results/exhaustive_map/peta_ruang.csv')
def kn(k): return (int(k['HL']), int(k['NL']), k['AF'], round(float(k['DO']),4), k['OP'], round(float(k['LR']),7))
P = {kn(r): r for r in peta.to_dict('records')}
class Lookup:
    def __init__(s): s.isi=set(); s.n_latih=0; s.n_minta=0; s.detik=0.0
    def bugar(s,k):
        s.n_minta+=1; key=kn(k)
        if key not in s.isi:
            s.isi.add(key); s.n_latih+=1; s.detik+=P[key]['detik']
        return P[key]['f1_validasi']
out={}
for nama in ['GA','CSA','ACO','RS']:
    out[nama]=[]
    for b in range(10):
        L=Lookup(); k,f,riw=o.jalankan_pencarian(nama,L,b,o.MAKS_GENERASI)
        out[nama].append(dict(benih=b,konfigurasi={g:(v.item() if hasattr(v,'item') else v) for g,v in k.items()},bugar=f,generasi=len(riw),n_unik=L.n_latih,n_minta=L.n_minta,detik_latih=round(L.detik,1),
            f1_uji_benih0=P[kn(k)]['f1'], riwayat=[(r['generasi'],r['bugar_terbaik'],r['n_latih_kumulatif']) for r in riw]))
json.dump(out,open('sim_search.json','w'),indent=1)
ref=json.load(open('../results/original_runs/ga_csa_runs.json'))
ref['ACO']=json.load(open('../results/original_runs/aco_runs.json'))['ACO']
for nama in ['GA','CSA','ACO']:
    cocok=sum(kn(a['konfigurasi'])==kn(r['konfigurasi']) and abs(a['bugar']-r['bugar_validasi'])<1e-6 for a,r in zip(out[nama],sorted(ref[nama],key=lambda x:x['benih'])))
    print(nama,'pemenang cocok dgn log:',cocok,'/10')
for nama,v in out.items():
    u=np.array([x['n_unik'] for x in v]); g=np.array([x['generasi'] for x in v]); bv=np.array([x['bugar'] for x in v]); t=np.array([x['detik_latih'] for x in v])
    print(f"{nama:4} gen {g.mean():.1f} ({g.min()}-{g.max()})  unik {u.mean():.1f} ({u.min()}-{u.max()}) = {u.mean()/3375*100:.2f}%  detik {t.mean():.0f}  bugar {bv.mean():.4f}  optimum {np.sum(bv>0.8121)}/10  f1uji(b0) {np.mean([x['f1_uji_benih0'] for x in v]):.4f}")
