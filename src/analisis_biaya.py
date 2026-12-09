import json, numpy as np, pandas as pd
sim=json.load(open('sim_search.json')); peta=pd.read_csv('peta_ruang.csv'); v=peta.f1_validasi.values; t=peta.f1.values; dt=peta.detik.values
rng=np.random.default_rng(1); rows=[]
for a in ['GA','CSA','ACO','RS']:
    L=sim[a]; u=np.array([x['n_unik'] for x in L])
    # random search dengan anggaran evaluasi unik yang sama persis per run (Monte Carlo 2000)
    rs=[]
    for n in u:
        bv=[]
        for _ in range(2000):
            idx=rng.choice(len(v),n,replace=False); bv.append(v[idx].max())
        rs.append(np.mean(bv))
    rows.append(dict(metode=a,generasi=f"{np.mean([x['generasi'] for x in L]):.1f} ({min(x['generasi'] for x in L)}-{max(x['generasi'] for x in L)})",
        evaluasi_unik=f"{u.mean():.1f} ({u.min()}-{u.max()})",persen_ruang=round(u.mean()/3375*100,2),
        detik_latih_kumulatif=round(np.mean([x['detik_latih'] for x in L])),persen_waktu_enumerasi=round(np.mean([x['detik_latih'] for x in L])/dt.sum()*100,2),
        F1_val_terbaik=round(np.mean([x['bugar'] for x in L]),4),mencapai_optimum=f"{sum(x['bugar']>0.8121 for x in L)}/10",
        RS_anggaran_sama_F1_val=round(np.mean(rs),4)))
T=pd.DataFrame(rows); print(T.to_string()); print('enumerasi total detik (jumlah waktu latih tunggal):',round(dt.sum()))
T.to_csv('tabel_biaya.csv',index=False)
