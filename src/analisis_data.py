import numpy as np, pandas as pd, varian
import os
P=os.environ.get('DATA_DIR','./')  # folder with the raw cohort files (not public)
d=pd.read_csv(P+'Claude outputs/dataset_v2_a.csv'); z=np.load('dataset_v2_a.npz',allow_pickle=True)
assert (d.baby_id.values==z['baby_id']).all()
iL,iV,iU=varian.indeks(42); part=np.empty(len(d),object); part[iL]='latih'; part[iV]='validasi'; part[iU]='uji'; d['partisi']=part
print('== JARAK ANTAR KUNJUNGAN (bulan) ==')
for a,b in [('t1','t2'),('t2','t3')]:
    x=d[f'{b}_umur_bulan']-d[f'{a}_umur_bulan']; print(a,b,x.describe(percentiles=[.05,.25,.5,.75,.95]).round(2).to_dict())
print('umur t3', d.t3_umur_bulan.describe().round(1).to_dict())
# horizon aktual untuk subset pola 3-6-9->12 dari berkas deret_3_6_9_12 (umur target tercatat)
q=pd.read_csv(P+'deret_3_6_9_12/deret_3_6_9_12.csv')
m=d[d.pola=='3-6-9->12'].merge(q,left_on=['baby_id'],right_on=['baby_id'])
m=m[np.isclose(m.t3_umur_bulan,m.b9_umur_bulan)]
h=m.target_umur_bulan-m.t3_umur_bulan
print('horizon aktual subset 3-6-9->12: n',len(h),h.describe(percentiles=[.05,.5,.95]).round(2).to_dict(), 'label cocok',round((m.target_stunting_x==m.target_stunting_y).mean(),3))
print('== KETERISIAN ==')
for c in ['berat_lahir_ada','anak_ke_ada','asi_ada','wilayah_ada','ada_catatan_gizi']:
    g=d.groupby(c).target_stunting.agg(['size','mean']); print(c, 'proporsi=1:',round(d[c].mean(),3), 'prevalensi target per nilai:', g['mean'].round(3).to_dict())
print('imunisasi_jumlah median',d.imunisasi_jumlah.median(),'nol:',round((d.imunisasi_jumlah==0).mean(),3))
print('sekuens per anak', d.groupby('baby_id').size().describe().round(2).to_dict())
print('pola',d.pola.value_counts().to_dict())
print('== GEOGRAFI ==')
b=pd.read_csv(P+'iposyandu_csv/babies.csv',usecols=['id','posyandus_id'],low_memory=False)
po=pd.read_csv(P+'iposyandu_csv/posyandus.csv',usecols=['id','village_id'],low_memory=False)
vi=pd.read_csv(P+'iposyandu_csv/villages.csv'); sd=pd.read_csv(P+'iposyandu_csv/sub_districts.csv'); di=pd.read_csv(P+'iposyandu_csv/districts.csv'); pr=pd.read_csv(P+'iposyandu_csv/provinces.csv')
w=(b.merge(po,left_on='posyandus_id',right_on='id',suffixes=('','_p')).merge(vi,left_on='village_id',right_on='id',suffixes=('','_v'))
   .merge(sd,left_on='sub_district_id',right_on='id',suffixes=('','_s')).merge(di,left_on='district_id',right_on='id',suffixes=('','_d')).merge(pr,left_on='province_id',right_on='id',suffixes=('','_pr')))
w=w[['id','name_d','name_pr']].rename(columns={'id':'baby_id','name_d':'kabkota','name_pr':'provinsi'}).drop_duplicates('baby_id')
a=d.drop_duplicates('baby_id').merge(w,on='baby_id',how='left')
print('anak',len(a),'tanpa wilayah',a.provinsi.isna().sum(),'provinsi',a.provinsi.nunique())
print(a.provinsi.value_counts(dropna=False).head(8).to_dict())
print('kab/kota teratas',a.kabkota.value_counts().head(6).to_dict())
s=d.merge(w,on='baby_id',how='left'); s['jabar']=np.where(s.provinsi.str.upper().str.contains('JAWA BARAT',na=False),'Jawa Barat',np.where(s.provinsi.isna(),'tidak diketahui','luar Jawa Barat'))
print(pd.crosstab(s.jabar,s.partisi))
s[['baby_id','partisi','jabar']].to_csv('wilayah_sekuens.csv',index=False)
