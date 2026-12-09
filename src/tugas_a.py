import json, pandas as pd, optimasi as o, runner, sys
peta=pd.read_csv('peta_ruang.csv'); sim=json.load(open('sim_search.json'))
def norm(k): return dict(HL=int(k['HL']),NL=int(k['NL']),AF=k['AF'],DO=float(k['DO']),OP=k['OP'],LR=float(k['LR']))
konf={}
def tambah(k,label): konf.setdefault(json.dumps(norm(k),sort_keys=True),[]).append(label)
tambah(o.BAKU,'BASELINE')
for i,r in enumerate(peta.head(30).to_dict('records')): tambah(r,f'TOP{i+1}')
for nama in ['GA','CSA','ACO','RS']:
    for x in sim[nama]: tambah(x['konfigurasi'],f"{nama}{x['benih']}")
json.dump(konf,open('konfigurasi_a.json','w'),indent=1)
tugas=[dict(split=42,k=json.loads(k),benih=b,varian='penuh') for k in konf for b in range(10)]
print(len(konf),'konfigurasi unik', len(tugas),'tugas')
if __name__=='__main__': runner.jalankan('A_seragam',tugas,batas=int(sys.argv[1]) if len(sys.argv)>1 else 520)
