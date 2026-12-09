"""Pelatih paralel yang bisa dilanjutkan. Tiap tugas = (split, konfigurasi, benih, varian).
Menyimpan peluang validasi & uji per sekuens ke hasil/<nama>.jsonl."""
import json, os, sys, time, hashlib, multiprocessing as mp
import numpy as np
D=None
def kunci(t): return hashlib.md5(json.dumps(t,sort_keys=True).encode()).hexdigest()
def init():
    global o; import torch; torch.set_num_threads(1); import optimasi as o
def kerja(t):
    import varian
    d=varian.data(t['split'], t.get('varian','penuh'))
    import optimasi as o
    t0=time.time(); h=varian.latih(d,t['k'],t['benih'],t.get('varian','penuh'))
    if h is None: return dict(t=t,gagal=True)
    return dict(t=t,pV=[float(x) for x in h['pV']],pU=[float(x) for x in h['pU']],epoch=h['epoch'],n_par=h['n_par'],detik=round(time.time()-t0,2))
def jalankan(nama,tugas,batas=520,proses=2):
    f=f'hasil/{nama}.jsonl'; os.makedirs('hasil',exist_ok=True)
    sudah=set()
    if os.path.exists(f):
        for b in open(f): sudah.add(kunci(json.loads(b)['t']))
    sisa=[t for t in tugas if kunci(t) not in sudah]
    print(f'{nama}: {len(tugas)} tugas, sudah {len(tugas)-len(sisa)}, sisa {len(sisa)}',flush=True)
    t0=time.time(); n=0
    with mp.Pool(proses,initializer=init) as p, open(f,'a') as out:
        for r in p.imap_unordered(kerja,sisa):
            out.write(json.dumps(r)+'\n'); out.flush(); n+=1
            if time.time()-t0>batas: p.terminate(); break
    print(f'selesai {n} dalam {time.time()-t0:.0f}s; sisa {len(sisa)-n}',flush=True)
    return len(sisa)-n
