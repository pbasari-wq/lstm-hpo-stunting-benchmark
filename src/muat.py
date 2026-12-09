import json, numpy as np, varian, optimasi as o
def muat(nama, split=None):
    """kembalikan list model: dict(t, pV, pU, amb, yV, yU, iU)"""
    out=[]
    for b in open(f'hasil/{nama}.jsonl'):
        r=json.loads(b)
        if r.get('gagal'): continue
        s=r['t']['split']
        if split is not None and s!=split: continue
        d=varian.data(s, r['t'].get('varian','penuh') if r['t'].get('varian')=='statis_terbatas' else 'penuh')
        pV,pU=np.array(r['pV']),np.array(r['pU'])
        out.append(dict(t=r['t'],pV=pV,pU=pU,amb=o.cari_ambang(d['y_validasi'],pV)))
    return out
def kunci(k): return json.dumps(k,sort_keys=True)
