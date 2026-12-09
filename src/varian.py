"""Data per split dan varian model (penuh / tanpa statis / tanpa sekuens / statis terbatas)."""
import numpy as np, torch, torch.nn as nn, optimasi as o
from functools import lru_cache
from sklearn.model_selection import GroupShuffleSplit
from sklearn.impute import SimpleImputer
# fitur statis yang waktu pencatatannya tidak dapat dipastikan (diisi di profil anak tanpa tanggal)
TIDAK_PASTI=['vit_a_agustus','vit_a_februari','bcg','hepatitis_b0','dpthb1','dpthb2','dpthb3','campak_mr','polio1','polio2','polio3','polio4','ipv','imunisasi_jumlah','imunisasi_lengkap','ada_catatan_gizi','asi_eksklusif_bln','asi_ada','imd']
def indeks(split):
    z=np.load('dataset_v2_a.npz',allow_pickle=True); X,y,g=z['X'],z['y'],z['baby_id']
    iL,sisa=next(GroupShuffleSplit(1,test_size=0.30,random_state=split).split(X,y,g))
    jV,jU=next(GroupShuffleSplit(1,test_size=0.5,random_state=split).split(X[sisa],y[sisa],g[sisa]))
    return iL,sisa[jV],sisa[jU]
@lru_cache(None)
def data(split=42, varian='penuh'):
    z=np.load('dataset_v2_a.npz',allow_pickle=True)
    X,S,y,g=z['X'].copy(),z['statis'].copy(),z['y'],z['baby_id']; nama=list(z['nama_statis'])
    if varian=='statis_terbatas':
        keep=[i for i,n in enumerate(nama) if n not in TIDAK_PASTI]; S=S[:,keep]
    iL,iV,iU=indeks(split)
    imp=SimpleImputer(strategy='median'); S_=np.empty_like(S)
    S_[iL]=imp.fit_transform(S[iL]); S_[iV]=imp.transform(S[iV]); S_[iU]=imp.transform(S[iU])
    nf=X.shape[2]; mu=X[iL].reshape(-1,nf).mean(0); sd=X[iL].reshape(-1,nf).std(0)+1e-8
    ms,ss=S_[iL].mean(0),S_[iL].std(0)+1e-8
    T=lambda i:(torch.tensor((X[i]-mu)/sd,dtype=torch.float32),torch.tensor((S_[i]-ms)/ss,dtype=torch.float32),torch.tensor(y[i].astype(np.float32)))
    d=dict(latih=T(iL),validasi=T(iV),uji=T(iU),y_validasi=y[iV],y_uji=y[iU],n_fitur=nf,n_statis=S_.shape[1])
    yL=y[iL]; d['pos_weight']=float((yL==0).sum())/float((yL==1).sum())
    return d
class TanpaStatis(nn.Module):
    def __init__(s,nf,k):
        super().__init__(); s.lstm=nn.LSTM(nf,k['NL'],num_layers=k['HL'],batch_first=True,dropout=k['DO'] if k['HL']>1 else 0.0)
        s.kepala=nn.Sequential(nn.Dropout(k['DO']),nn.Linear(k['NL'],32),o.AKTIVASI[k['AF']](),nn.Dropout(k['DO']),nn.Linear(32,1))
    def forward(s,x,st): h,_=s.lstm(x); return s.kepala(h[:,-1,:]).squeeze(1)
class TanpaDeret(nn.Module):
    """MLP pada fitur statis saja (kepala yang sama, tanpa LSTM)."""
    def __init__(s,ns,k):
        super().__init__(); s.kepala=nn.Sequential(nn.Dropout(k['DO']),nn.Linear(ns,32),o.AKTIVASI[k['AF']](),nn.Dropout(k['DO']),nn.Linear(32,1))
    def forward(s,x,st): return s.kepala(st).squeeze(1)
def latih(d,k,benih,varian='penuh'):
    if varian in ('penuh','statis_terbatas'): return o.latih(d,k,benih)
    asli=o.Jaringan
    o.Jaringan=(lambda nf,ns,k_: TanpaStatis(nf,k_)) if varian=='tanpa_statis' else (lambda nf,ns,k_: TanpaDeret(ns,k_))
    try: return o.latih(d,k,benih)
    finally: o.Jaringan=asli
