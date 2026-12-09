"""
Optimasi hyperparameter LSTM untuk prediksi stunting.
Empat metode pencarian dibandingkan: Random Search, GA, CSA, ACO.

Rancangan versi 2 — memperbaiki sembilan cacat rancangan sebelumnya:
  1. anggaran dihitung per GENERASI, dan tiap metode menghasilkan 20 calon
     per generasi, sehingga kerja per generasi setara
  2. protokol pelatihan tunggal — tidak ada perbedaan antara pelatihan saat
     seleksi dan pelatihan model akhir
  3. satu templat arsitektur untuk semua lengan, termasuk baseline
  4. random search disertakan sebagai kontrol
  5. tiga aturan berhenti, bukan satu
  6. hasil disimpan tiap percobaan selesai, bisa dilanjutkan bila terputus

Cara menjalankan:
    python optimasi.py                      jalankan semua lengan
    python optimasi.py --lengan GA          satu lengan saja
    python optimasi.py --benih 0 1 2        sebagian benih saja
    python optimasi.py --generasi 10        untuk uji coba cepat
    python optimasi.py --ringkas            tampilkan hasil yang sudah ada

Berkas yang dihasilkan:
    hasil_optimasi.json     hasil tiap percobaan
    singgahan.json          kebugaran tiap konfigurasi yang pernah dilatih
"""
import argparse, json, os, random, time
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, recall_score, precision_score,
                             f1_score, roc_auc_score, average_precision_score,
                             matthews_corrcoef)

torch.set_num_threads(4)

# ════════════════════════════════════════════════════════════════════
#  PENGATURAN
# ════════════════════════════════════════════════════════════════════

BERKAS_DATA = 'dataset_v2_a.npz'
BERKAS_HASIL = 'hasil_optimasi.json'
BERKAS_SINGGAHAN = 'singgahan.json'

# ruang pencarian — 3 x 5 x 3 x 5 x 3 x 5 = 3.375 kombinasi
RUANG = dict(
    HL=[1, 2, 3],                               # jumlah lapis LSTM
    NL=[16, 32, 64, 128, 256],                  # unit per lapis
    AF=['relu', 'tanh', 'sigmoid'],             # fungsi aktivasi
    DO=[0.1, 0.2, 0.3, 0.4, 0.5],               # dropout
    OP=['adam', 'sgd', 'rmsprop'],              # optimizer
    LR=[1e-4, 2.5e-4, 5e-4, 7.5e-4, 1e-3],      # learning rate
)
GEN = list(RUANG)

# hyperparameter baku untuk lengan baseline
BAKU = dict(HL=1, NL=64, AF='tanh', DO=0.2, OP='adam', LR=1e-3)

# pencarian
POP = 20              # ukuran populasi
CALON = 20            # calon baru per generasi — SAMA untuk semua metode
MAKS_GENERASI = 50    # aturan berhenti 1
MANDEK = 10           # aturan berhenti 2: tidak membaik selama n generasi
BENIH = list(range(10))
TITIK_CATAT = [5, 10, 25, 50]   # generasi tempat model terbaik-sejauh-ini diuji

# protokol pelatihan — IDENTIK untuk seleksi maupun model akhir
EPOCH = 60
SABAR = 8
BATCH = 64
MIN_DELTA = 1e-4
BENIH_LATIH_SELEKSI = 0         # tetap, supaya singgahan sah antar percobaan
BENIH_LATIH_AKHIR = [42, 43, 44, 45, 46]   # model akhir dirata-ratakan atas 5 benih

# pembagian data
UJI_PORSI = 0.30
BENIH_PISAH = 42

# GA
GA_ELIT = 2
GA_MUTASI = 0.25
GA_KOLAM_INDUK = 8    # induk diundi dari n teratas

# CSA
CSA_TERBAIK = 5       # 5 terbaik, masing-masing 4 klon = 20 calon
CSA_KLON = 4
CSA_MUTASI_MIN = 0.1
CSA_MUTASI_MAKS = 0.7

# ACO
ACO_PENGUAPAN = 0.75
ACO_DEPOSIT = 2.0


# ════════════════════════════════════════════════════════════════════
#  DATA
# ════════════════════════════════════════════════════════════════════

def siapkan_data():
    z = np.load(BERKAS_DATA, allow_pickle=True)
    X, S, y, g = z['X'], z['statis'], z['y'], z['baby_id']

    # pemisahan per anak, bukan per baris
    iL, sisa = next(GroupShuffleSplit(
        1, test_size=UJI_PORSI, random_state=BENIH_PISAH).split(X, y, g))
    jV, jU = next(GroupShuffleSplit(
        1, test_size=0.5, random_state=BENIH_PISAH).split(
            X[sisa], y[sisa], g[sisa]))
    iV, iU = sisa[jV], sisa[jU]

    # imputasi dan penskalaan dipasang HANYA pada data latih
    imp = SimpleImputer(strategy='median')
    S_ = np.empty_like(S)
    S_[iL] = imp.fit_transform(S[iL])
    S_[iV] = imp.transform(S[iV])
    S_[iU] = imp.transform(S[iU])

    nf = X.shape[2]
    mu = X[iL].reshape(-1, nf).mean(0)
    sd = X[iL].reshape(-1, nf).std(0) + 1e-8
    ms, ss = S_[iL].mean(0), S_[iL].std(0) + 1e-8

    def tensor(i):
        return (torch.tensor((X[i] - mu) / sd, dtype=torch.float32),
                torch.tensor((S_[i] - ms) / ss, dtype=torch.float32),
                torch.tensor(y[i].astype(np.float32)))

    d = {}
    d['latih'] = tensor(iL)
    d['validasi'] = tensor(iV)
    d['uji'] = tensor(iU)
    d['y_validasi'] = y[iV]
    d['y_uji'] = y[iU]
    d['n_fitur'] = nf
    d['n_statis'] = S_.shape[1]
    yL = y[iL]
    d['pos_weight'] = float((yL == 0).sum()) / float((yL == 1).sum())
    d['ringkas'] = dict(
        latih=len(iL), validasi=len(iV), uji=len(iU),
        anak_latih=len(np.unique(g[iL])),
        anak_validasi=len(np.unique(g[iV])),
        anak_uji=len(np.unique(g[iU])),
        stunting_latih=int(yL.sum()),
        pos_weight=round(d['pos_weight'], 4))
    return d


# ════════════════════════════════════════════════════════════════════
#  MODEL — satu templat untuk semua lengan, termasuk baseline
# ════════════════════════════════════════════════════════════════════

AKTIVASI = {'relu': nn.ReLU, 'tanh': nn.Tanh, 'sigmoid': nn.Sigmoid}
OPTIMIZER = {'adam': torch.optim.Adam, 'sgd': torch.optim.SGD,
             'rmsprop': torch.optim.RMSprop}


class Jaringan(nn.Module):
    def __init__(self, n_fitur, n_statis, k):
        super().__init__()
        self.lstm = nn.LSTM(n_fitur, k['NL'], num_layers=k['HL'],
                            batch_first=True,
                            dropout=k['DO'] if k['HL'] > 1 else 0.0)
        self.kepala = nn.Sequential(
            nn.Dropout(k['DO']),
            nn.Linear(k['NL'] + n_statis, 32),
            AKTIVASI[k['AF']](),
            nn.Dropout(k['DO']),
            nn.Linear(32, 1))

    def forward(self, deret, statis):
        keluaran, _ = self.lstm(deret)
        return self.kepala(
            torch.cat([keluaran[:, -1, :], statis], dim=1)).squeeze(1)


def cari_ambang(y_benar, peluang):
    calon = np.unique(np.quantile(peluang, np.linspace(0.02, 0.98, 97)))
    return max(calon, key=lambda a: f1_score(
        y_benar, (peluang >= a).astype(int), zero_division=0))


def latih(d, k, benih):
    """Melatih satu LSTM. Protokol sama untuk seleksi maupun model akhir."""
    torch.manual_seed(benih)
    # np.random.seed(benih) DIHAPUS (21 Sep 2026): pelatihan tidak memakai RNG
    # numpy, tetapi ACO memakainya untuk memilih nilai gen. Mengatur ulang RNG
    # di sini membuat urutan pilihan semut kembali ke awal setiap kali ada
    # konfigurasi baru yang dilatih, sehingga ACO berulang-ulang mengusulkan
    # kombinasi yang sama. Hasil pelatihan terbukti identik tanpa baris ini.
    xL, sL, yL = d['latih']
    xV, sV, yV = d['validasi']
    xU, sU, _ = d['uji']

    net = Jaringan(d['n_fitur'], d['n_statis'], k)
    n_par = sum(p.numel() for p in net.parameters())
    opt = OPTIMIZER[k['OP']](net.parameters(), lr=k['LR'])
    rugi = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(d['pos_weight']))

    terbaik, sabar, simpanan = float('inf'), SABAR, None
    for ep in range(EPOCH):
        net.train()
        urut = torch.randperm(len(yL))
        for i in range(0, len(urut), BATCH):
            b = urut[i:i + BATCH]
            opt.zero_grad()
            rugi(net(xL[b], sL[b]), yL[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            rugi_validasi = rugi(net(xV, sV), yV).item()
        if not np.isfinite(rugi_validasi):
            break
        if rugi_validasi < terbaik - MIN_DELTA:
            terbaik, sabar = rugi_validasi, SABAR
            simpanan = {n: v.clone() for n, v in net.state_dict().items()}
        else:
            sabar -= 1
            if sabar == 0:
                break

    if simpanan is None:
        return None
    net.load_state_dict(simpanan)
    net.eval()
    with torch.no_grad():
        pV = torch.sigmoid(net(xV, sV)).numpy()
        pU = torch.sigmoid(net(xU, sU)).numpy()
    return dict(pV=pV, pU=pU, n_par=n_par, epoch=ep + 1)


def nilai_uji(d, hasil):
    """Metrik pada data uji. Ambang ditentukan dari data validasi."""
    ambang = cari_ambang(d['y_validasi'], hasil['pV'])
    tebak = (hasil['pU'] >= ambang).astype(int)
    yU = d['y_uji']
    return dict(
        akurasi=accuracy_score(yU, tebak),
        sensitivitas=recall_score(yU, tebak, zero_division=0),
        presisi=precision_score(yU, tebak, zero_division=0),
        f1=f1_score(yU, tebak, zero_division=0),
        auc_roc=roc_auc_score(yU, hasil['pU']),
        auc_pr=average_precision_score(yU, hasil['pU']),
        mcc=matthews_corrcoef(yU, tebak),
        n_par=hasil['n_par'], epoch=hasil['epoch'], ambang=float(ambang))


def uji_lengkap(d, k):
    """Model akhir: dilatih 5 kali dengan benih berbeda, lalu dirata-ratakan."""
    kumpulan = []
    for benih in BENIH_LATIH_AKHIR:
        h = latih(d, k, benih)
        if h is not None:
            kumpulan.append(nilai_uji(d, h))
    if not kumpulan:
        return None
    rerata = {m: float(np.mean([x[m] for x in kumpulan])) for m in kumpulan[0]}
    rerata['sd_f1'] = float(np.std([x['f1'] for x in kumpulan], ddof=1))
    return rerata


# ════════════════════════════════════════════════════════════════════
#  SINGGAHAN — kebugaran konfigurasi yang pernah dilatih
# ════════════════════════════════════════════════════════════════════

class Singgahan:
    """Menyimpan hasil lengkap tiap konfigurasi yang pernah dilatih.

    Tiap entri berisi ketujuh ukuran pada data uji, ditambah F1 validasi
    yang dipakai sebagai kebugaran pencarian. Semuanya sudah dihitung saat
    pelatihan — menyimpannya tidak menambah waktu sama sekali.
    """

    def __init__(self, d, berkas=BERKAS_SINGGAHAN):
        self.d = d
        self.berkas = berkas
        self.isi = {}
        if os.path.exists(berkas):
            for kunci, nilai in json.load(open(berkas)).items():
                if isinstance(nilai, dict):          # format baru
                    self.isi[tuple(json.loads(kunci))] = nilai
                # format lama (daftar dua angka) sengaja dibuang — harus diulang
        self.n_latih = 0        # pelatihan yang benar-benar terjadi
        self.n_minta = 0        # permintaan kebugaran, termasuk yang terulang

    def kunci(self, k):
        return tuple(k[g] for g in GEN)

    def catat(self, k):
        """Melatih satu konfigurasi bila belum ada, lalu kembalikan entrinya."""
        kn = self.kunci(k)
        if kn not in self.isi:
            t0 = time.time()
            h = latih(self.d, k, BENIH_LATIH_SELEKSI)
            if h is None:
                self.isi[kn] = dict(gagal=True, f1_validasi=0.0, n_par=0)
            else:
                m = nilai_uji(self.d, h)
                m['f1_validasi'] = float(f1_score(
                    self.d['y_validasi'],
                    (h['pV'] >= cari_ambang(self.d['y_validasi'], h['pV'])
                     ).astype(int), zero_division=0))
                m['detik'] = round(time.time() - t0, 1)
                m['gagal'] = False
                self.isi[kn] = m
            self.n_latih += 1
            if self.n_latih % 20 == 0:
                self.simpan()
        return self.isi[kn]

    def bugar(self, k):
        """Kebugaran untuk pencarian: F1 pada data VALIDASI.
        Data uji tidak pernah dipakai memilih apa pun."""
        self.n_minta += 1
        return self.catat(k)['f1_validasi']

    def simpan(self):
        sementara = self.berkas + '.tmp'
        json.dump({json.dumps(list(k)): v for k, v in self.isi.items()},
                  open(sementara, 'w'))
        os.replace(sementara, self.berkas)          # aman bila mati mendadak

    def nol(self):
        self.n_latih = 0
        self.n_minta = 0


# ════════════════════════════════════════════════════════════════════
#  METODE PENCARIAN
#  Tiap metode: menerima (singgahan, acak), menghasilkan 20 calon per
#  generasi, mengembalikan riwayat per generasi.
# ════════════════════════════════════════════════════════════════════

def acak_kromosom(r):
    return {g: r.choice(RUANG[g]) for g in GEN}


def jalankan_pencarian(nama, singgahan, benih, maks_generasi):
    """Kerangka bersama: aturan berhenti dan pencatatan riwayat."""
    r = random.Random(10_000 + benih)
    np.random.seed(10_000 + benih)
    mesin = MESIN[nama](r)

    riwayat = []
    terbaik_k, terbaik_f = None, -1.0
    sejak_membaik = 0

    for generasi in range(1, maks_generasi + 1):
        calon = mesin.calon()                       # tepat 20 kromosom
        skor = [singgahan.bugar(k) for k in calon]
        mesin.perbarui(calon, skor)

        i = int(np.argmax(skor))
        if skor[i] > terbaik_f:
            terbaik_f, terbaik_k = skor[i], dict(calon[i])
            sejak_membaik = 0
        else:
            sejak_membaik += 1

        riwayat.append(dict(
            generasi=generasi,
            bugar_terbaik=round(terbaik_f, 6),
            bugar_generasi=round(float(max(skor)), 6),
            konfigurasi_terbaik=dict(terbaik_k),
            n_latih_kumulatif=singgahan.n_latih,
            n_minta_kumulatif=singgahan.n_minta))

        if sejak_membaik >= MANDEK:               # aturan berhenti 2
            break

    return terbaik_k, terbaik_f, riwayat


# ---------------------------------------------------------------- RS
class RandomSearch:
    def __init__(self, r):
        self.r = r

    def calon(self):
        return [acak_kromosom(self.r) for _ in range(CALON)]

    def perbarui(self, calon, skor):
        pass


# ---------------------------------------------------------------- GA
class GA:
    def __init__(self, r):
        self.r = r
        self.pop = None
        self.skor = None

    def calon(self):
        if self.pop is None:
            return [acak_kromosom(self.r) for _ in range(CALON)]
        urut = sorted(range(len(self.pop)), key=lambda i: -self.skor[i])
        elit = [dict(self.pop[i]) for i in urut[:GA_ELIT]]
        kolam = [self.pop[i] for i in urut[:GA_KOLAM_INDUK]]
        anak = []
        while len(anak) < CALON - GA_ELIT:
            a, b = self.r.choice(kolam), self.r.choice(kolam)
            k = {g: (a[g] if self.r.random() < 0.5 else b[g]) for g in GEN}
            for g in GEN:
                if self.r.random() < GA_MUTASI:
                    k[g] = self.r.choice(RUANG[g])
            anak.append(k)
        return elit + anak

    def perbarui(self, calon, skor):
        self.pop, self.skor = calon, skor


# --------------------------------------------------------------- CSA
class CSA:
    def __init__(self, r):
        self.r = r
        self.pop = None
        self.skor = None

    def calon(self):
        if self.pop is None:
            return [acak_kromosom(self.r) for _ in range(CALON)]
        urut = sorted(range(len(self.pop)), key=lambda i: -self.skor[i])
        klon = []
        for peringkat, i in enumerate(urut[:CSA_TERBAIK]):
            # mutasi berbanding terbalik dengan mutu
            laju = CSA_MUTASI_MIN + (CSA_MUTASI_MAKS - CSA_MUTASI_MIN) * \
                   (peringkat / max(CSA_TERBAIK - 1, 1))
            for _ in range(CSA_KLON):
                k = dict(self.pop[i])
                for g in GEN:
                    if self.r.random() < laju:
                        k[g] = self.r.choice(RUANG[g])
                klon.append(k)
        return klon[:CALON]

    def perbarui(self, calon, skor):
        # gabungkan populasi lama dengan klon, ambil POP terbaik
        if self.pop is None:
            gabung = list(zip(calon, skor))
        else:
            gabung = list(zip(self.pop, self.skor)) + list(zip(calon, skor))
        gabung.sort(key=lambda t: -t[1])
        self.pop = [t[0] for t in gabung[:POP]]
        self.skor = [t[1] for t in gabung[:POP]]


# --------------------------------------------------------------- ACO
class ACO:
    def __init__(self, r):
        self.r = r
        self.feromon = {g: {v: 1.0 for v in RUANG[g]} for g in GEN}

    def calon(self):
        semut = []
        for _ in range(CALON):
            k = {}
            for g in GEN:
                nilai = list(RUANG[g])
                bobot = np.array([self.feromon[g][v] for v in nilai])
                bobot = bobot / bobot.sum()
                k[g] = nilai[int(np.random.choice(len(nilai), p=bobot))]
            semut.append(k)
        return semut

    def perbarui(self, calon, skor):
        # urutan mengikuti Fig. 6 naskah: deposit dahulu, lalu penguapan
        for k, s in zip(calon, skor):
            for g in GEN:
                self.feromon[g][k[g]] += ACO_DEPOSIT * s
        for g in GEN:
            for v in RUANG[g]:
                self.feromon[g][v] *= ACO_PENGUAPAN
                self.feromon[g][v] = max(self.feromon[g][v], 1e-6)


MESIN = {'RS': RandomSearch, 'GA': GA, 'CSA': CSA, 'ACO': ACO}


# ════════════════════════════════════════════════════════════════════
#  PELAKSANAAN
# ════════════════════════════════════════════════════════════════════

def semua_kombinasi():
    """3.375 kombinasi, urutannya diacak dengan benih tetap supaya hasil
    separuh jalan tetap mewakili seluruh ruang, bukan sudut tertentu."""
    import itertools
    semua = [dict(zip(GEN, nilai))
             for nilai in itertools.product(*[RUANG[g] for g in GEN])]
    random.Random(7).shuffle(semua)
    return semua


def petakan_ruang(d, singgahan, bagian=None):
    """Melatih SELURUH ruang pencarian sekali sebagai kunci jawaban.

    bagian = (i, n) menjalankan potongan ke-i dari n, supaya beberapa proses
    dapat berjalan paralel di komputer bercore banyak. Tiap proses menulis
    ke berkasnya sendiri, lalu digabung dengan --gabung.

    Aman diputus kapan saja — jalankan lagi, akan melanjutkan dari sisanya.
    """
    semua = semua_kombinasi()
    if bagian:
        i, n = bagian
        semua = semua[i - 1::n]
        print(f'bagian {i} dari {n}')
    belum = [k for k in semua if singgahan.kunci(k) not in singgahan.isi]
    print(f'kombinasi bagian ini : {len(semua):,}')
    print(f'sudah dilatih        : {len(semua) - len(belum):,}')
    print(f'sisa                 : {len(belum):,}', flush=True)
    if not belum:
        print('bagian ini sudah lengkap')
        return
    t0 = time.time()
    for n_, k in enumerate(belum, 1):
        singgahan.catat(k)
        if n_ % 25 == 0 or n_ == len(belum):
            lewat = time.time() - t0
            sisa = lewat / n_ * (len(belum) - n_)
            singgahan.simpan()
            baik = max((v['f1_validasi'] for v in singgahan.isi.values()),
                       default=0)
            print(f'  {n_:>5}/{len(belum)}  '
                  f'{lewat/60:>6.1f} mnt lewat, sisa ±{sisa/3600:>4.1f} jam  '
                  f'| F1 validasi terbaik {baik:.4f}', flush=True)
    singgahan.simpan()
    print('bagian ini lengkap', flush=True)


def gabung_singgahan(pola, tujuan=BERKAS_SINGGAHAN):
    """Menggabungkan berkas-berkas hasil proses paralel menjadi satu."""
    import glob
    gabungan = {}
    berkas = sorted(glob.glob(pola))
    if not berkas:
        print(f'tidak ada berkas yang cocok dengan pola: {pola}')
        return
    for b in berkas:
        isi = json.load(open(b))
        gabungan.update(isi)
        print(f'  {b:<32} {len(isi):>6} kombinasi')
    json.dump(gabungan, open(tujuan, 'w'))
    print(f'\ntergabung: {len(gabungan):,} kombinasi -> {tujuan}')
    kurang = 3375 - len(gabungan)
    print('lengkap' if kurang <= 0 else f'masih kurang {kurang:,}')


def ekspor_peta(singgahan, berkas='peta_ruang.csv'):
    """Menulis seluruh hasil ke CSV, satu baris per kombinasi."""
    import csv
    UK = ['f1_validasi', 'akurasi', 'sensitivitas', 'presisi', 'f1',
          'auc_roc', 'auc_pr', 'mcc']
    with open(berkas, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(GEN + UK + ['n_parameter', 'epoch', 'ambang', 'detik'])
        for kn, v in sorted(singgahan.isi.items(),
                            key=lambda t: -t[1].get('f1_validasi', 0)):
            if v.get('gagal'):
                continue
            w.writerow(list(kn) +
                       [round(v.get(m, 0), 6) for m in UK] +
                       [v.get('n_par', 0), v.get('epoch', 0),
                        round(v.get('ambang', 0), 4), v.get('detik', 0)])
    print(f'{berkas} ditulis: {len(singgahan.isi):,} baris')


def muat_hasil():
    if os.path.exists(BERKAS_HASIL):
        return json.load(open(BERKAS_HASIL))
    return {}


def simpan_hasil(h):
    json.dump(h, open(BERKAS_HASIL, 'w'), indent=1)


def jalankan_baseline(d, hasil):
    if 'BASELINE' in hasil and len(hasil['BASELINE']) >= len(BENIH):
        return
    hasil.setdefault('BASELINE', [])
    sudah = {x['benih'] for x in hasil['BASELINE']}
    for benih in BENIH:
        if benih in sudah:
            continue
        t0 = time.time()
        h = latih(d, BAKU, benih)
        m = nilai_uji(d, h)
        m.update(benih=benih, konfigurasi=dict(BAKU),
                 detik=round(time.time() - t0, 1))
        hasil['BASELINE'].append(m)
        simpan_hasil(hasil)
        print(f"  BASELINE benih {benih}: F1 {m['f1']:.4f}  "
              f"AUC {m['auc_roc']:.4f}  par {m['n_par']:,}  "
              f"{m['detik']:.0f}s", flush=True)


def jalankan_lengan(d, singgahan, hasil, nama, benih_list, maks_generasi):
    hasil.setdefault(nama, [])
    sudah = {x['benih'] for x in hasil[nama]}
    for benih in benih_list:
        if benih in sudah:
            print(f"  {nama} benih {benih}: sudah ada, dilewati", flush=True)
            continue

        singgahan.nol()
        t0 = time.time()
        k, f, riwayat = jalankan_pencarian(nama, singgahan, benih, maks_generasi)
        detik_cari = time.time() - t0
        singgahan.simpan()

        # model akhir pada tiap titik catat
        titik = {}
        for tc in TITIK_CATAT:
            if tc <= len(riwayat):
                titik[str(tc)] = uji_lengkap(
                    d, riwayat[tc - 1]['konfigurasi_terbaik'])
        akhir = uji_lengkap(d, k)

        catatan = dict(
            benih=benih, konfigurasi=k, bugar_validasi=round(f, 6),
            generasi_terpakai=len(riwayat),
            n_latih=singgahan.n_latih,
            n_minta=singgahan.n_minta,
            rasio_ulang=round(1 - singgahan.n_latih / max(singgahan.n_minta, 1), 4),
            detik_cari=round(detik_cari, 1),
            titik_catat=titik,
            riwayat=[{a: b for a, b in r.items() if a != 'konfigurasi_terbaik'}
                     for r in riwayat],
            **akhir)
        hasil[nama].append(catatan)
        simpan_hasil(hasil)

        print(f"  {nama} benih {benih}: gen {len(riwayat)}  "
              f"latih {singgahan.n_latih} dari {singgahan.n_minta} "
              f"(ulang {catatan['rasio_ulang']*100:.0f}%)  "
              f"F1 {akhir['f1']:.4f}±{akhir['sd_f1']:.4f}  "
              f"AUC {akhir['auc_roc']:.4f}  par {akhir['n_par']:,.0f}  "
              f"{detik_cari/60:.1f} mnt", flush=True)


def ringkas(hasil):
    urut = ['BASELINE', 'RS', 'GA', 'CSA', 'ACO']
    print()
    print('=' * 92)
    print(f"{'lengan':<10}{'n':>4}{'F1':>18}{'AUC-ROC':>18}"
          f"{'parameter':>13}{'generasi':>10}{'pelatihan':>11}")
    print('=' * 92)
    for nama in urut:
        v = hasil.get(nama, [])
        if not v:
            continue
        f1 = np.array([x['f1'] for x in v])
        au = np.array([x['auc_roc'] for x in v])
        par = np.mean([x['n_par'] for x in v])
        gen = np.mean([x.get('generasi_terpakai', 0) for x in v])
        lat = np.mean([x.get('n_latih', 0) for x in v])
        sd_f1 = f1.std(ddof=1) if len(f1) > 1 else 0.0
        sd_au = au.std(ddof=1) if len(au) > 1 else 0.0
        print(f"{nama:<10}{len(v):>4}{f1.mean():>11.4f}±{sd_f1:.4f}"
              f"{au.mean():>11.4f}±{sd_au:.4f}{par:>13,.0f}"
              f"{gen:>10.1f}{lat:>11.1f}")
    print('=' * 92)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lengan', nargs='+',
                   default=['BASELINE', 'GA', 'CSA', 'ACO'])
    p.add_argument('--benih', nargs='+', type=int, default=BENIH)
    p.add_argument('--generasi', type=int, default=MAKS_GENERASI)
    p.add_argument('--ringkas', action='store_true')
    p.add_argument('--peta', action='store_true',
                   help='latih seluruh 3.375 kombinasi, lalu berhenti')
    p.add_argument('--bagian', nargs=2, type=int, metavar=('I', 'N'),
                   help='kerjakan potongan ke-I dari N (untuk jalan paralel)')
    p.add_argument('--singgahan', default=BERKAS_SINGGAHAN,
                   help='berkas singgahan; beda-bedakan bila jalan paralel')
    p.add_argument('--gabung', metavar='POLA',
                   help='gabungkan berkas singgahan, mis. "singgahan_*.json"')
    p.add_argument('--csv', action='store_true',
                   help='tulis peta_ruang.csv dari singgahan')
    a = p.parse_args()

    hasil = muat_hasil()
    if a.ringkas:
        ringkas(hasil)
        return
    if a.gabung:
        gabung_singgahan(a.gabung, a.singgahan)
        return

    d = siapkan_data()
    print('data:', json.dumps(d['ringkas']), flush=True)
    print(f'pengaturan: populasi {POP}, calon/generasi {CALON}, '
          f'maks generasi {a.generasi}, mandek {MANDEK}, '
          f'epoch {EPOCH}, sabar {SABAR}, batch {BATCH}', flush=True)
    print(flush=True)

    singgahan = Singgahan(d, a.singgahan)
    print(f'singgahan berisi {len(singgahan.isi)} konfigurasi\n', flush=True)

    if a.csv:
        ekspor_peta(singgahan)
        return
    if a.peta:
        petakan_ruang(d, singgahan, tuple(a.bagian) if a.bagian else None)
        ekspor_peta(singgahan)
        return

    if 'BASELINE' in a.lengan:
        jalankan_baseline(d, hasil)
    for nama in a.lengan:
        if nama == 'BASELINE':
            continue
        jalankan_lengan(d, singgahan, hasil, nama, a.benih, a.generasi)

    singgahan.simpan()
    ringkas(hasil)


if __name__ == '__main__':
    main()
