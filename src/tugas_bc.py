import json, sys, runner, optimasi as o
konf=[json.loads(k) for k in json.load(open('konfigurasi_a.json'))]
GRIDK=dict(HL=1,NL=64,AF='tanh',DO=0.5,OP='adam',LR=0.00075)
B=[dict(split=42,k=k,benih=b,varian=v) for v in ['tanpa_statis','statis_terbatas','tanpa_deret'] for k in [o.BAKU,GRIDK] for b in range(10)]
C=[dict(split=s,k=k,benih=b,varian='penuh') for s in [1,2,3,4,5] for k in konf for b in range(3)]
if __name__=='__main__':
    nama=sys.argv[1]; runner.jalankan(nama, B if nama=='B_ablasi' else C, batas=int(sys.argv[2]))
