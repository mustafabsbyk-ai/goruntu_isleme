"""Sınama bölümlerinde geliştirme serilerine çok benzeyen kareler (rapor Bölüm 6.2).

Kareler 512 bitlik yön özetiyle (dHash) karşılaştırılır; yalnızca görüntüler okunur, model ve tercihler kullanılmaz.
Küçük uzaklık benzerlik belirtisidir, aynı çekimden gelen bütün serileri saptamaz.

    python scripts/h12_benzer_seri.py --out sonuclar/hafta12/h12_benzer_seri.txt
"""
import argparse
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import h7_tercih_modeli as tm  # noqa: E402
from bestframe import datasets  # noqa: E402

KOK = Path(__file__).resolve().parent.parent


def main(yaz):
    base=tm.h.PT.parent
    B={}
    for ad in ('egitim','dogrulama'): 
        for s in tm.load(ad)[0]: B[s]='geliştirme'
    for ad,f in (('sinama2','sonuclar/hafta7/h7_bagimsiz_seriler.txt'),('sinama3','sonuclar/hafta9/h9_seriler.txt')):
        for s in re.findall(r'(?m)^(\d{6})-',(KOK / f).read_text(encoding='utf-8')):
            B.setdefault(int(s),ad)
    P={}
    for d in base.iterdir():
        if d.is_dir():
            try:
                for s,v in datasets.triage_series(d).items(): P.setdefault(s,v)
            except Exception as e: yaz(d.name,e)
    def H(t):
        s,p=t; g=cv2.imread(str(p),cv2.IMREAD_REDUCED_GRAYSCALE_4)
        if g is None: return None
        a=cv2.resize(g,(17,16),interpolation=cv2.INTER_AREA).astype(int); b=cv2.resize(g,(16,17),interpolation=cv2.INTER_AREA).astype(int)
        return s,np.packbits(np.r_[(a[:,1:]>a[:,:-1]).ravel(),(b[1:]>b[:-1]).ravel()])
    J=[(s,p) for s,v in P.items() if s in B for p in v.values()]
    with ThreadPoolExecutor(6) as e: Q=[r for r in e.map(H,J) if r]
    S=np.array([q[0] for q in Q]); X=np.array([np.unpackbits(q[1]) for q in Q]).astype(np.float32)
    G=np.array([B[s] for s in S]); yaz({g:(len(set(S[G==g])),int((G==g).sum())) for g in set(G)})
    def uz(a,b): return (a.sum(1)[:,None]+b.sum(1)[None]-2*a@b.T)
    ic=[uz(X[S==s],X[S==s])[np.triu_indices((S==s).sum(),1)].min() for s in np.random.default_rng(0).choice(np.unique(S),400,replace=False) if (S==s).sum()>1]
    yaz('aynı seri içi en küçük uzaklık: %25/ortanca/%75',np.percentile(ic,[25,50,75]))
    for a in ('sinama2','sinama3'):
        d=uz(X[G==a],X[G=='geliştirme']); m=d.min(1)
        for e in (20,40,60,80,100): yaz(a,'eşik',e,'kare',int((m<=e).sum()),'seri',len(set(S[G==a][m<=e])))
        for i in np.argsort(m)[:10]: yaz('   ',S[G==a][i],S[G=='geliştirme'][d[i].argmin()],int(m[i]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    if out.exists():
        sys.exit(f"{out} zaten var")
    np.set_printoptions(legacy="1.25")  # np.float64(...) yerine yalın sayı
    L = []

    def yaz(*a):
        L.append(" ".join(str(x) for x in a))
        print(L[-1], flush=True)
    main(yaz)
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
