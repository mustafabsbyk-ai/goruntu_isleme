"""Bölümler arası benzerliğin olası etkisi (rapor Bölüm 6.2). Yalnızca eğitim ve doğrulama serileri kullanılır.

Rastgele katlı 10 katlı çapraz doğrulama, komşu seri numaralarını aynı katta tutan düzenle karşılaştırılır.
Ölçüt kümesi yeniden seçilmez; her katta ölçekler ve ağırlıklar yeniden öğrenilir.

    python scripts/h12_album_etkisi.py --out sonuclar/hafta12/h12_album_etkisi.txt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import h7_tercih_modeli as tm  # noqa: E402


def main(yaz):
    a,pa=tm.load('egitim'); b,pb=tm.load('dogrulama'); C={**a,**b}; P=pa+pb; sid=np.array([p[0] for p in P]); ids=np.array(sorted(C))
    raw=np.array([float(np.asarray(C[s]['raw'],float)[i])-float(np.asarray(C[s]['raw'],float)[j]) for s,i,j,*_ in P]); y=np.array([p[3] for p in P])
    def cv(F):
        m=np.zeros(len(P))
        for k in range(10):
            te=set(F[k].tolist()); tr={s:v for s,v in C.items() if s not in te}
            w,sc=tm.fit(tr,[p for p in P if p[0] not in te],100); q=np.array([s in te for s in sid])
            m[q]=tm.design(C,[p for p in P if p[0] in te],sc)[0]@w
        return m
    blok=cv(np.array_split(ids,10)); rs=[cv(np.array_split(np.random.default_rng(t).permutation(ids),10)) for t in range(5)]
    for ag in (0.,.7):
        yaz('uyum',ag,'| komşu bloklar',tm.compare(blok,raw,y,sid,ag)); 
        yaz('   rastgele katlar (5 tohum)',[round(float(tm.compare(r,raw,y,sid,ag)[0])*100,2) for r in rs]); yaz('   blok−rastgele',tm.compare(blok,rs[0],y,sid,ag))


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
