"""832 sınama serisindeki Top-1 karşılaştırmalarına Holm düzeltmesi (rapor Bölüm 5.4.8).

Yeni ölçüm yapmaz; h13 ve h17'de kaydedilmiş puanları kullanır. Düzeltme, sonuçlar görüldükten sonra eklenmiştir.

    python scripts/h18_holm.py hazirla     (önerilen modelin kare puanları ve seri başına isabet; veri kümesi gerekir)
    python scripts/h18_holm.py olc --out <txt>     (yalnızca depodaki h18_isabet.csv dosyasını kullanır)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
CIKTI = Path(__file__).resolve().parent.parent / "sonuclar" / "hafta16"
PUAN, ISABET = CIKTI / "h18_onerilen_model.csv", CIKTI / "h18_isabet.csv"
GEN, PRO = "genişletilmiş model", "prototip"


def yaz(yol, satirlar):
    with open(yol, "x", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(satirlar)


def hazirla(a):
    import h13_seri_sinama as h
    import h17_derin_kiyas as d
    guc = h.guclu([h.tm.load("egitim"), h.tm.load("dogrulama")])
    model = json.loads(h.AGIRLIK.read_text(encoding="utf-8"))
    P = {s: h.puanlar(v, model, guc) for s, v in h.oku(h.CACHE).items()}
    oz = list(P[min(P)])
    yaz(PUAN, [["seri", "kare", *oz]] + [[s, k, *(f"{P[s][n][k]:.6g}" for n in oz)] for s in sorted(P) for k in sorted(P[s][oz[0]])])
    h.rakip_ekle(P, {ad: h.CIKTI / f"h13_{f}.csv" for ad, f in h.RAKIP.items()})
    h.rakip_ekle(P, {ad: d.dosya(m) for m, ad in d.MODEL.items()})
    H = h.birinciler(P)
    ad = list(P[min(P)])
    yaz(ISABET, [["seri", *ad]] + [[s, *(f"{h.isabet(P[s][n], H[s][0], 1):.6g}" for n in ad)] for s in sorted(H)])


def p_degeri(x, g, tekrar=100):
    """İki yönlü p: önyükleme ve işaret değiştirme (her biri tekrar × 1.000 yineleme)."""
    n, alt, ust, uc = len(x), 0, 0, 0
    for _ in range(tekrar):
        m = x[g.integers(n, size=(1000, n))].mean(1)
        alt, ust = alt + (m <= 0).sum(), ust + (m >= 0).sum()
        uc += (np.abs((g.integers(0, 2, size=(1000, n)) * 2 - 1) @ x / n) >= abs(x.mean()) - 1e-12).sum()
    t = tekrar * 1000 + 1
    return min(1, 2 * (min(alt, ust) + 1) / t), (uc + 1) / t


def holm(p):
    sonuc, en = {}, 0
    for i, k in enumerate(sorted(p, key=p.get)):
        en = max(en, min(1, (len(p) - i) * p[k]))
        sonuc[k] = en
    return sonuc


def olc(a):
    with open(ISABET, encoding="utf-8") as f:
        S = list(csv.DictReader(f))
    T = {n: np.array([float(r[n]) for r in S]) for n in S[0] if n != "seri"}
    B, g = [n for n in T if n not in (GEN, PRO)], np.random.default_rng(2027)
    L = [f"{len(S)} seri; her modelin {len(B)} karşılaştırması ayrı bir aile; iki yönlü p, 100.000 yineleme"]
    for A in (GEN, PRO):
        p = {b: p_degeri(T[A] - T[b], g) for b in B}
        H = [holm({b: v[i] for b, v in p.items()}) for i in (0, 1)]
        L += ["", f"{A} (Top-1 {100 * T[A].mean():.1f})"]
        for b in B:
            L.append(f"  {b:<24}fark {100 * (T[A] - T[b]).mean():+.2f}  önyükleme p {p[b][0]:.4f}, Holm {H[0][b]:.3f}"
                     f"  işaret değiştirme p {p[b][1]:.4f}, Holm {H[1][b]:.3f}  "
                     + ("anlamlı" if max(H[0][b], H[1][b]) < .05 else "gösterilemedi"))
    with open(a.out, "x", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["hazirla", "olc"])
    ap.add_argument("--out", default=str(CIKTI / "h18_holm.txt"))
    a = ap.parse_args()
    {"hazirla": hazirla, "olc": olc}[a.cmd](a)
