"""Açık kaynak yazılımlara farkın ayrıştırılması: ölçütler, öğrenme ve ek ölçütler.

Plan, ölçümden önce sonuclar/hafta16/h16_plan_a.txt dosyasına yazılmıştır. Hiçbir ağırlık, eşik ya da kural değiştirilmez.

    python scripts/h16_ogrenme_payi.py --out sonuclar/hafta16/h16_ogrenme_payi.txt
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h13_seri_sinama as h13  # noqa: E402
import h7_tercih_modeli as tm  # noqa: E402
from bestframe import datasets, ranking  # noqa: E402

KOK = h13.KOK
EGT, ILK, GEN = "eğitilmemiş model", "ilk öğrenilmiş model", "genişletilmiş model"
PAY = [("ölçütler ve elle verilen ağırlıklar", EGT, None), ("öğrenme (aynı on ölçüt)", ILK, EGT),
       ("ek ölçütler", GEN, ILK), ("toplam", GEN, None)]


def puan(X, model):
    return ranking.series_scores(X, model)[0]


def fark(a, b):
    lo, hi = h13.ga(a - b)
    return f"{100 * (a - b).mean():+.1f} [{lo:+.1f}, {hi:+.1f}]"


def top(P, H, k):
    Q = sorted(H)
    return {ad: np.array([h13.isabet(P[s][ad], H[s], k) for s in Q], float) for ad in P[Q[0]]}


def tablo(L, baslik, P, H, cift=None):
    T, T2 = top(P, H, 1), top(P, H, 2)
    L += ["", f"{baslik}: {len(H)} seri"]
    for ad in T:
        lo, hi = h13.ga(T[ad])
        L.append(f"  {ad:<24}Top-1 {100 * T[ad].mean():.1f} [{lo:.1f}, {hi:.1f}]   Top-2 {100 * T2[ad].mean():.1f}"
                 + (f"   uyum≥%70 {100 * cift[0][ad]:.1f}" if cift else ""))
    for r in h13.RAKIP:
        L.append(f"  {r} ile farkın ayrıştırılması (Top-1" + ("; uyum≥%70" if cift else "") + ")")
        for ad, a, b in PAY:
            L.append(f"    {ad:<38}{fark(T[a], T[b or r])}" + (f"; {cift[1](a, b or r)}" if cift else ""))


def dogrulama(L):
    tr, va = tm.load("egitim"), tm.load("dogrulama")
    w, sc = tm.fit(*tr, 100)
    w0, sc0 = tm.base_fit(*tr)
    M = {EGT: ranking.default_model(), GEN: tm.model_dict(w, sc),
         ILK: {"features": ranking.NAMES, "weights": list(w0), "scales": list(sc0), "trained": True}}
    C, cf = va
    P = {s: {ad: dict(zip(v["idx"], puan(v["X"], M[ad]))) for ad in (EGT, ILK, GEN)} for s, v in C.items()}
    for ad, d in h13.RAKIP.items():
        S = h13.oku(KOK / "sonuclar" / "hafta11" / f"h11_{d}.csv")
        for s in P:
            P[s][ad] = {k: float(r["puan"]) for k, r in S[s].items()}
    sira = {}
    for s, i, j, _, ra, rb in cf:
        sira.setdefault(s, {}).update({C[s]["idx"][i]: ra, C[s]["idx"][j]: rb})
    H = {s: min(r, key=r.get) for s, r in sira.items()}
    sid = np.array([p[0] for p in cf])
    _, y = tm.design(C, cf, sc)
    D = {ad: np.array([P[s][ad][C[s]["idx"][i]] - P[s][ad][C[s]["idx"][j]] for s, i, j, *_ in cf]) for ad in P[sid[0]]}
    tablo(L, "DOĞRULAMA (ağırlıklar yalnızca eğitim serilerinden)", P, H,
          ({ad: tm.compare(D[ad], D[ad], y, sid, .7)[0] for ad in D}, lambda a, b: tm.compare(D[a], D[b], y, sid, .7)[2]))


def sinama(L):
    if hashlib.sha256(h13.AGIRLIK.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != h13.OZ:
        sys.exit("ağırlık dosyası plandakiyle aynı değil")
    M = {EGT: ranking.default_model(), ILK: json.loads((KOK / "weights.json").read_text(encoding="utf-8")),
         GEN: json.loads(h13.AGIRLIK.read_text(encoding="utf-8"))}
    P = {}
    for s, v in h13.oku(h13.CACHE).items():
        ks = sorted(v)
        X = np.array([[float(v[k][n]) for n in ranking.ALL_NAMES] for k in ks])
        P[s] = {ad: dict(zip(ks, puan(X, M[ad]))) for ad in M}
        P[s][h13.NET] = {k: float(v[k]["lapvar_raw"]) for k in ks}
    h13.rakip_ekle(P, {ad: h13.CIKTI / f"h13_{d}.csv" for ad, d in h13.RAKIP.items()})
    H = {s: h[0] for s, h in h13.birinciler(P).items()}
    ikinci = set(datasets.triage_series(h13.VERI["ikinci"]))
    tablo(L, "SINAMA, birleşik (birincil)", P, H)
    tablo(L, "ikinci sınama", P, {s: h for s, h in H.items() if s in ikinci})
    tablo(L, "üçüncü sınama", P, {s: h for s, h in H.items() if s not in ikinci})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    if out.exists() or not (KOK / "sonuclar" / "hafta16" / "h16_plan_a.txt").exists():
        sys.exit("çıktı dosyası zaten var ya da plan yok")
    L = ["Farklar yüzde puan; %95 GA seri düzeyinde önyükleme (5.000 yineleme)"]
    dogrulama(L)
    sinama(L)
    out.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))
