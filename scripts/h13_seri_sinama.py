"""Üç ve daha çok kareli sınama serilerinde, serinin en iyi karesini bulma oranı (Top-1).

İkinci ve üçüncü sınamanın serileri kullanılır. Bu serilerde daha önce yalnızca kare çiftlerindeki doğruluk ölçülmüştür.
Model dondurulmuştur (weights_tercih3.json); hiçbir ayar öğrenilmez. Plan, insan tercihi okunmadan önce
sonuclar/hafta13/h13_plan.txt dosyasına yazılmıştır.

    python scripts/h13_seri_sinama.py hazirla     (güncel prototipin ölçütleri ve sırası; insan tercihi okunmaz)
    python scripts/h13_seri_sinama.py dogrulama   (betiğin denetimi: bilinen doğrulama sonuçlarını yinelemelidir)
    python scripts/h13_seri_sinama.py olc --out sonuclar/hafta13/h13_seri_sinama.txt
"""
import argparse
import csv
import hashlib
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h7_bagimsiz as b7  # noqa: E402
import h7_tam_sistem as ts  # noqa: E402
import h7_tercih_modeli as tm  # noqa: E402
import h8_kusur_kurali as h8  # noqa: E402
import h9_ucuncu_sinama as h9  # noqa: E402
from bestframe import datasets, kusur, ranking  # noqa: E402

KOK = Path(__file__).resolve().parent.parent
AGIRLIK = KOK / "weights_tercih3.json"
OZ = "71faf586e2914c60fc161800d9b7449251ea040fdbc35fb846a8ae4016cdeb74"
CIKTI = KOK / "sonuclar" / "hafta13"
PLAN = CIKTI / "h13_plan.txt"
CACHE = KOK / "cache" / "h13_kare.csv"
VERI = {"ikinci": b7.KOK / "train_val_bagimsiz", "üçüncü": b7.KOK / "train_val_ucuncu"}
NETLIK = ["sharp_lapvar", "sharp_tenengrad", "tenengrad_center", "laplace_half", "reblur"]
GEN, PRO, NET, GUC = "genişletilmiş model", "prototip", "yalnızca netlik", "güçlü netlik modeli"
RAKIP = {"SnapGrade": "snapgrade", "bppicker": "bppicker", "bppicker (yüz kapalı)": "bppicker_yuzsuz"}


def oku(yol):
    S = {}
    with open(yol, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            S.setdefault(int(r["seri"]), {})[int(r["kare"])] = r
    return S


def hazirla(a):
    if CACHE.exists():
        sys.exit(f"{CACHE} zaten var")
    isler = [(s, p) for d in VERI.values() for s, p in datasets.triage_series(d).items() if len(p) > 2]
    with ProcessPoolExecutor(a.workers) as ex:
        satir = [r for v in ex.map(h9.run, *zip(*isler), chunksize=4) for r in v]
    with open(CACHE, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, h9.b.FIELDS)
        w.writeheader()
        w.writerows(satir)
    print(len(isler), "seri;", len(satir), "kare")


def guclu(parcalar):
    """Aynı eğitim serilerinde yalnızca beş netlik ölçütüyle öğrenilen model (karşılaştırma için)."""
    c, p = tm.h.merge(*parcalar)
    sc = ranking.robust_scales({s: v["X"] for s, v in c.items()})
    D, y = tm.design(c, p, sc)
    k = [ranking.ALL_NAMES.index(n) for n in NETLIK]
    w = np.zeros(len(ranking.ALL_NAMES))
    w[k] = ranking.fit_signed(D[:, k], y, np.asarray(tm.SIGNS)[k], 100)
    return tm.model_dict(w, sc)


def puanlar(v, model, guc):
    """Yöntem başına {kare: puan}; prototipin puanı, sırasının eksi işaretlisidir."""
    ks = sorted(v)
    X = np.array([[float(v[k][n]) for n in ranking.ALL_NAMES] for k in ks])
    return {GEN: dict(zip(ks, ranking.series_scores(X, model)[0])), PRO: {k: -int(v[k]["sira"]) for k in ks},
            NET: {k: float(v[k]["lapvar_raw"]) for k in ks}, GUC: dict(zip(ks, ranking.series_scores(X, guc)[0]))}


def rakip_ekle(P, yollar):
    for ad, yol in yollar.items():
        S = oku(yol)
        for s in P:
            assert set(S[s]) == set(P[s][NET]), (ad, s)
            P[s][ad] = {k: float(r["puan"]) for k, r in S[s].items()}


def birinciler(P):
    """{seri: (insanların birincisi, belirgin mi)}; sırası eksik ya da birincisi eşit seriler alınmaz."""
    sira, pay = {}, {}
    for s, i, j, p, ra, rb in b7.ciftler():
        if s in P:
            sira.setdefault(s, {}).update({i: ra, j: rb})
            pay.setdefault(s, []).append((i, j, p))
    H = {}
    for s, r in sira.items():
        if set(r) != set(P[s][NET]) or sorted(r.values()).count(min(r.values())) > 1:
            continue
        h = min(r, key=r.get)
        H[s] = h, min(p if i == h else 1 - p for i, j, p in pay[s] if h in (i, j)) >= .7
    return H


def isabet(d, h, k):
    """İnsanların birincisi ilk k öneride mi; eşit puanda şans payı verilir."""
    ust, es = sum(x > d[h] for x in d.values()), sum(x == d[h] for x in d.values())
    return min(max((k - ust) / es, 0), 1)


def ga(x):
    g = np.random.default_rng(0)
    m = np.concatenate([x[g.integers(len(x), size=(500, len(x)))].mean(1) for _ in range(10)])
    return np.percentile(m, [2.5, 97.5]) * 100


def ozet(ad, P, H, L):
    Q = sorted(set(P) & set(H))
    yontem = list(P[Q[0]])
    T = {n: {k: np.array([isabet(P[s][n], H[s][0], k) for s in Q], float) for k in (1, 2)} for n in yontem}
    L += ["", f"{ad}: {len(Q)} seri",
          f"  {'rastgele (beklenen)':<24}Top-1 {100 * np.mean([1 / len(P[s][NET]) for s in Q]):.1f}"]
    for n, t in T.items():
        lo, hi = ga(t[1])
        L.append(f"  {n:<24}Top-1 {100 * t[1].mean():.1f} [{lo:.1f}, {hi:.1f}]   Top-2 {100 * t[2].mean():.1f}")
    for a, b in [(a, b) for a in (GEN, PRO) for b in yontem if b not in (GEN, PRO)] + [(PRO, GEN)]:
        x = T[a][1] - T[b][1]
        lo, hi = ga(x)
        L.append(f"  fark Top-1 {a} − {b}: {100 * x.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]")


def dogrulama(a):
    """Yalnızca doğrulama serileri; ağırlıklar eğitim serilerinde öğrenilir. Sınama serileri okunmaz."""
    tr = tm.load("egitim")
    w, sc = tm.fit(*tr, 100)
    model, guc = tm.model_dict(w, sc), guclu([tr])
    K = pickle.loads(h8.CACHE.read_bytes())
    S = {}
    with open(ts.CACHE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["kosul"] == "temiz":
                S.setdefault(int(r["seri"]), {})[int(r["kare"])] = r
    ham = tm.load("dogrulama")[0]
    for s, v in S.items():
        for k, x in zip(ham[s]["idx"], ham[s]["raw"]):
            v[k]["lapvar_raw"] = x
        ks = sorted(v)
        X = np.array([[float(v[k][n]) for n in ranking.ALL_NAMES] for k in ks])
        t = [int(v[k]["duzey"]) for k in ks] if v[ks[0]]["duzey"] != "" else None
        o = ranking.select(X, model, abstain_prob=.52, tiers=t, excluded=[v[k]["elendi"] == "1" for k in ks],
                           defects=kusur.defects(K["temiz", s][1]))["order"]
        for n, i in enumerate(o):
            v[ks[i]]["sira"] = n
    P = {s: puanlar(v, model, guc) for s, v in S.items()}
    rakip_ekle(P, {ad: KOK / "sonuclar" / "hafta11" / f"h11_{d}.csv" for ad, d in RAKIP.items()})
    H, L = birinciler(P), []
    ozet("DENETİM doğrulama, bütün seriler", P, H, L)
    ozet("DENETİM doğrulama, üç ve üstü kareli", {s: p for s, p in P.items() if len(p[NET]) > 2}, H, L)
    print("\n".join(L))


def olc(a):
    out = Path(a.out)
    if not a.out or out.exists() or not PLAN.exists():
        sys.exit("çıktı dosyası zaten var, verilmedi ya da plan yok")
    if hashlib.sha256(AGIRLIK.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != OZ:
        sys.exit("ağırlık dosyası plandakiyle aynı değil")
    model = json.loads(AGIRLIK.read_text(encoding="utf-8"))
    guc = guclu([tm.load("egitim"), tm.load("dogrulama")])
    P = {s: puanlar(v, model, guc) for s, v in oku(CACHE).items()}
    rakip_ekle(P, {ad: CIKTI / f"h13_{d}.csv" for ad, d in RAKIP.items()})
    H = birinciler(P)
    ikinci = set(datasets.triage_series(VERI["ikinci"]))
    L = [f"İkinci ve üçüncü sınamanın üç ve daha çok kareli serileri: {len(P)}; insanların birincisi belirlenebilen {len(H)}",
         "Farklar yüzde puan; %95 GA seri düzeyinde önyükleme (5.000 yineleme)"]
    ozet("BİRLEŞİK (birincil)", P, H, L)
    ozet("ikinci sınama", {s: p for s, p in P.items() if s in ikinci}, H, L)
    ozet("üçüncü sınama", {s: p for s, p in P.items() if s not in ikinci}, H, L)
    ozet("birincisi belirgin seriler", P, {s: h for s, h in H.items() if h[1]}, L)
    ozet("üç kareli", {s: p for s, p in P.items() if len(p[NET]) == 3}, H, L)
    ozet("dört ve üstü kareli", {s: p for s, p in P.items() if len(p[NET]) > 3}, H, L)
    with open(out, "x", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["hazirla", "dogrulama", "olc"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    {"hazirla": hazirla, "dogrulama": dogrulama, "olc": olc}[a.cmd](a)
