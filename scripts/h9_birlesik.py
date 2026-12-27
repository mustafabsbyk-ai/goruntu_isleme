"""Üçüncü sınamanın ve ikinci+üçüncü sınama birleşiminin özeti; ölçüt önbelleklerinden, proje işlevleri kullanılmadan
bağımsız olarak hesaplanır (h9_ucuncu_sinama.py ozet çıktısının da denetimidir). Model her iki sınamada aynıdır.

    python scripts/h9_birlesik.py --caches cache/h7_bagimsiz.csv cache/h9_ucuncu.csv --out sonuclar/hafta9/h9_birlesik.txt
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parent.parent
PT = KOK.parent / "veri" / "phototriage" / "train_val"


def model(ad):
    m = json.loads((KOK / ad).read_text(encoding="utf-8"))
    return m["features"], np.array(m["weights"]), np.array(m["scales"]), m.get("renormalize", True)


def skor(X, w, sc, yeniden):
    """Seri ortalamasından sapma, sağlam ölçek, ±3 sınırı; ölçülemeyen değer katkı vermez. yeniden: ilk modelde
    ölçülebilen ölçütlerin ağırlıkları, toplamları korunacak biçimde büyütülür."""
    n = np.isfinite(X).sum(0)
    ort = np.where(n > 0, np.nansum(X, 0) / np.maximum(n, 1), 0)
    s = np.nan_to_num(np.clip((X - ort) / sc, -3, 3)) @ w
    return s * np.abs(w).sum() / (np.isfinite(X) @ np.abs(w) + 1e-12) if yeniden else s


def ciftler():
    for f in ("train_pairlist.txt", "val_pairlist.txt"):
        for l in next(PT.parent.rglob(f)).read_text().splitlines():
            t = l.split()
            if len(t) >= 5:
                yield int(t[0]), int(t[1]), int(t[2]), float(t[3])


def olc(yollar):
    V = defaultdict(dict)
    for y in yollar:
        with open(y, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                V[int(r["seri"])][int(r["kare"])] = r
    G, I = model("weights_tercih3.json"), model("weights.json")
    sat = []
    S = {}
    for s, v in V.items():
        ks = sorted(v)
        S[s] = {}
        for ad, (fs, *mo) in (("g", G), ("i", I)):
            for k, x in zip(ks, skor(np.array([[float(v[k][f] or "nan") for f in fs] for k in ks]), *mo)):
                S[s].setdefault(k, {})[ad] = x
        for k in ks:
            S[s][k]["n"] = float(v[k]["lapvar_raw"])
            S[s][k]["s"] = -float(v[k].get("sira") or "nan")   # güncel sistemin son sırası (yalnızca üçüncü sınama)
    for s, i, j, y in ciftler():
        if s in S and i in S[s] and j in S[s] and abs(y - .5) > 1e-9:
            sat.append((s, y, *(S[s][i][a] - S[s][j][a] for a in "gins")))
    return len(V), sum(map(len, V.values())), np.array(sat)


def isabet(m, y):
    return np.where(m == 0, .5, (m > 0) == (y > .5)).astype(float)


def artis(m, x):
    o = np.argsort(-np.abs(m), kind="stable")
    k = int(round(.8 * len(o)))
    return x[o[:k]].mean() - x.mean(), x[o[k:]].mean()


def ozet(ad, yollar):
    ns, nk, T = olc(yollar)
    L = [f"{ad}: {ns} seri, {nk} kare, {len(T)} çift (oy eşitliği hariç)"]
    for lab, ag in (("uyum ≥ %70", .7), ("tüm çiftler", 0)):
        t = T[np.maximum(T[:, 1], 1 - T[:, 1]) >= ag]
        y = t[:, 1]
        X = {n: isabet(t[:, 2 + k], y) for k, n in enumerate(("genişletilmiş", "ilk model", "ham netlik", "son sistem"))
             if np.isfinite(t[:, 2 + k]).all()}
        u, inv = np.unique(t[:, 0], return_inverse=True)
        grup = [np.flatnonzero(inv == k) for k in range(len(u))]
        g = np.random.default_rng(0)
        B = {n: [] for n in X} | {"netlik farkı": [], "ilk model farkı": [], "artış": []}
        if "son sistem" in X:
            B |= {"son − geniş.": [], "son − netlik": []}
        for _ in range(3000):
            q = np.concatenate([grup[k] for k in g.integers(len(u), size=len(u))])
            for n in X:
                B[n].append(X[n][q].mean())
            B["netlik farkı"].append(B["genişletilmiş"][-1] - B["ham netlik"][-1])
            B["ilk model farkı"].append(B["genişletilmiş"][-1] - B["ilk model"][-1])
            if "son sistem" in X:
                B["son − geniş."].append(B["son sistem"][-1] - B["genişletilmiş"][-1])
                B["son − netlik"].append(B["son sistem"][-1] - B["ham netlik"][-1])
            B["artış"].append(artis(t[q, 2], X["genişletilmiş"][q])[0])
        a, alt = artis(t[:, 2], X["genişletilmiş"])
        D = {n: x.mean() for n, x in X.items()}
        D |= {"netlik farkı": D["genişletilmiş"] - D["ham netlik"], "ilk model farkı": D["genişletilmiş"] - D["ilk model"], "artış": a}
        if "son sistem" in X:
            D |= {"son − geniş.": D["son sistem"] - D["genişletilmiş"], "son − netlik": D["son sistem"] - D["ham netlik"]}
        L.append(f" {lab}: {len(t)} çift; insan çoğunluğu {100 * np.maximum(y, 1 - y).mean():.1f}")
        L += [f"  {n:<16}{100 * D[n]:+.2f} [{', '.join(f'{100 * z:+.2f}' for z in np.percentile(B[n], [2.5, 97.5]))}]" for n in D]
        L.append(f"  atlanan %20 çiftte doğruluk {100 * alt:.2f}")
    return L


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--caches", nargs="+", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.out and Path(a.out).exists():
        sys.exit(f"{a.out} zaten var")
    L = []
    for c in a.caches:
        L += ozet(Path(c).stem, [c]) + [""]
    if len(a.caches) > 1:
        L += ozet("birleşik", a.caches)
    print("\n".join(L))
    if a.out:
        Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
