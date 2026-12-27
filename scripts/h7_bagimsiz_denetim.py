"""h7_bagimsiz.txt sonuçlarının bağımsız denetimi: puanlar ve doğruluk, proje fonksiyonları kullanılmadan yeniden hesaplanır.
Ek olarak ilk kare ve eğitimsiz varsayılan ağırlıklar aynı çiftlerde verilir (planda yoktu, betimseldir)."""
import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

K = Path(__file__).resolve().parent.parent
PT = K.parent / "veri" / "phototriage" / "train_val"
V = defaultdict(dict)
for r in csv.DictReader(open(K / "cache" / "h7_bagimsiz.csv", encoding="utf-8")):
    V[int(r["seri"])][int(r["kare"])] = r
m = json.loads((K / "weights_tercih3.json").read_text(encoding="utf-8"))


def z(v, n, sc, k):
    """Seri ortalamasından sapma / ölçek, ±3 ile sınırlı; ölçülemeyen değer 0 katkı verir."""
    x = {q: float(r[n]) for q, r in v.items()}
    ok = [t for t in x.values() if not math.isnan(t)]
    if math.isnan(x[k]) or not ok:
        return 0.0
    return max(-3.0, min(3.0, (x[k] - sum(ok) / len(ok)) / sc))


P = []
for f in ("train_pairlist.txt", "val_pairlist.txt"):
    for t in map(str.split, (PT / f).read_text().splitlines()):
        if len(t) > 3 and int(t[0]) in V:
            P.append((int(t[0]), int(t[1]), int(t[2]), float(t[3])))
S = {s: {k: sum(w * z(v, n, sc, k) for n, w, sc in zip(m["features"], m["weights"], m["scales"]) if w) for k in v} for s, v in V.items()}
Y = {"genişletilmiş": lambda s, k: S[s][k], "ham netlik": lambda s, k: float(V[s][k]["lapvar_raw"]), "ilk kare": lambda s, k: -k}
sys.path.insert(0, str(K))
from bestframe import ranking  # noqa: E402  (yalnızca varsayılan ağırlıklar için)
import numpy as np  # noqa: E402
if hasattr(ranking, "default_model"):
    W = {}
    for s, v in V.items():
        ks = sorted(v)
        X = np.array([[float(v[k][n]) for n in ranking.NAMES] for k in ks])
        W[s] = dict(zip(ks, ranking.series_scores(X, ranking.default_model())[0]))
    Y["varsayılan ağırlıklar"] = lambda s, k: W[s][k]
L = []
for ad, ag in (("uyum ≥ %70", .7), ("tüm çiftler", 0.)):
    Q = [p for p in P if abs(p[3] - .5) > 1e-9 and max(p[3], 1 - p[3]) >= ag]
    L.append(f"{ad}: {len(Q)} çift")
    H = {}
    for n, g in Y.items():
        H[n] = [0.5 if g(s, i) == g(s, j) else float((g(s, i) > g(s, j)) == (p > .5)) for s, i, j, p in Q]
        L.append(f"  {n:<24}{100 * sum(H[n]) / len(Q):.2f}")
    for o in list(Y)[1:]:
        d = defaultdict(lambda: [0, 0.])
        for q, a, b in zip(Q, H["genişletilmiş"], H[o]):
            d[q[0]][0] += 1
            d[q[0]][1] += a - b
        d, R = list(d.values()), random.Random(7)
        B = []
        for _ in range(3000):
            c = R.choices(d, k=len(d))
            B.append(100 * sum(x[1] for x in c) / sum(x[0] for x in c))
        B.sort()
        L.append(f"  fark ({o}): {100 * sum(x[1] for x in d) / len(Q):+.1f} [{B[75]:+.1f}, {B[2925]:+.1f}]")
print("\n".join(L))
