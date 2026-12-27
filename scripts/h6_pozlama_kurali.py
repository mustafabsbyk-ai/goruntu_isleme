"""Pozlama kuralının eşiği (config.CLIP_RULE): kırpılmış parlak piksel oranı arasındaki fark ne zaman insan tercihini
Bradley–Terry'den daha iyi açıklar? Eşik yalnızca eğitim serilerinde seçilir (kuralın, uyum >= %70 çiftlerde BT'yi
geçtiği en küçük fark), doğrulama serilerinde denetlenir. Gürültü, ezik karanlık ve pozlama sapması için aynı soru da
sorulur. Sınama serilerine dokunulmaz.

    python scripts/h6_pozlama_kurali.py --out sonuclar/hafta6/h6_pozlama_kurali.txt
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h5_deney as h  # noqa: E402
from bestframe import ranking  # noqa: E402

OLCUT = {"clip_high": (.05, .10, .15, .20, .25, .30), "noise_sigma": (.5, 1, 2, 3), "crushed_dark": (.01, .03, .05, .10),
         "exposure_dev": (.05, .10, .15)}
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
out = Path(ap.parse_args().out)
if out.exists():
    sys.exit(f"{out} zaten var")
tr, ptr = h.load("egitim")
va, pva = h.load("dogrulama")
w, sc = h.fit(tr, ptr, 3.0)
model = {"weights": list(w), "scales": sc}
L = ["Uyum >= %70 çiftler: değeri belirgin biçimde DAHA AZ olan karenin yeğlenme oranı ve aynı çiftlerde BT doğruluğu", ""]
for ad, d, prs in (("eğitim", tr, ptr), ("doğrulama", va, pva)):
    X = {s: np.array(v["X"], float) for s, v in d.items()}
    S = {s: ranking.series_scores(x, model)[0] for s, x in X.items()}
    L.append(f"{ad}\n  {'ölçüt':<14}{'fark >':>8}{'çift':>6}{'az olan':>9}{'BT':>8}")
    for n, T in OLCUT.items():
        k = ranking.NAMES.index(n)
        P = np.array([(X[s][i, k] - X[s][j, k], S[s][i] - S[s][j], p) for s, i, j, p, *_ in prs if max(p, 1 - p) >= .7])
        y = P[:, 2] > .5
        for t in T:
            q = np.abs(P[:, 0]) > t
            L.append(f"  {n:<14}{t:>8.2f}{q.sum():>6}{((P[q, 0] < 0) == y[q]).mean():>9.1%}{((P[q, 1] > 0) == y[q]).mean():>8.1%}")
    L.append("")
print("\n".join(L))
out.write_text("\n".join(L) + "\n", encoding="utf-8")
