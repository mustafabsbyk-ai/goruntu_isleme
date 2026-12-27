"""H3: tek ölçütlerin Photo Triage insan tercihiyle uyumu (öğrenme yok).

Her ölçüt config.FEATURES'taki işaretiyle kullanılır (ör. netlik arttıkça kare daha iyi). Bir çiftte
ölçütün daha iyi bulduğu karenin, katılımcıların çoğunluğunca tercih edilen kare olma oranı raporlanır.
Değerler eşit ya da tanımsızsa çift o ölçüt için sayılmaz (kapsam sütunu).

    python scripts/eval_single_criteria.py --cache cache/trainval_995.csv \
           --pairs ../veri/phototriage/train_val/train_pairlist.txt ../veri/phototriage/train_val/val_pairlist.txt
"""
import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from bestframe import config, datasets  # noqa: E402

EXTRA = {"lapvar_raw": ("netlik (Laplace, düzeltmesiz)", 1.0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--agree", type=float, default=0.7, help="çoğunluk oranı alt sınırı")
    a = ap.parse_args()
    feats = defaultdict(dict)
    with open(a.cache, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            feats[int(r["series"])][int(r["idx"])] = r
    pairs = [p for fn in a.pairs for p in datasets.triage_pairs(fn)
             if p[0] in feats and p[1] in feats[p[0]] and p[2] in feats[p[0]]]
    strong = [p for p in pairs if abs(p[3] - 0.5) >= a.agree - 0.5]
    print(f"{len(feats)} seri; {len(pairs)} etiketli çift, bunların {len(strong)} tanesinde katılımcıların "
          f"≥ %{a.agree * 100:.0f}'i aynı kareyi seçmiş")
    names = {k: (v[0], math.copysign(1, v[1])) for k, v in config.FEATURES.items()}
    names.update(EXTRA)
    rows = []
    for key, (label, sign) in names.items():
        for title, P in (("tümü", pairs), ("uyumlu", strong)):
            ok, n = 0, 0
            for s, i, j, p, *_ in P:
                vi, vj = feats[s][i].get(key, ""), feats[s][j].get(key, "")
                if vi in ("", "nan") or vj in ("", "nan"):
                    continue
                d = sign * (float(vi) - float(vj))
                if abs(d) < 1e-12 or p == 0.5:
                    continue
                n += 1
                ok += (d > 0) == (p > 0.5)
            rows.append((label, title, ok / n if n else float("nan"), n / len(P)))
    print(f"\n{'ölçüt':<36}{'doğruluk (tümü)':>17}{'doğruluk (uyumlu)':>19}{'kapsam (uyumlu)':>17}")
    for k in range(0, len(rows), 2):
        lab, _, acc_all, _ = rows[k]
        _, _, acc_s, cov_s = rows[k + 1]
        print(f"{lab:<36}{acc_all:>17.1%}{acc_s:>19.1%}{cov_s:>17.1%}")


if __name__ == "__main__":
    main()
