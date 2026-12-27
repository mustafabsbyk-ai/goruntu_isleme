"""İki ölçüt önbelleğini kare kare karşılaştırır (ör. göz eşikleri değişmeden önce ve sonra).

Her ölçüt için iki önbellekte de tanımlı kare sayısını, değeri değişen kare sayısını ve
yalnızca birinde tanımlı (nan olmayan) kare sayısını yazar.

    python scripts/onbellek_karsilastir.py cache/trainval_995.csv cache/pt_kume1_995.csv
"""
import argparse
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bestframe import ranking  # noqa: E402


def load(path):
    with open(path, encoding="utf-8") as f:
        return {(int(r["series"]), int(r["idx"])): r for r in csv.DictReader(f)}


def val(r, n):
    v = r.get(n, "")
    return math.nan if v in ("", "nan") else float(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--tol", type=float, default=1e-9)
    a = ap.parse_args()
    A, B = load(a.old), load(a.new)
    keys = sorted(set(A) & set(B))
    print(f"eski: {len(A)} kare, yeni: {len(B)} kare, ortak: {len(keys)}, "
          f"yalnız eskide: {len(set(A) - set(B))}, yalnız yenide: {len(set(B) - set(A))}\n")
    print(f"{'ölçüt':<18}{'ikisinde tanımlı':>17}{'değişen':>9}{'yalnız eskide':>15}{'yalnız yenide':>15}")
    for n in ranking.NAMES + ["lapvar_raw", "mean_brightness"]:
        both = changed = only_old = only_new = 0
        for k in keys:
            x, y = val(A[k], n), val(B[k], n)
            if math.isnan(x) and math.isnan(y):
                continue
            if math.isnan(y):
                only_old += 1
            elif math.isnan(x):
                only_new += 1
            else:
                both += 1
                changed += abs(x - y) > a.tol
        print(f"{n:<18}{both:>17}{changed:>9}{only_old:>15}{only_new:>15}")


if __name__ == "__main__":
    main()
