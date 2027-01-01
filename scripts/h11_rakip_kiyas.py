"""Aynı 800 doğrulama serisinde SnapGrade, bppicker, yalnızca netlik, genişletilmiş model ve prototip.

Ağırlıklar yalnızca eğitim serilerinde öğrenilir; sınama serileri okunmaz. Ölçütler seçilirken doğrulama serilerinden
de yararlanıldığından bu projenin değerleri iyimser olabilir; iki yazılımın ağırlıkları bu veriyle öğrenilmemiştir.

    python scripts/h11_rakip_kiyas.py --out sonuclar/hafta11/h11_rakip_kiyas.txt
"""
import argparse
import csv
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h7_tam_sistem as ts  # noqa: E402
import h7_tercih_modeli as tm  # noqa: E402
import h8_kusur_kurali as h8  # noqa: E402
from bestframe import kusur, ranking  # noqa: E402

PUAN = Path(__file__).resolve().parent.parent / "sonuclar" / "hafta11"
RAKIP = {"SnapGrade": "h11_snapgrade.csv", "bppicker": "h11_bppicker.csv",
         "bppicker (yüz kapalı)": "h11_bppicker_yuzsuz.csv"}


def prototip(model):
    K, T, out = pickle.loads(h8.CACHE.read_bytes()), {}, {}
    with open(ts.CACHE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["kosul"] == "temiz":
                T.setdefault(int(r["seri"]), {})[int(r["kare"])] = r
    for s, v in T.items():
        ks = sorted(v)
        X = np.array([[float(v[k][a]) for a in ranking.ALL_NAMES] for k in ks])
        duzey = [int(v[k]["duzey"]) for k in ks] if v[ks[0]]["duzey"] != "" else None
        o = ranking.select(X, model, abstain_prob=.52, tiers=duzey, excluded=[v[k]["elendi"] == "1" for k in ks],
                           defects=kusur.defects(K["temiz", s][1]))["order"]
        out[s] = {ks[i]: -float(r) for r, i in enumerate(o)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    tr, ptr = tm.load("egitim")
    va, P = tm.load("dogrulama")
    w, sc = tm.fit(tr, ptr, 100)
    model = tm.model_dict(w, sc)
    _, y = tm.design(va, P, sc)
    sid = np.array([p[0] for p in P])
    S = {"genişletilmiş model": {s: dict(zip(v["idx"], ranking.series_scores(v["X"], model)[0])) for s, v in va.items()},
         "prototip": prototip(model), "yalnızca netlik": {s: dict(zip(v["idx"], v["raw"])) for s, v in va.items()}}
    satir, yuz = [], []
    for ad, dosya in RAKIP.items():
        d, n, m = {}, 0, 0
        with open(PUAN / dosya, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                s, k = int(r["seri"]), int(r["kare"])
                if s in va:
                    d.setdefault(s, {})[k] = float(r["puan"])
                    n, m = n + 1, m + (int(r["yuz"]) > 0)
        S[ad] = d
        yuz.append(f"{ad}: {n} karenin {m} tanesinde yüz bulundu (%{100 * m / n:.0f})")
    M = {ad: np.array([d[s][va[s]["idx"][i]] - d[s][va[s]["idx"][j]] for s, i, j, *_ in P]) for ad, d in S.items()}
    sira = {}
    for s, i, j, _, ra, rb in P:
        sira.setdefault(s, {}).update({va[s]["idx"][i]: ra, va[s]["idx"][j]: rb})

    def top(d):  # eşit puanda şans payı verilir
        o = []
        for s, q in sira.items():
            e = {k: d[s][k] for k in q}
            b = [k for k in e if e[k] == max(e.values())]
            o.append((min(q, key=q.get) in b) / len(b))
        return np.array(o)
    T = {ad: top(d) for ad, d in S.items()}
    g = np.random.default_rng(0).integers(len(sira), size=(5000, len(sira)))
    satir += [f"Doğrulama: {len(sira)} seri; farklar puan, seri düzeyinde önyükleme %95 GA (5.000 yineleme)", "", *yuz, "",
              f"{'yöntem':<24}{'uyum≥%70':>10}{'tüm':>8}{'Top-1':>8}"]
    for ad in S:
        x = [100 * tm.compare(M[ad], M[ad], y, sid, e)[0] for e in (.7, 0)]
        satir.append(f"{ad:<24}{x[0]:>10.1f}{x[1]:>8.1f}{100 * T[ad].mean():>8.1f}")
    satir.append("")
    for p in ("genişletilmiş model", "prototip"):
        for r in RAKIP:
            f = 100 * (T[p] - T[r])
            lo, hi = np.percentile(f[g].mean(1), [2.5, 97.5])
            satir.append(f"{p} − {r}: uyum≥%70 {tm.compare(M[p], M[r], y, sid, .7)[2]}; tüm "
                         f"{tm.compare(M[p], M[r], y, sid, 0)[2]}; Top-1 {f.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]")
    print("\n".join(satir))
    if a.out:
        with open(a.out, "x", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(satir) + "\n")


if __name__ == "__main__":
    main()
