"""Seri düzeyinde başarım: önerilen kare, insanların seride birinci sıraya koyduğu kare mi?

Yalnızca doğrulama serileri (800) kullanılır; ağırlıklar yalnızca eğitim serilerinde öğrenilir. Sınama serileri okunmaz.
Ölçüt kümesi ve çekimser eşik seçilirken doğrulama serileri de kullanıldığından değerler iyimser olabilir.

İnsanların birincisi, Photo Triage çift listesindeki sıra sütunundan alınır (1 = en iyi).
  Top-1   sıralamanın ilk karesi insanların birincisi
  Top-2   insanların birincisi sıralamanın ilk iki karesinde (iki karelik seride her zaman %100; bu yüzden ayrı verilir)
  öneri   insanların birincisi, sistemin gerçekte önerdiği bir ya da iki karenin içinde
Belirgin birincili seri: insanların birincisi, karşılaştırıldığı her kareye karşı oyların en az %70'ini almıştır.

    python scripts/h10_seri_duzeyi_v2.py --out sonuclar/hafta10/h10_seri_duzeyi_v2.txt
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

YONTEM = ["rastgele", "ilk kare", "yalnızca netlik", "ilk model", "genişletilmiş model", "tam sistem", "son sistem"]


def yalin(X, model, esik=.52):
    """Kuralsız model: yalnızca skor sırası. (ranking.select, yüz düzeyi verilmese de aşırı pozlama kuralını uygular.)"""
    s = np.asarray(ranking.series_scores(X, model)[0])
    o = np.argsort(-s, kind="stable").tolist()
    iki = len(o) > 1 and ranking.sigmoid(s[o[0]] - s[o[1]]) < esik
    return {"order": o, "best": o[:2] if iki else o[:1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    if out.exists():
        sys.exit(f"{out} zaten var")
    tr, ptr = tm.load("egitim")
    va, pva = tm.load("dogrulama")
    w, sc = tm.fit(tr, ptr, 100)
    yeni = tm.model_dict(w, sc)
    w0, sc0 = tm.base_fit(tr, ptr)
    ilk = {"weights": list(map(float, w0)), "scales": sc0}
    K = pickle.loads(h8.CACHE.read_bytes())
    temiz = {}
    with open(ts.CACHE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["kosul"] == "temiz":
                temiz.setdefault(int(r["seri"]), {})[int(r["kare"])] = r
    sira, pay = {}, {}
    for s, i, j, p, ra, rb in pva:
        sira.setdefault(s, {}).update({i: ra, j: rb})
        pay.setdefault(s, []).append((i, j, p))
    R, atla = [], 0
    for s in sorted(temiz):
        v, n = va[s], len(va[s]["idx"])
        if s not in sira or len(sira[s]) < n or sorted(sira[s].values()).count(min(sira[s].values())) > 1:
            atla += 1
            continue
        h = min(sira[s], key=sira[s].get)
        q = [p if i == h else 1 - p for i, j, p in pay[s] if h in (i, j)]
        ks = sorted(temiz[s])
        assert ks == list(v["idx"]) and K["temiz", s][0] == ks
        X = np.array([[float(temiz[s][k][a]) for a in ranking.ALL_NAMES] for k in ks])
        t = [int(temiz[s][k]["duzey"]) for k in ks] if temiz[s][ks[0]]["duzey"] != "" else None
        kw = dict(abstain_prob=.52, tiers=t, excluded=[temiz[s][k]["elendi"] == "1" for k in ks])
        son = ranking.select(X, yeni, defects=kusur.defects(K["temiz", s][1]), **kw)
        gen = yalin(v["X"], yeni)
        O = {"ilk kare": list(range(n)), "yalnızca netlik": list(np.argsort(-np.asarray(v["raw"], float), kind="stable")),
             "ilk model": yalin(v["X"][:, :10], ilk)["order"], "genişletilmiş model": gen["order"],
             "tam sistem": ranking.select(X, yeni, **kw)["order"], "son sistem": son["order"]}
        r = {"n": n, "net": min(q) >= .7, "t1": {"rastgele": 1 / n}, "t2": {"rastgele": min(1, 2 / n)}}
        for a, o in O.items():
            r["t1"][a], r["t2"][a] = float(o[0] == h), float(h in o[:2])
        r["on"] = {"genişletilmiş model": (float(h in gen["best"]), len(gen["best"])), "son sistem": (float(h in son["best"]), len(son["best"]))}
        R.append(r)

    def ga(x):
        g = np.asarray(x)[np.random.default_rng(0).integers(len(x), size=(5000, len(x)))].mean(1)
        return np.percentile(g, [2.5, 97.5]) * 100
    L = [f"Photo Triage doğrulama: {len(R)} seri (sıra bilgisi eksik ya da birincisi eşit {atla} seri dışarıda); ağırlıklar yalnızca eğitimde öğrenildi"]
    for ad, Q in (("bütün seriler", R), ("iki kareli", [r for r in R if r["n"] == 2]), ("üç ve üstü kareli", [r for r in R if r["n"] > 2]),
                  ("belirgin birincili, bütün", [r for r in R if r["net"]]), ("belirgin birincili, üç ve üstü", [r for r in R if r["net"] and r["n"] > 2])):
        L.append(f"\n{ad}: {len(Q)} seri, ortalama {np.mean([r['n'] for r in Q]):.2f} kare")
        for a in YONTEM:
            x = [r["t1"][a] for r in Q]
            lo, hi = ga(x)
            L.append(f"  {a:<22}Top-1 {100 * np.mean(x):.1f} [{lo:.1f}, {hi:.1f}]   Top-2 {100 * np.mean([r['t2'][a] for r in Q]):.1f}")
        for k in ("t1", "t2"):
            for a, b in (("genişletilmiş model", "yalnızca netlik"), ("son sistem", "yalnızca netlik"), ("son sistem", "genişletilmiş model"), ("genişletilmiş model", "ilk kare")):
                x = [r[k][a] - r[k][b] for r in Q]
                lo, hi = ga(x)
                L.append(f"  fark {'Top-1' if k == 't1' else 'Top-2'} {a} - {b}: {100 * np.mean(x):+.1f} [{lo:+.1f}, {hi:+.1f}]")
        for a in ("genişletilmiş model", "son sistem"):
            bir = [r["on"][a][1] == 1 for r in Q]
            d1 = [r["t1"][a] for r, b in zip(Q, bir) if b]
            d2 = [r["t1"][a] for r, b in zip(Q, bir) if not b]
            o2 = [r["on"][a][0] for r, b in zip(Q, bir) if not b]
            L.append(f"  {a} önerisi: içinde {100 * np.mean([r['on'][a][0] for r in Q]):.1f}; iki kare önerilen {len(d2)} seri ({100 * len(d2) / len(Q):.1f}%); "
                     f"Top-1 tek kare önerilende {100 * np.mean(d1):.1f}, iki kare önerilende {100 * np.mean(d2) if d2 else float('nan'):.1f} "
                     f"(ikisinden biri {100 * np.mean(o2) if o2 else float('nan'):.1f})")
    print("\n".join(L))
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
