"""Genişletilmiş modelle tam sistemin (göz, ağız, pozlama kuralları + Bradley–Terry) insan tercihiyle uyumu ve
bozulma dayanıklılığı. Yalnızca doğrulama serileri; model yalnızca eğitim serilerinde öğrenilir.

Önbelleğe ölçütler, göz düzeyleri ve elemeler yazılır; karar özet aşamasında kurulur, model değişince ölçüm yinelenmez.

    python scripts/h7_tam_sistem.py hesapla --workers 9
    python scripts/h7_tam_sistem.py ozet --out sonuclar/hafta7/h7_tam_sistem.txt
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h7_tercih_modeli as tm  # noqa: E402
from bestframe import datasets, pipeline, ranking  # noqa: E402
from bestframe.imageio import add_gaussian_noise, gamma, read_image  # noqa: E402
from h6_tam_sistem import distort  # noqa: E402

CACHE = tm.h.ROOT / "cache" / "h7_tam_sistem3.csv"
KOSUL = ["gurultu10", "gama0.7", "gama1.5", "jpeg70", "jpeg30", "yari", "karisik"]
FIELDS = ["kosul", "seri", "kare", "duzey", "elendi", "kisi"] + ranking.ALL_NAMES


def bozul(imgs, kosul, sid, ks):
    if kosul.startswith("gurultu"):
        return [add_gaussian_noise(i, float(kosul[7:]), sid * 100 + k) for i, k in zip(imgs, ks)]
    if kosul.startswith("gama"):
        return [gamma(i, float(kosul[4:])) for i in imgs]
    return distort(imgs, kosul, sid)


def run(kosul, sid, paths):
    cv2.setNumThreads(1)
    ks = sorted(paths)
    imgs = bozul([read_image(paths[k]) for k in ks], kosul, sid, ks)
    seen, orig = {}, ranking.select

    def tut(X, model, **kw):
        seen.update(kw)
        return orig(X, model, **kw)
    ranking.select = tut
    try:
        r = pipeline.process_images([paths[k] for k in ks], images=imgs, cluster=False)[0]
    finally:
        ranking.select = orig
    t, ex = seen.get("tiers") or [""] * len(ks), seen.get("excluded") or [False] * len(ks)
    return [{"kosul": kosul, "seri": sid, "kare": k, "duzey": t[i], "elendi": int(ex[i]), "kisi": f.info["n_people"],
             **f.feats} for i, (k, f) in enumerate(zip(ks, r.frames))]


def hesapla(a):
    va, _ = tm.load("dogrulama")
    paths = datasets.triage_series(tm.h.PT.parent / "train_val_sinama2")
    sids = sorted(s for s in va if len(va[s]["idx"]) > 1)
    sub = sorted(np.random.default_rng(0).choice(sids, a.seri, replace=False).tolist())
    todo = [("temiz", s) for s in sids] + [(k, s) for k in KOSUL for s in sub]
    if CACHE.exists():
        with open(CACHE, encoding="utf-8") as f:
            done = {(r["kosul"], int(r["seri"])) for r in csv.DictReader(f)}
        todo = [t for t in todo if t not in done]
    new = not CACHE.exists()
    print(len(todo), "iş", flush=True)
    with open(CACHE, "a", newline="", encoding="utf-8") as f, ProcessPoolExecutor(a.workers) as ex:
        wr = csv.DictWriter(f, FIELDS)
        if new:
            wr.writeheader()
        for n, fu in enumerate(as_completed([ex.submit(run, k, s, paths[s]) for k, s in todo]), 1):
            wr.writerows(fu.result())
            f.flush()
            if n % 100 == 0:
                print(n, flush=True)
    print("bitti")


def ozet(a):
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} zaten var")
    data = {}
    with open(CACHE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            data.setdefault(r["kosul"], {}).setdefault(int(r["seri"]), {})[int(r["kare"])] = r
    tr, ptr = tm.load("egitim")
    w, sc = tm.fit(tr, ptr, a.l2)
    yeni = tm.model_dict(w, sc)
    w0, sc0 = tm.base_fit(tr, ptr)
    ilk = {"weights": list(map(float, w0)), "scales": sc0}

    def karar(v, model, kural=True):
        ks = sorted(v)
        X = np.array([[float(v[k][n]) for n in ranking.ALL_NAMES] for k in ks])
        if not kural:
            return dict(zip(ks, ranking.series_scores(X, model)[0]))
        t = [int(v[k]["duzey"]) for k in ks] if v[ks[0]]["duzey"] != "" else None
        o = ranking.select(X, model, abstain_prob=0.52, tiers=t, excluded=[v[k]["elendi"] == "1" for k in ks])["order"]
        return {ks[i]: -r for r, i in enumerate(o)}

    temiz = data["temiz"]
    D = {"tam sistem": {s: karar(v, yeni) for s, v in temiz.items()}, "yalnız BT": {s: karar(v, yeni, False) for s, v in temiz.items()},
         "ilk model, tam": {s: karar(v, ilk) for s, v in temiz.items()},
         "netlik": {s: {k: float(r["sharp_lapvar"]) for k, r in v.items()} for s, v in temiz.items()}}
    P = [p for p in tm.h.load("dogrulama")[1] if p[0] in temiz]
    c = tm.h.load("dogrulama")[0]
    M = {n: np.array([d[s][c[s]["idx"][i]] - d[s][c[s]["idx"][j]] for s, i, j, *_ in P]) for n, d in D.items()}
    y, sid = np.array([p[3] for p in P]), np.array([p[0] for p in P])
    kisi = np.array([int(next(iter(temiz[s].values()))["kisi"]) for s in sid])
    L = [f"Photo Triage doğrulama, {len(temiz)} seri; model yalnızca eğitimde öğrenildi (L2 = {a.l2:g})"]
    for ad, q in (("bütün seriler", kisi >= 0), ("kişi yok", kisi == 0), ("tek kişi", kisi == 1), ("iki ve üstü kişi", kisi >= 2)):
        for ag in (0.0, 0.7):
            for o in ("yalnız BT", "ilk model, tam", "netlik"):
                x, b, t, n = tm.compare(M["tam sistem"][q], M[o][q], y[q], sid[q], ag)
                L.append(f"  {ad:<17}{'tüm' if not ag else '≥%70':<6}{n:>5} çift  tam sistem {x:.1%}  {o:<15}{b:.1%}  fark {t}")
    L += ["", "önerilen birinci karenin değiştiği seri oranı"]
    ust = lambda d: max(d, key=d.get)  # noqa: E731
    for k in KOSUL:
        if k in data:
            d = data[k]
            x = np.array([ust(karar(v, yeni)) != ust(D["tam sistem"][s]) for s, v in d.items()], float)
            e = np.mean([ust(karar(v, ilk)) != ust(D["ilk model, tam"][s]) for s, v in d.items()])
            g = x[np.random.default_rng(0).integers(len(x), size=(5000, len(x)))].mean(1)
            L.append(f"  {k:<10}{len(d):>4} seri  {x.mean():.1%} [{np.percentile(g, 2.5):.1%}, {np.percentile(g, 97.5):.1%}]   ilk model {e:.1%}")
    print("\n".join(L))
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["hesapla", "ozet"])
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--seri", type=int, default=150)
    ap.add_argument("--l2", type=float, default=100)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    {"hesapla": hesapla, "ozet": ozet}[a.cmd](a)
