"""Genişletilmiş modelin bağımsız sınaması: daha önce hiçbir aşamada kullanılmamış 800 Photo Triage serisi.

Model dondurulmuştur (weights_tercih3.json); bu betik hiçbir ayar öğrenmez. Ölçüm planı sonuçlardan önce
sonuclar/hafta7/h7_bagimsiz_plan.txt dosyasına yazılmıştır.

    python scripts/h7_bagimsiz.py sec
    python scripts/h7_bagimsiz.py indir
    python scripts/h7_bagimsiz.py hesapla --workers 9
    python scripts/h7_bagimsiz.py ozet --out sonuclar/hafta7/h7_bagimsiz.txt
"""
import argparse
import csv
import io
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h7_tercih_modeli as tm  # noqa: E402
from bestframe import config, datasets, pipeline, ranking  # noqa: E402
from bestframe.imageio import read_image  # noqa: E402

KOK = tm.h.PT.parent
IMGS = KOK / "train_val_bagimsiz"
LISTE = tm.h.ROOT / "sonuclar" / "hafta7" / "h7_bagimsiz_seriler.txt"
CACHE = tm.h.ROOT / "cache" / "h7_bagimsiz.csv"
URL = "https://www.kaggle.com/api/v1/datasets/download/ericwolter/triage/"
FIELDS = ["seri", "kare", "duzey", "elendi", "kisi", "lapvar_raw"] + ranking.ALL_NAMES


def ciftler():
    return [p for f in tm.h.PAIRS for p in datasets.triage_pairs(f)]


def sec(a):
    if LISTE.exists():
        sys.exit(f"{LISTE} zaten var")
    used = set()
    for d in ("train_val/train_val_imgs", "train_val_sinama2", "train_val_sinama3"):
        used |= set(datasets.triage_series(KOK / d))
    S = defaultdict(set)
    for s, i, j, *_ in ciftler():
        S[s] |= {i, j}
    kalan = sorted(set(S) - used)
    sec_ = sorted(np.random.default_rng(2612).choice(kalan, 800, replace=False).tolist())
    LISTE.write_text("".join(f"{s:06d}-{k:02d}.JPG\n" for s in sec_ for k in sorted(S[s])), encoding="utf-8")
    print(len(kalan), "kullanılmamış seri;", len(sec_), "seçildi;", sum(len(S[s]) for s in sec_), "kare")


def al(ad):
    p = IMGS / ad
    if p.exists():
        return 0
    u = URL + urllib.parse.quote("train_val/train_val_imgs/" + ad, safe="")
    for t in range(5):
        try:
            b = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python"}), timeout=60).read()
            if b[:2] == b"PK":   # büyük dosyalar zip içinde gelir
                b = zipfile.ZipFile(io.BytesIO(b)).read(ad)
            if cv2.imdecode(np.frombuffer(b, np.uint8), 1) is not None:
                p.write_bytes(b)
                return len(b)
            raise ValueError(f"{ad} görüntü olarak açılmıyor: {b[:8]}")   # yeniden indirmek veri harcar
        except (OSError, zipfile.BadZipFile) as e:   # HTTPError dahil; sunucu yavaşlatırsa beklenir
            print(ad, repr(e)[:100], flush=True)
        time.sleep(10 * (t + 1))
    return -1


def indir(a):
    IMGS.mkdir(exist_ok=True)
    ads, top, hata, t0 = LISTE.read_text(encoding="utf-8").split(), 0, 0, time.time()
    with ThreadPoolExecutor(6) as ex:
        for n, b in enumerate(ex.map(al, ads), 1):
            top, hata = top + max(b, 0), hata + (b < 0)
            if hata > 5:
                ex.shutdown(cancel_futures=True)
                sys.exit("çok sayıda dosya inmedi")
            if n % 100 == 0:
                print(f"{n}/{len(ads)}  {top / 1e6:.0f} MB  {time.time() - t0:.0f} s  hata {hata}", flush=True)
    print(f"bitti: {len(ads)} kare, {top / 1e6:.0f} MB, inmeyen {hata}")


def run(sid, paths):
    cv2.setNumThreads(1)
    ks, seen, orig = sorted(paths), {}, ranking.select

    def tut(X, model, **kw):
        seen.update(kw)
        return orig(X, model, **kw)
    ranking.select = tut
    try:
        r = pipeline.process_images([paths[k] for k in ks], images=[read_image(paths[k]) for k in ks], cluster=False)[0]
    finally:
        ranking.select = orig
    t, ex = seen.get("tiers") or [""] * len(ks), seen.get("excluded") or [False] * len(ks)
    return [{"seri": sid, "kare": k, "duzey": t[i], "elendi": int(ex[i]), "kisi": f.info["n_people"],
             "lapvar_raw": f.info["lapvar_raw"], **f.feats} for i, (k, f) in enumerate(zip(ks, r.frames))]


def hesapla(a):
    paths = datasets.triage_series(IMGS)
    if sum(map(len, paths.values())) != len(LISTE.read_text(encoding="utf-8").split()):
        sys.exit("eksik görüntü var")
    done, new = set(), not CACHE.exists()
    if not new:
        with open(CACHE, encoding="utf-8") as f:
            done = {int(r["seri"]) for r in csv.DictReader(f)}
    todo = sorted(set(paths) - done)
    print(len(todo), "seri", flush=True)
    with open(CACHE, "a", newline="", encoding="utf-8") as f, ProcessPoolExecutor(a.workers) as ex:
        wr = csv.DictWriter(f, FIELDS)
        if new:
            wr.writeheader()
        for n, fu in enumerate(as_completed([ex.submit(run, s, paths[s]) for s in todo]), 1):
            wr.writerows(fu.result())
            f.flush()
            if n % 100 == 0:
                print(n, flush=True)
    print("bitti")


def ga(h, sid, n=5000):
    u, inv = np.unique(sid, return_inverse=True)
    c, t = np.bincount(inv), np.bincount(inv, h)
    g = np.random.default_rng(0).integers(len(u), size=(n, len(u)))
    return np.percentile(t[g].sum(1) / c[g].sum(1), [2.5, 97.5])


def ozet(a):
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} zaten var")
    V = defaultdict(dict)
    with open(a.cache, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("kosul", "temiz") == "temiz":
                V[int(r["seri"])][int(r["kare"])] = r
    yeni, ilk = ranking.load_model(config.WEIGHTS_FILE), ranking.load_model(config.WEIGHTS_FILE_BASE)
    D = {n: {} for n in ("genişletilmiş", "ilk model", "ham netlik", "tam sistem", "ilk model, tam")}
    tek = []
    for s, v in V.items():
        ks = sorted(v)
        X = np.array([[float(v[k][n]) for n in ranking.ALL_NAMES] for k in ks])
        t = [int(v[k]["duzey"]) for k in ks] if v[ks[0]]["duzey"] != "" else None
        el = [v[k]["elendi"] == "1" for k in ks]
        D["genişletilmiş"][s] = dict(zip(ks, ranking.series_scores(X, yeni)[0]))
        D["ilk model"][s] = dict(zip(ks, ranking.series_scores(X, ilk)[0]))
        D["ham netlik"][s] = {k: float(v[k].get("lapvar_raw") or v[k]["sharp_lapvar"]) for k in ks}
        for ad, m in (("tam sistem", yeni), ("ilk model, tam", ilk)):
            o = ranking.select(X, m, abstain_prob=0.52, tiers=t, excluded=el)["order"]
            D[ad][s] = {ks[i]: -r for r, i in enumerate(o)}
        if len(ks) > 1:
            tek.append(ranking.select(X, yeni)["prob"] >= yeni["abstain_prob"])
    P = [p for p in ciftler() if p[0] in V and p[1] in V[p[0]] and p[2] in V[p[0]]]
    y, sid = np.array([p[3] for p in P]), np.array([p[0] for p in P])
    M = {n: np.array([d[s][i] - d[s][j] for s, i, j, *_ in P]) for n, d in D.items()}
    L = [f"{len(V)} seri, {sum(map(len, V.values()))} kare, {len(P)} çift; model: {Path(config.WEIGHTS_FILE).name}", ""]
    for lab, ag in (("uyum ≥ %70", .7), ("tüm çiftler", 0.)):
        q = (np.abs(y - .5) > 1e-9) & (np.maximum(y, 1 - y) >= ag)
        L.append(f"{lab}: {q.sum()} çift, {len(set(sid[q]))} seri; insan çoğunluğu {np.maximum(y, 1 - y)[q].mean():.1%}")
        for n, m in M.items():
            x = tm.hits(m[q], y[q])
            lo, hi = ga(x, sid[q])
            L.append(f"  {n:<16}{x.mean():.1%} [{lo:.1%}, {hi:.1%}]")
        for n, b in (("genişletilmiş", "ham netlik"), ("genişletilmiş", "ilk model"), ("tam sistem", "genişletilmiş"),
                     ("tam sistem", "ham netlik"), ("tam sistem", "ilk model, tam")):
            L.append(f"  {n} − {b}: {tm.compare(M[n], M[b], y, sid, ag)[2]}")
        m = M["genişletilmiş"][q]
        o = np.argsort(-np.abs(m), kind="stable")
        x = tm.hits(m, y[q])[o]
        k = int(round(.8 * len(x)))
        L += [f"  %80 kapsamda {x.mean():.1%} → {x[:k].mean():.1%} ({100 * (x[:k].mean() - x.mean()):+.1f} puan)", ""]
    L.append(f"tek kare önerilen seri oranı (eşik {yeni['abstain_prob']}): {np.mean(tek):.1%}")
    print("\n".join(L))
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sec", "indir", "hesapla", "ozet"])
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    {"sec": sec, "indir": indir, "hesapla": hesapla, "ozet": ozet}[a.cmd](a)
