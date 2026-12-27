"""Uygulamadaki tam hattın (ortak ölçüm boyutu + göz kuralı + ağız elemesi + Bradley–Terry) insan tercihiyle
uyumu ve sıkıştırma/yeniden boyutlandırma dayanıklılığı. Yalnızca Photo Triage doğrulama serileri kullanılır;
model yalnızca eğitim serilerinde öğrenilir (L2 = 3). Sınama serilerine dokunulmaz.

Koşullar: temiz (800 seri); jpeg70/30, yari (bütün kareler yarı boyut), karisik (serinin rastgele bir
karesi yarı boyut + JPEG 70) ve karisik_eski (aynı girdi, ortak ölçüm boyutu olmadan): rastgele 250 seri.

    python scripts/h6_tam_sistem.py hesapla --workers 8        # cache/tam_sistem_dogrulama_v3.csv (kaldığı yerden sürer)
    python scripts/h6_tam_sistem.py ozet --out sonuclar/hafta6/h6_tam_sistem.txt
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
import h5_deney as h  # noqa: E402
from bestframe import datasets, features, pipeline, ranking  # noqa: E402
from bestframe.config import WORK_LONG_SIDE  # noqa: E402
from bestframe.imageio import read_image  # noqa: E402

CACHE = h.ROOT / "cache" / "tam_sistem_dogrulama_v3.csv"
KOSUL = ["jpeg70", "karisik", "yari", "jpeg30", "karisik_eski"]
FIELDS = ["kosul", "seri", "kare", "sira", "elendi", "yuz", "kisi", "kural", "cekimser"] + ranking.NAMES
_COMMON = features.common_side


def jpeg(img, q):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


def half(img):
    return cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


def distort(imgs, kosul, sid):
    if kosul.startswith("jpeg"):
        return [jpeg(i, int(kosul[4:])) for i in imgs]
    if kosul == "yari":
        return [half(i) for i in imgs]
    if kosul.startswith("karisik"):
        k = int(np.random.default_rng(sid).integers(len(imgs)))
        return [jpeg(half(i), 70) if j == k else i for j, i in enumerate(imgs)]
    return imgs


def run(kosul, sid, paths, model):
    cv2.setNumThreads(1)
    features.common_side = (lambda images: WORK_LONG_SIDE) if kosul == "karisik_eski" else _COMMON
    ks = sorted(paths)
    imgs = distort([read_image(paths[k]) for k in ks], kosul, sid)
    r = pipeline.process_images([paths[k] for k in ks], images=imgs, model=model, cluster=False)[0]
    return [{"kosul": kosul, "seri": sid, "kare": k, "sira": r.order.index(i), "elendi": r.eliminated.get(i, ""),
             "yuz": len(f.info["faces"]), "kisi": f.info["n_people"], "kural": int(r.rule),
             "cekimser": int(r.abstain), **f.feats} for i, (k, f) in enumerate(zip(ks, r.frames))]


def hesapla(a):
    tr, ptr = h.load("egitim")
    va, _ = h.load("dogrulama")
    w, sc = h.fit(tr, ptr, 3.0)
    model = {"features": ranking.NAMES, "weights": list(map(float, w)), "scales": sc, "trained": True,
             "abstain_prob": 0.515}
    paths = datasets.triage_series(h.PT.parent / "train_val_sinama2")
    sids = sorted(s for s in va if len(va[s]["idx"]) > 1)
    sub = sorted(np.random.default_rng(0).choice(sids, 250, replace=False).tolist())
    todo = [("temiz", s) for s in sids] + [(k, s) for k in KOSUL for s in sub]
    done = set()
    if CACHE.exists():
        with open(CACHE, encoding="utf-8") as f:
            done = {(r["kosul"], int(r["seri"])) for r in csv.DictReader(f)}
    todo = [t for t in todo if t not in done][: a.limit or None]
    print(f"{len(todo)} iş", flush=True)
    new = not CACHE.exists()
    with open(CACHE, "a", newline="", encoding="utf-8") as f, ProcessPoolExecutor(a.workers) as ex:
        wr = csv.DictWriter(f, FIELDS)
        if new:
            wr.writeheader()
        futs = [ex.submit(run, k, s, paths[s], model) for k, s in todo]
        for n, fu in enumerate(as_completed(futs), 1):
            wr.writerows(fu.result())
            f.flush()
            if n % 200 == 0:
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
    tr, ptr = h.load("egitim")
    w, sc = h.fit(tr, ptr, 3.0)
    model = {"weights": list(map(float, w)), "scales": sc}

    def bt_scores(rows):
        ks = sorted(rows)
        X = np.array([[float(rows[k][n]) for n in ranking.NAMES] for k in ks])
        return dict(zip(ks, ranking.series_scores(X, model)[0]))

    clean = data["temiz"]
    score = {s: bt_scores(v) for s, v in clean.items()}
    pairs = []
    for fn in h.PAIRS:
        for s, i, j, p, *_ in datasets.triage_pairs(fn):
            if s in clean and i in clean[s] and j in clean[s] and abs(p - 0.5) > 1e-9:
                c = clean[s]
                pairs.append((s, max(p, 1 - p) >= 0.7, (p > 0.5) == (int(c[i]["sira"]) < int(c[j]["sira"])),
                              (p > 0.5) == (score[s][i] > score[s][j]),
                              (p > 0.5) == (float(c[i]["sharp_lapvar"]) > float(c[j]["sharp_lapvar"])),
                              int(c[i]["kisi"]), int(c[i]["yuz"]) > 0 or int(c[j]["yuz"]) > 0))
    P = np.array(pairs, float)
    rng = np.random.default_rng(0)

    def ci(M, a_, b_):
        u, inv = np.unique(M[:, 0], return_inverse=True)
        n = np.bincount(inv)
        d = np.bincount(inv, M[:, a_] - M[:, b_])
        g = rng.integers(len(u), size=(5000, len(u)))
        return np.percentile(d[g].sum(1) / n[g].sum(1), [2.5, 97.5]) * 100

    L = [f"Photo Triage doğrulama: {len(clean)} seri, {len(P)} çift (eşit oylu çiftler hariç); model yalnızca eğitimde öğrenildi",
         f"{'alt küme':<28}{'seri':>5}{'çift':>6}{'tam hat':>9}{'yalnız BT':>10}{'netlik':>8}   tam hat − BT, tam hat − netlik (puan, %95 GA)"]
    for name, m in (("bütün seriler", P[:, 0] >= 0), ("yüzsüz çiftler", P[:, 6] == 0), ("tek kişilik seriler", P[:, 5] == 1),
                    ("grup serileri (≥ 2 kişi)", P[:, 5] >= 2)):
        for lab, mm in ((name, m), ("  uyum ≥ %70", m & (P[:, 1] == 1))):
            M = P[mm]
            c1, c2 = ci(M, 2, 3), ci(M, 2, 4)
            L.append(f"{lab:<28}{len(set(M[:, 0])):>5}{len(M):>6}{M[:, 2].mean():>9.1%}{M[:, 3].mean():>10.1%}{M[:, 4].mean():>8.1%}"
                     f"   {100 * (M[:, 2] - M[:, 3]).mean():+.1f} [{c1[0]:+.1f}, {c1[1]:+.1f}]  "
                     f"{100 * (M[:, 2] - M[:, 4]).mean():+.1f} [{c2[0]:+.1f}, {c2[1]:+.1f}]")
    top = lambda v: min(v, key=lambda k: int(v[k]["sira"]))  # noqa: E731
    L += ["", f"{'bozulma':<14}{'seri':>5}{'seçim değişimi':>16}{'%95 GA':>18}{'yalnız BT':>11}   (rastgele seçimde beklenen değişim)"]
    for k in KOSUL:
        d = data.get(k, {})
        if not d:
            continue
        ch = np.array([top(d[s]) != top(clean[s]) for s in d], float)
        cb = np.mean([max(bt_scores(d[s]).items(), key=lambda t: t[1])[0] != max(score[s].items(), key=lambda t: t[1])[0] for s in d])
        b = np.percentile(ch[rng.integers(len(ch), size=(5000, len(ch)))].mean(1), [2.5, 97.5])
        L.append(f"{k:<14}{len(d):>5}{ch.mean():>16.1%}{f'[{b[0]:.1%}, {b[1]:.1%}]':>18}{cb:>11.1%}   ({np.mean([1 - 1 / len(v) for v in d.values()]):.1%})")
    if "karisik" in data:   # küçültülen karenin seçilme oranı: adil karşılaştırmada temizdekine yakın olmalı
        for k in ("karisik", "karisik_eski"):
            d = data[k]
            small = {s: sorted(d[s])[int(np.random.default_rng(s).integers(len(d[s])))] for s in d}
            L.append(f"{k}: küçültülen kare birinci {np.mean([top(d[s]) == small[s] for s in d]):.1%}; "
                     f"aynı kare bozulmamış seride birinci {np.mean([top(clean[s]) == small[s] for s in d]):.1%}")
    txt = "\n".join(L)
    print(txt)
    out.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["hesapla", "ozet"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    {"hesapla": hesapla, "ozet": ozet}[a.cmd](a)
