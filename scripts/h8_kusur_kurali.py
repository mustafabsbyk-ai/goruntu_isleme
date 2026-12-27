"""Az pozlama ve gürültü kurallarının (bestframe/kusur.py) eşikleri ve etkisi.

  hesapla  eğitim ve doğrulama serilerinde hizalı parlaklık ve düz bölge gürültüsü; bozulma koşullarında 150 seri
  ozet     eşik tabloları (eşikler yalnızca eğitimde seçilir) ve doğrulamada kuralsız/kurallı tam sistem

Sınama serileri kullanılmaz. Ağırlıklar değişmez; doğrulamada yalnızca eğitimde öğrenilen ağırlıklar kullanılır.

    python scripts/h8_kusur_kurali.py hesapla
    python scripts/h8_kusur_kurali.py ozet --out sonuclar/hafta8/h8_kusur_kurali.txt
"""
import argparse
import csv
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h7_tam_sistem as ts  # noqa: E402
import h7_tercih_modeli as tm  # noqa: E402
from bestframe import config, datasets, features, kusur, ranking  # noqa: E402
from bestframe.imageio import read_image, resize_long, to_gray  # noqa: E402

CACHE = tm.h.ROOT / "cache" / "h8_kusur2.pkl"


def run(job):
    kosul, sid, paths = job
    cv2.setNumThreads(1)
    ks = sorted(paths)
    imgs = ts.bozul([read_image(paths[k]) for k in ks], kosul, sid, ks)
    side = features.common_side(imgs)
    return kosul, sid, ks, kusur.measure([to_gray(resize_long(i, side)) for i in imgs])


def hesapla(a):
    if CACHE.exists():
        sys.exit(f"{CACHE} zaten var")
    tr, va = (datasets.triage_series(tm.h.PT.parent / d) for d in ("train_val/train_val_imgs", "train_val_sinama2"))
    with open(ts.CACHE, encoding="utf-8") as f:
        sub = sorted({(r["kosul"], int(r["seri"])) for r in csv.DictReader(f)} - {("temiz", s) for s in va})
    jobs = [("egitim", s, p) for s, p in tr.items()] + [("temiz", s, p) for s, p in va.items()] + [(k, s, va[s]) for k, s in sub]
    out = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for kosul, sid, ks, m in ex.map(run, jobs, chunksize=8):
            out[kosul, sid] = (ks, m)
    CACHE.write_bytes(pickle.dumps(out))
    print(len(out), "seri")


def ozet(a):
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} zaten var")
    K = pickle.loads(CACHE.read_bytes())
    tr, ptr = tm.load("egitim")
    va, pva = tm.load("dogrulama")
    w, sc = tm.fit(tr, ptr, 100)
    # eğitimde Bradley-Terry doğruluğu iyimser olmasın: 10 katlı çapraz tahmin
    u = np.array(sorted(tr))
    fold = dict(zip(u.tolist(), (np.random.default_rng(0).permutation(len(u)) % 10).tolist()))
    ft = np.array([fold[p[0]] for p in ptr])
    mtr = np.zeros(len(ptr))
    for f in range(10):
        wf, sf = tm.fit({s: v for s, v in tr.items() if fold[s] != f}, [p for p in ptr if fold[p[0]] != f], 100)
        mtr[ft == f] = (tm.design(tr, ptr, sf)[0] @ wf)[ft == f]
    L = ["Uyum >= %70 çiftler: kusuru az olan karenin yeğlenme oranı / aynı çiftlerde Bradley-Terry (BT) doğruluğu", ""]
    for ad, kosul, c, P, m in (("eğitim (BT: çapraz tahmin)", "egitim", tr, ptr, mtr), ("doğrulama", "temiz", va, pva, tm.design(va, pva, sc)[0] @ w)):
        R = []
        for (s, i, j, pp, *_), mm in zip(P, m):
            if max(pp, 1 - pp) < .7:
                continue
            ks, q = K[kosul, s]
            a_, b_ = ks.index(c[s]["idx"][i]), ks.index(c[s]["idx"][j])
            v = q["pairs"].get((min(a_, b_), max(a_, b_)))
            sg = 1 if a_ < b_ else -1
            dn = q["noise"][a_] - q["noise"][b_]
            net = (q["sharp"][a_] - q["sharp"][b_]) * -np.sign(dn)
            R.append([pp > .5, (mm > 0) == (pp > .5), sg * v[0] if v else 0, sg * v[1] if v else 0, v[2] if v else 1,
                      v[3] if v else 1, q["clip"][a_] - q["clip"][b_], dn, net])
        A = np.array(R, float)
        y = A[:, 0] > 0
        L.append(ad)

        def satir(ad_, k, yon, q, t):
            if q.sum():
                L.append(f"  {ad_:<34}> {t:<5}{q.sum():>4} çift  {((A[q, k] * yon > 0) == y[q]).mean():>6.1%} / BT {A[q, 1].mean():.1%}")
        for ad_, k, lv, T in (("gölgelerde karanlık (durak)", 2, 4, (.25, .5, .75, 1, 1.25)), ("sahnenin tamamında karanlık", 3, 5, (.25, .35, .5, .75))):
            for t in T:
                satir(ad_, k, 1, (np.abs(A[:, k]) > t) & (A[:, lv] < config.DARK_RULE_LEVEL) & (A[:, 6] * np.sign(A[:, k]) < config.DARK_RULE_CLIP), t)
        for t in (.5, 1, 1.3, 2, 3):
            satir("düz bölge gürültüsü", 7, -1, (np.abs(A[:, 7]) > t) & (A[:, 8] >= -config.NOISE_SHARP_DROP), t)
        g = [max(q["noise"]) - min(q["noise"]) for (k, _), (ks, q) in K.items() if k == kosul and len(ks) > 1]
        if kosul == "egitim":
            olc = ranking.robust_scales({s: np.array(q["sharp"])[:, None] for (k, s), (_, q) in K.items() if k == kosul})
            L.append(f"  kaba ölçekli netliğin seri içi sağlam ölçeği (NOISE_SHARP_DROP): {olc[0]:.3f}")
        L += ["  seri içi gürültü açıklığı, %95 ve %99 dilimleri: " + " / ".join(f"{x:.2f}" for x in np.percentile(g, [95, 99])), ""]
    data = {}
    with open(ts.CACHE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            data.setdefault(r["kosul"], {}).setdefault(int(r["seri"]), {})[int(r["kare"])] = r
    yeni = tm.model_dict(w, sc)

    def karar(kosul, s, v, kural):
        ks = sorted(v)
        X = np.array([[float(v[k][n]) for n in ranking.ALL_NAMES] for k in ks])
        t = [int(v[k]["duzey"]) for k in ks] if v[ks[0]]["duzey"] != "" else None
        kk, m = K[kosul, s]
        assert kk == ks
        return ks, ranking.select(X, yeni, abstain_prob=.52, tiers=t, excluded=[v[k]["elendi"] == "1" for k in ks],
                                  defects=kusur.defects(m) if kural else None)
    S = {kr: {s: karar("temiz", s, v, kr) for s, v in data["temiz"].items()} for kr in (False, True)}
    D = {kr: {s: {ks[i]: -r for r, i in enumerate(o["order"])} for s, (ks, o) in S[kr].items()} for kr in S}
    P = [p for p in pva if p[0] in data["temiz"]]
    y, sid = np.array([p[3] for p in P]), np.array([p[0] for p in P])
    M = {kr: np.array([d[s][va[s]["idx"][i]] - d[s][va[s]["idx"][j]] for s, i, j, *_ in P]) for kr, d in D.items()}
    L.append(f"tam sistem, doğrulama ({len(data['temiz'])} seri)")
    for lab, ag in (("uyum >= %70", .7), ("tüm çiftler", 0.)):
        x, b, t, n = tm.compare(M[True], M[False], y, sid, ag)
        L.append(f"  {lab}: {n} çift  yeni kurallarla {x:.1%}  önceki {b:.1%}  fark {t}")
    cok = [s for s, (ks, _) in S[True].items() if len(ks) > 1]
    L.append(f"  kuralın etkilediği çok kareli seri: az pozlama {sum(any(S[True][s][1]['dark']) for s in cok)}, gürültü "
             f"{sum(any(S[True][s][1]['noisy']) for s in cok)}, gürültü nedeniyle iki kare önerisi "
             f"{sum(S[True][s][1]['noise_abstain'] for s in cok)} / {len(cok)}; birinci kare değişen "
             f"{sum(S[True][s][1]['order'][0] != S[False][s][1]['order'][0] for s in cok)}")
    L += ["", "bozulma: önerilen birinci karenin değiştiği seri oranı (yeni kurallarla [%95 GA] / önceki)"]
    for k in ts.KOSUL:
        x = {kr: np.array([karar(k, s, v, kr)[1]["order"][0] != S[kr][s][1]["order"][0] for s, v in data[k].items()], float) for kr in S}
        g = x[True][np.random.default_rng(0).integers(len(x[True]), size=(5000, len(x[True])))].mean(1)
        L.append(f"  {k:<10}{x[True].mean():.1%} [{np.percentile(g, 2.5):.1%}, {np.percentile(g, 97.5):.1%}] / {x[False].mean():.1%}")
    print("\n".join(L))
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["hesapla", "ozet"])
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    {"hesapla": hesapla, "ozet": ozet}[a.cmd](a)
