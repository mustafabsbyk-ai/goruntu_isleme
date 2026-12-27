"""Tercih ölçütleriyle genişletilmiş Bradley–Terry modeli.

  secim   eğitimde öğrenir, L2 cezasını ve çekimser eşiği doğrulamada seçer; ayrıca 1.795 seride 10 katlı çapraz
          doğrulama verir. Ölçüt kümesi bu 1.795 seride belirlendiğinden doğrulama sonucu iyimser olabilir.
  yaz     seçilen ayarla eğitim+doğrulamada öğrenir, ağırlıkları yazar (varsa yazmaz)

    python scripts/h7_tercih_modeli.py secim --out sonuclar/hafta7/h7_tercih_secim.txt
    python scripts/h7_tercih_modeli.py yaz --l2 100 --abstain 0.52
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h5_deney as h  # noqa: E402
from bestframe import config, ranking  # noqa: E402

ALL = ranking.ALL_NAMES
SIGNS = [math.copysign(1, ranking.LABELS[n][1]) for n in ALL]


def load(part):
    """h5_deney.load + tercih ölçütleri (ALL_NAMES sütun sırası)."""
    c, p = h.load(part)
    with open(h.ROOT / "cache" / f"tercih3_{part}.csv", encoding="utf-8") as f:
        E = {(int(r["series"]), int(r["idx"])): [float(r[n]) if r[n] not in ("", "nan") else math.nan
                                                 for n in config.EXTRA_FEATURES] for r in csv.DictReader(f)}
    return {s: {**v, "X": np.c_[v["X"], np.array([E[s, i] for i in v["idx"]])]} for s, v in c.items()}, p


def design(cache, pairs, scales):
    return h.et.design(cache, pairs, scales)


def fit(cache, pairs, l2):
    sc = ranking.robust_scales({s: v["X"] for s, v in cache.items()})
    D, y = design(cache, pairs, sc)
    return ranking.fit_signed(D, y, SIGNS, l2), sc


def model_dict(w, sc, **kw):
    return {"features": ALL, "weights": [float(x) for x in w], "scales": [float(x) for x in sc], "trained": True,
            "renormalize": False, **kw}


def hits(m, y):
    return np.where(m == 0, 0.5, ((m > 0) == (y > 0.5)).astype(float))


def compare(m, base, y, sid, agree, n=5000):
    """Doğruluklar ve farkın seri düzeyinde önyükleme %95 GA'sı."""
    q = (np.abs(y - .5) > 1e-9) & (np.maximum(y, 1 - y) >= agree)
    a, b = hits(m[q], y[q]), hits(base[q], y[q])
    u, inv = np.unique(sid[q], return_inverse=True)
    c, t = np.bincount(inv), np.bincount(inv, a - b)
    g = np.random.default_rng(0).integers(len(u), size=(n, len(u)))
    lo, hi = np.percentile(t[g].sum(1) / c[g].sum(1), [2.5, 97.5]) * 100
    return a.mean(), b.mean(), f"{100 * (a - b).mean():+.1f} [{lo:+.1f}, {hi:+.1f}]", int(q.sum())


def raw_margin(cache, pairs):
    return np.array([cache[s]["raw"][i] - cache[s]["raw"][j] for s, i, j, *_ in pairs])


def base_fit(cache, pairs):
    return h.fit({s: {**v, "X": v["X"][:, :10]} for s, v in cache.items()}, pairs, 3.0)


def base_margin(cache, pairs, w, sc):
    return design({s: {**v, "X": v["X"][:, :10]} for s, v in cache.items()}, pairs, sc)[0] @ w


def rows(L, ad, m, others, y, sid):
    for lab, ag in (("tüm çiftler", 0.0), ("uyum ≥ %70", 0.7)):
        for on, om in others.items():
            a, b, t, n = compare(m, om, y, sid, ag)
            L.append(f"  {ad:<14}{lab:<13}{n:>6} çift  genişletilmiş {a:.1%}  {on} {b:.1%}  fark {t}")


def cmd_secim(a):
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} zaten var")
    tr, ptr = load("egitim")
    va, pva = load("dogrulama")
    w0, sc0 = base_fit(tr, ptr)
    b, raw = base_margin(va, pva, w0, sc0), raw_margin(va, pva)
    sid = np.array([p[0] for p in pva])
    L, best = ["L2 taraması (eğitim → doğrulama)"], None
    for l2 in (3, 10, 30, 100, 300, 1000):
        w, sc = fit(tr, ptr, l2)
        D, y = design(va, pva, sc)
        x = h.acc(D, y, w, .7)[0]
        L.append(f"  L2 {l2:>5}: tüm {h.acc(D, y, w)[0]:.1%}, ≥%70 {x:.1%}, ölçüt {int((w != 0).sum())}")
        if best is None or x > best[1] + 1e-12:
            best = (l2, x)
    w, sc = fit(tr, ptr, best[0])
    D, y = design(va, pva, sc)
    m = D @ w
    L += [f"seçilen L2: {best[0]}", "", "ağırlıklar (eğitim)"]
    L += [f"  {ranking.LABELS[n][0]:<32}{v:+.3f}" for n, v in sorted(zip(ALL, w), key=lambda t: -abs(t[1])) if v]
    L += ["çıkarılanlar (işaret tutarsız): " + ", ".join(ranking.LABELS[n][0] for n, v in zip(ALL, w) if not v), "", "doğrulama"]
    rows(L, "", m, {"ilk model": b, "ham netlik": raw}, y, sid)
    model = model_dict(w, sc)
    P = sorted((ranking.select(v["X"], model)["prob"] for v in va.values() if len(v["idx"]) > 1), reverse=True)
    q = np.abs(y - .5) > 1e-9
    conf = np.sort(ranking.sigmoid(np.abs(m[q])))[::-1]
    thr = float(conf[int(round(.8 * len(conf))) - 1])
    o = np.argsort(-np.abs(m[q]))
    k = int(round(.8 * len(o)))
    H = hits(m[q], y[q])[o]
    L += [f"%80 çift kapsamına karşılık gelen çekimser eşik: {thr:.3f}; doğruluk {H.mean():.1%} → {H[:k].mean():.1%}",
          f"bu eşikte tek kare önerilen seri oranı: {np.mean(np.array(P) >= thr):.1%}", "", "10 katlı çapraz doğrulama (eğitim+doğrulama)"]
    full, pf = h.merge((tr, ptr), (va, pva))
    u = np.array(sorted(full))
    fold = dict(zip(u.tolist(), (np.random.default_rng(0).permutation(len(u)) % 10).tolist()))
    M, B, Y, S, R = [], [], [], [], []
    for f in range(10):
        A, pa = {s: v for s, v in full.items() if fold[s] != f}, [p for p in pf if fold[p[0]] != f]
        T, pt = {s: v for s, v in full.items() if fold[s] == f}, [p for p in pf if fold[p[0]] == f]
        w, sc = fit(A, pa, best[0])
        D, y = design(T, pt, sc)
        M.append(D @ w), Y.append(y), S.append([p[0] for p in pt]), R.append(raw_margin(T, pt))
        B.append(base_margin(T, pt, *base_fit(A, pa)))
    rows(L, "", np.concatenate(M), {"ilk model": np.concatenate(B), "ham netlik": np.concatenate(R)}, np.concatenate(Y), np.concatenate(S))
    print("\n".join(L))
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


def cmd_yaz(a):
    out = Path(a.weights)
    if out.exists():
        sys.exit(f"{out} zaten var")
    c, p = h.merge(load("egitim"), load("dogrulama"))
    w, sc = fit(c, p, a.l2)
    ranking.save_model(model_dict(w, sc, l2=a.l2, abstain_prob=a.abstain, egitim="Photo Triage eğitim+doğrulama (1.795 seri)"), out)
    print({n: round(float(v), 3) for n, v in zip(ALL, w) if v})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["secim", "yaz"])
    ap.add_argument("--out", default="")
    ap.add_argument("--l2", type=float, default=100)
    ap.add_argument("--abstain", type=float, default=0.52)
    ap.add_argument("--weights", default=str(config.WEIGHTS_FILE))
    a = ap.parse_args()
    {"secim": cmd_secim, "yaz": cmd_yaz}[a.cmd](a)
