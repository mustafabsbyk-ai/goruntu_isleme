"""H5–H6: Photo Triage üzerinde Bradley–Terry eğitimi ve değerlendirme deneyleri.

Önce triage_features.py ile ölçüt önbelleklerini üretin. Alt komutlar:

  train       Ağırlıkları eğitim çiftlerinden öğrenir, weights.json'a yazar; test çiftlerinde
              rastgele / ilk kare / yalnızca netlik baz yöntemleriyle ve insan uyumu tavanıyla kıyaslar.
  ablation    Her ölçüt grubunu çıkarıp yeniden eğitir, test doğruluğundaki düşüşü raporlar.
  coverage    Risk–kapsam eğrisi (çekimser karar); %80 kapsamdaki doğruluk vs tam kapsam.
  robustness  σ=10 gürültü ve γ=0,7/1,5 altında seçim değişim oranı (hedef ≤ %25).
  night       Karanlık/gürültülü serilerde ham ve gürültü farkındalıklı Laplace kıyası.

Örnek:
  python scripts/eval_triage.py train --train-cache cache/train.csv --train-pairs D:/pt/train_pairlist.txt \
         --test-cache cache/test.csv --test-pairs D:/pt/test_pairlist.txt
  python scripts/eval_triage.py robustness --test-cache cache/test.csv \
         --perturbed cache/test_noise10.csv cache/test_gamma0.7.csv cache/test_gamma1.5.csv

Çift listesi sütunları varsayılanı: seri kareA kareB oranA sıraA sıraB (bkz. --pref-of, --cols).
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from bestframe import config, datasets, ranking  # noqa: E402

NAMES = ranking.NAMES


# ------------------------------------------------------------------ veri
def load_cache(path):
    rows = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[int(r["series"])].append(r)
    out = {}
    for sid, rs in rows.items():
        rs.sort(key=lambda r: int(r["idx"]))
        X = np.array([[float(r[n]) if r[n] not in ("", "nan") else math.nan for n in NAMES] for r in rs])
        out[sid] = {"idx": [int(r["idx"]) for r in rs], "X": X,
                    "raw": np.array([float(r["lapvar_raw"]) for r in rs]),
                    "bright": np.array([float(r.get("mean_brightness") or "nan") for r in rs])}
    return out


def load_pairs(path, cache, a):
    c = [int(x) for x in a.cols.split(",")]
    pairs = datasets.triage_pairs(path, *c[:4], pref_of=a.pref_of, col_rank_a=c[4], col_rank_b=c[5])
    out, skipped = [], 0
    for s, i, j, p, ra, rb in pairs:
        if s in cache and i in cache[s]["idx"] and j in cache[s]["idx"]:
            out.append((s, cache[s]["idx"].index(i), cache[s]["idx"].index(j), p, ra, rb))
        else:
            skipped += 1
    if skipped:
        print(f"  ({skipped} çift önbellekte olmadığından atlandı)")
    return out


def sanity(pairs):
    ok = [((p > 0.5) == (ra < rb)) for _, _, _, p, ra, rb in pairs
          if not math.isnan(ra) and abs(p - 0.5) > 1e-9 and ra != rb]
    if ok:
        r = float(np.mean(ok))
        print(f"  Sütun denetimi: tercih oranı ile sıra sütunlarının uyumu {r:.1%}"
              + ("" if r > 0.8 else "  <-- DÜŞÜK: --pref-of b ya da --cols ile sütunları düzeltin"))


def design(cache, pairs, scales):
    X = {s: v["X"] for s, v in cache.items()}
    return ranking.pair_diffs(X, [(s, i, j, p) for s, i, j, p, *_ in pairs], scales)


def acc_line(name, D, y, w, extra=None):
    a_all, n_all = ranking.pair_accuracy(D, y, w)
    a70, n70 = ranking.pair_accuracy(D, y, w, 0.7)
    print(f"  {name:<34}{a_all:>9.1%}{a70:>12.1%}" + (f"  {extra}" if extra else ""))
    return a_all, a70, n_all, n70


def baseline_scores(cache, pairs, kind, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for s, i, j, *_ in pairs:
        if kind == "random":
            out.append(rng.choice([-1.0, 1.0]))
        elif kind == "first":
            out.append(1.0 if cache[s]["idx"][i] < cache[s]["idx"][j] else -1.0)
        elif kind == "sharp_raw":
            out.append(cache[s]["raw"][i] - cache[s]["raw"][j])
        elif kind == "sharp_nr":
            k = NAMES.index("sharp_lapvar")
            out.append(cache[s]["X"][i, k] - cache[s]["X"][j, k])
    return np.array(out)[:, None]


# ------------------------------------------------------------- alt komutlar
def cmd_train(a):
    tr = load_cache(a.train_cache)
    te = load_cache(a.test_cache)
    print("Eğitim çiftleri:")
    ptr = load_pairs(a.train_pairs, tr, a)
    sanity(ptr)
    print("Test çiftleri:")
    pte = load_pairs(a.test_pairs, te, a)
    scales = ranking.robust_scales({s: v["X"] for s, v in tr.items()})
    Dtr, ytr = design(tr, ptr, scales)
    w = ranking.fit_bt(Dtr, ytr, l2=a.l2)
    Dte, yte = design(te, pte, scales)

    keep = np.abs(yte - 0.5) > 1e-9
    ceil = float(np.mean(np.maximum(yte, 1 - yte)[keep]))
    k70 = keep & (np.maximum(yte, 1 - yte) >= 0.7)
    ceil70 = float(np.mean(np.maximum(yte, 1 - yte)[k70])) if k70.any() else math.nan
    print(f"\n  {'yöntem':<34}{'tüm çiftler':>9}{'uyum≥%70':>12}")
    one = np.ones(1)
    res = {}
    for name, kind in [("rastgele", "random"), ("ilk kare", "first"),
                       ("yalnızca netlik (ham Laplace)", "sharp_raw"),
                       ("yalnızca netlik (gürültü fark.)", "sharp_nr")]:
        res[name] = acc_line(name, baseline_scores(te, pte, kind), yte, one)
    default = ranking.default_model()
    # varsayılan ağırlıkları eğitim ölçeğindeki z değerlerine çevir: w' = w * s_eğitim / s_varsayılan
    w0 = np.array(default["weights"]) * np.array(scales) / np.array(default["scales"])
    res["varsayılan ağırlıklar"] = acc_line("varsayılan ağırlıklar (eğitimsiz)", Dte, yte, w0)
    res["BT"] = acc_line("Bradley–Terry (eğitilmiş)", Dte, yte, w)
    print(f"  {'insan uyumu tavanı':<34}{ceil:>9.1%}{ceil70:>12.1%}")
    print(f"  çift sayısı: {int(keep.sum())} (uyum≥%70: {int(k70.sum())})")
    print("\nÖğrenilen ağırlıklar (z ölçeğinde):")
    for n, v in sorted(zip(NAMES, w), key=lambda t: -abs(t[1])):
        print(f"  {config.FEATURES[n][0]:<28}{v:+.3f}")
    model = {"features": NAMES, "weights": [float(x) for x in w], "scales": scales, "trained": True,
             "l2": a.l2, "test_accuracy": res["BT"][0], "test_accuracy_agree70": res["BT"][1]}
    ranking.save_model(model, a.weights)
    print(f"\nAğırlıklar yazıldı: {a.weights}")


def cmd_ablation(a):
    tr, te = load_cache(a.train_cache), load_cache(a.test_cache)
    ptr, pte = load_pairs(a.train_pairs, tr, a), load_pairs(a.test_pairs, te, a)
    scales = ranking.robust_scales({s: v["X"] for s, v in tr.items()})
    Dtr, ytr = design(tr, ptr, scales)
    Dte, yte = design(te, pte, scales)
    full = ranking.pair_accuracy(Dte, yte, ranking.fit_bt(Dtr, ytr, a.l2))[0]
    print(f"Tüm ölçütler: {full:.1%}\n{'grup':<14}{'çıkarılınca':>13}{'fark':>9}{'yalnız bu':>12}")
    for g, feats in config.FEATURE_GROUPS.items():
        m = np.array([0.0 if n in feats else 1.0 for n in NAMES])
        acc = ranking.pair_accuracy(Dte, yte, ranking.fit_bt(Dtr, ytr, a.l2, mask=m))[0]
        only = ranking.pair_accuracy(Dte, yte, ranking.fit_bt(Dtr, ytr, a.l2, mask=1 - m))[0]
        print(f"{g:<14}{acc:>13.1%}{acc - full:>+9.1%}{only:>12.1%}")


def cmd_coverage(a):
    te = load_cache(a.test_cache)
    pte = load_pairs(a.test_pairs, te, a)
    model = ranking.load_model(a.weights)
    D, y = design(te, pte, model["scales"])
    keep = np.abs(y - 0.5) > 1e-9
    D, y = D[keep], y[keep]
    margin = D @ np.array(model["weights"])
    conf = np.abs(ranking.sigmoid(margin) - 0.5)
    correct = (margin > 0) == (y > 0.5)
    order = np.argsort(-conf)
    covs = np.linspace(0.1, 1.0, 19)
    accs = [float(correct[order[: max(1, int(round(c * len(order))))]].mean()) for c in covs]
    print(f"{'kapsam':>8}{'doğruluk':>10}{'risk':>8}")
    for c, ac in zip(covs, accs):
        print(f"{c:>8.0%}{ac:>10.1%}{1 - ac:>8.1%}")
    a80, a100 = accs[list(np.round(covs, 2)).index(0.8)], accs[-1]
    print(f"\n%80 kapsam: {a80:.1%}  |  tam kapsam: {a100:.1%}  |  artış: {a80 - a100:+.1%}")
    thr = float(np.sort(conf)[::-1][int(0.8 * len(conf)) - 1]) + 0.5
    print(f"%80 kapsama karşılık gelen ABSTAIN_PROB ≈ {thr:.3f}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 3.5), dpi=150)
        ax.plot(covs, [1 - x for x in accs], marker="o", color="#2456a6")
        ax.set_xlabel("Kapsam")
        ax.set_ylabel("Risk (hata oranı)")
        ax.set_title("Risk–kapsam eğrisi")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(a.plot)
        print(f"Grafik: {a.plot}")
    except ImportError:
        pass


def top_choice(cache, model):
    out = {}
    for s, v in cache.items():
        out[s] = v["idx"][ranking.select(v["X"], model, abstain_prob=0)["best"][0]]
    return out


def cmd_robustness(a):
    model = ranking.load_model(a.weights)
    base_cache = load_cache(a.test_cache)
    base = top_choice(base_cache, model)
    print(f"{'bozulma':<28}{'seri':>6}{'değişim oranı':>16}")
    for p in a.perturbed:
        pert = top_choice(load_cache(p), model)
        common = [s for s in base if s in pert and len(base_cache[s]["idx"]) > 1]
        rate = float(np.mean([base[s] != pert[s] for s in common])) if common else math.nan
        print(f"{Path(p).stem:<28}{len(common):>6}{rate:>16.1%}")


def cmd_night(a):
    te = load_cache(a.test_cache)
    pte = load_pairs(a.test_pairs, te, a)
    model = ranking.load_model(a.weights)
    dark = {s for s, v in te.items() if np.nanmedian(v["bright"]) < config.DARK_MEAN
            or np.nanmedian(v["X"][:, NAMES.index("noise_sigma")]) > a.noise_thr}
    sub = [p for p in pte if p[0] in dark]
    print(f"Karanlık/gürültülü seri: {len(dark)}, çift: {len(sub)}")
    if not sub:
        return
    D, y = design(te, sub, model["scales"])
    one = np.ones(1)
    print(f"  {'yöntem':<34}{'tüm çiftler':>9}{'uyum≥%70':>12}")
    acc_line("ham Laplace", baseline_scores(te, sub, "sharp_raw"), y, one)
    acc_line("gürültü farkındalıklı Laplace", baseline_scores(te, sub, "sharp_nr"), y, one)
    acc_line("tam model", D, y, np.array(model["weights"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "ablation", "coverage", "robustness", "night"])
    ap.add_argument("--train-cache")
    ap.add_argument("--train-pairs")
    ap.add_argument("--test-cache")
    ap.add_argument("--test-pairs")
    ap.add_argument("--perturbed", nargs="*", default=[])
    ap.add_argument("--weights", default=str(config.WEIGHTS_FILE_BASE))
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--pref-of", choices=["a", "b"], default="a")
    ap.add_argument("--cols", default="0,1,2,3,4,5",
                    help="seri,kareA,kareB,oran,sıraA,sıraB sütun indisleri")
    ap.add_argument("--plot", default="risk_kapsam.png")
    ap.add_argument("--noise-thr", type=float, default=4.0)
    a = ap.parse_args()
    {"train": cmd_train, "ablation": cmd_ablation, "coverage": cmd_coverage,
     "robustness": cmd_robustness, "night": cmd_night}[a.cmd](a)


if __name__ == "__main__":
    main()
