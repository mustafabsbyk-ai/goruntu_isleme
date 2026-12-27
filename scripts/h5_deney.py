"""H5–H6: sabit bölme (h5_bolme.py) üzerinde Bradley–Terry eğitimi ve değerlendirme deneyleri.

Bölümler: eğitim (995 seri), doğrulama (800), sınama (800). Kurallar:
  * L2 cezası ve çekimser karar eşiği yalnızca doğrulamada seçilir (eğitimde öğren, doğrulamada ölç).
  * Seçilen ayarla model eğitim+doğrulama üzerinde yeniden eğitilir.
  * Sınama serileri yalnızca `sinama` alt komutunda, bir kez ölçülür.

Alt komutlar:
  secim     L2 taraması (eğitim → doğrulama) ve doğrulamada çekimser eşik seçimi
  sinama    son model: eğitim+doğrulama ile eğit, sınamada baz yöntemler, insan tavanı, risk–kapsam,
            ablasyon, gece serileri; ağırlıkları --weights dosyasına yazar (varsa yazmaz)
  dayaniklilik  sınama serilerinin bozulmuş önbelleklerinde seçim değişim oranı

    python scripts/h5_deney.py secim
    python scripts/h5_deney.py sinama --l2 1 --abstain 0.6 --weights weights.json --plot sonuclar/h5/risk_kapsam.png
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from bestframe import config, datasets, ranking  # noqa: E402
import eval_triage as et  # noqa: E402

NAMES = ranking.NAMES
ROOT = Path(__file__).resolve().parent.parent
PT = ROOT.parent / "veri" / "phototriage" / "train_val"
CACHES = {"egitim": ROOT / "cache" / "pt_kume1_995.csv",
          "dogrulama": ROOT / "cache" / "pt_sinama2_800.csv",
          "sinama": ROOT / "cache" / "pt_sinama3_800.csv"}
PAIRS = [PT / "train_pairlist.txt", PT / "val_pairlist.txt"]
L2_GRID = [0.01, 0.1, 1, 3, 10, 30, 100, 300, 1000]


def load(part, cache_path=None):
    cache = et.load_cache(cache_path or CACHES[part])
    pairs = []
    for f in PAIRS:
        for s, i, j, p, ra, rb in datasets.triage_pairs(f):
            if s in cache and i in cache[s]["idx"] and j in cache[s]["idx"]:
                pairs.append((s, cache[s]["idx"].index(i), cache[s]["idx"].index(j), p, ra, rb))
    return cache, pairs


def merge(*parts):
    cache, pairs = {}, []
    for c, p in parts:
        assert not (set(cache) & set(c)), "bölümler çakışıyor"
        cache.update(c)
        pairs += p
    return cache, pairs


def acc(D, y, w, agree=0.0):
    return ranking.pair_accuracy(D, y, np.asarray(w, float), agree)


def fit(cache, pairs, l2, mask=None):
    scales = ranking.robust_scales({s: v["X"] for s, v in cache.items()})
    D, y = et.design(cache, pairs, scales)
    return ranking.fit_bt(D, y, l2=l2, mask=mask), scales


def confidence_curve(D, y, w):
    keep = np.abs(y - 0.5) > 1e-9
    D, y = D[keep], y[keep]
    m = D @ w
    conf = np.abs(ranking.sigmoid(m) - 0.5)
    correct = np.where(m == 0, 0.5, ((m > 0) == (y > 0.5)).astype(float))
    order = np.argsort(-conf, kind="stable")
    return conf[order], correct[order]


def series_abstain(cache, pairs, w, scales, thr):
    """Seri düzeyinde çekimser karar: P(1. ≻ 2.) < thr ise seri için karar verilmez.

    Seri düzeyi doğruluk: modelin seçtiği kare, insanların BT sıralamasında (sıra sütunu) birinci mi.
    """
    rank = {}
    for s, i, j, p, ra, rb in pairs:
        rank.setdefault(s, {})[i] = ra
        rank[s][j] = rb
    model = {"weights": list(w), "scales": scales}
    rows = []
    for s, v in cache.items():
        if s not in rank or len(v["idx"]) < 2:
            continue
        r = ranking.select(v["X"], model, abstain_prob=thr)
        best = r["order"][0]
        human_best = min(rank[s], key=rank[s].get)
        rows.append((r["prob"], best == human_best, r["abstain"], len(v["idx"])))
    return rows


def cmd_secim(a):
    tr, ptr = load("egitim")
    va, pva = load("dogrulama")
    print(f"eğitim: {len(tr)} seri, {len(ptr)} çift | doğrulama: {len(va)} seri, {len(pva)} çift\n")
    et.sanity(ptr)
    print(f"\n{'L2':>8}{'doğr. tüm':>11}{'doğr. ≥%70':>12}{'eğit. ≥%70':>12}")
    best = None
    for l2 in L2_GRID:
        w, sc = fit(tr, ptr, l2)
        Dv, yv = et.design(va, pva, sc)
        Dt, yt = et.design(tr, ptr, sc)
        a_all, a70 = acc(Dv, yv, w)[0], acc(Dv, yv, w, 0.7)[0]
        print(f"{l2:>8g}{a_all:>11.1%}{a70:>12.1%}{acc(Dt, yt, w, 0.7)[0]:>12.1%}")
        if best is None or a70 > best[1] + 1e-12:
            best = (l2, a70)
    print(f"\nSeçilen L2 (doğrulamada en yüksek ≥%70 doğruluğu; eşitlikte küçük olan): {best[0]:g}")

    w, sc = fit(tr, ptr, best[0])
    Dv, yv = et.design(va, pva, sc)
    conf, corr = confidence_curve(Dv, yv, w)
    n = len(conf)
    print(f"\nDoğrulamada çift düzeyi risk–kapsam (L2={best[0]:g}):")
    for c in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
        k = max(1, int(round(c * n)))
        print(f"  kapsam {c:>4.0%}: doğruluk {corr[:k].mean():.1%}")
    thr80 = float(conf[int(round(0.8 * n)) - 1]) + 0.5
    print(f"%80 kapsama karşılık gelen çekimser eşik (P(i ≻ j)): {thr80:.3f}")

    print("\nDoğrulamada seri düzeyi çekimser karar (en iyi kare insanların birincisi mi):")
    print(f"{'eşik':>6}{'kapsam':>9}{'doğruluk':>10}")
    for thr in (0.5, 0.55, 0.6, thr80, 0.65, 0.7):
        rows = series_abstain(va, pva, w, sc, thr)
        dec = [r for r in rows if not r[2]]
        print(f"{thr:>6.3f}{len(dec) / len(rows):>9.1%}{np.mean([r[1] for r in dec]):>10.1%}")


def baselines(cache, pairs, D, y, w, w0):
    one = np.ones(1)
    out = []
    for name, kind in [("rastgele", "random"), ("ilk kare", "first"),
                       ("yalnızca netlik (ham Laplace)", "sharp_raw"),
                       ("yalnızca netlik (gürültü fark.)", "sharp_nr")]:
        B = et.baseline_scores(cache, pairs, kind)
        if kind == "random":  # tek tohum yerine 100 tohumun ortalaması
            r = [acc(et.baseline_scores(cache, pairs, kind, seed=k), y, one, 0.7)[0] for k in range(100)]
            ra = [acc(et.baseline_scores(cache, pairs, kind, seed=k), y, one)[0] for k in range(100)]
            out.append((name, float(np.mean(ra)), float(np.mean(r))))
            continue
        out.append((name, acc(B, y, one)[0], acc(B, y, one, 0.7)[0]))
    out.append(("varsayılan ağırlıklar (eğitimsiz)", acc(D, y, w0)[0], acc(D, y, w0, 0.7)[0]))
    out.append(("Bradley–Terry (eğitilmiş)", acc(D, y, w)[0], acc(D, y, w, 0.7)[0]))
    return out


def bootstrap_diff(cache, pairs, D, y, w, B_other, n=2000, seed=0):
    """Seri düzeyinde yeniden örnekleme ile BT − baz farkının %95 güven aralığı (≥%70 çiftler)."""
    keep = (np.abs(y - 0.5) > 1e-9) & (np.maximum(y, 1 - y) >= 0.7)
    sids = np.array([p[0] for p in pairs])[keep]
    def hits(score):
        m = score[keep]
        return np.where(m == 0, 0.5, ((m > 0) == (y[keep] > 0.5)).astype(float))
    h1, h2 = hits(D @ w), hits(B_other[:, 0])
    uniq = np.unique(sids)
    idx = {s: np.where(sids == s)[0] for s in uniq}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        pick = np.concatenate([idx[s] for s in rng.choice(uniq, len(uniq))])
        diffs.append(h1[pick].mean() - h2[pick].mean())
    return float(np.mean(h1) - np.mean(h2)), np.percentile(diffs, [2.5, 97.5])


def cmd_sinama(a):
    tr = merge(load("egitim"), load("dogrulama"))
    te, pte = load("sinama")
    w, sc = fit(*tr, a.l2)
    D, y = et.design(te, pte, sc)
    default = ranking.default_model()
    w0 = np.array(default["weights"]) * np.array(sc) / np.array(default["scales"])
    keep = np.abs(y - 0.5) > 1e-9
    k70 = keep & (np.maximum(y, 1 - y) >= 0.7)
    print(f"Eğitim+doğrulama: {len(tr[0])} seri, {len(tr[1])} çift | sınama: {len(te)} seri, "
          f"{int(keep.sum())} çift (≥%70: {int(k70.sum())}); L2 = {a.l2:g}\n")
    print(f"  {'yöntem':<36}{'tüm çiftler':>12}{'uyum≥%70':>11}")
    for name, x, x70 in baselines(te, pte, D, y, w, w0):
        print(f"  {name:<36}{x:>12.1%}{x70:>11.1%}")
    ceil = float(np.mean(np.maximum(y, 1 - y)[keep]))
    ceil70 = float(np.mean(np.maximum(y, 1 - y)[k70]))
    print(f"  {'insan uyumu tavanı':<36}{ceil:>12.1%}{ceil70:>11.1%}")

    print("\nBT − baz farkı (≥%70 çiftler, seri düzeyinde 2000 yeniden örnekleme, %95 GA):")
    for name, kind in [("ilk kare", "first"), ("yalnızca netlik (ham Laplace)", "sharp_raw"),
                       ("yalnızca netlik (gürültü fark.)", "sharp_nr")]:
        d, ci = bootstrap_diff(te, pte, D, y, w, et.baseline_scores(te, pte, kind))
        print(f"  {name:<36}{d:>+8.1%}   [{ci[0]:+.1%}, {ci[1]:+.1%}]")

    print("\nÖğrenilen ağırlıklar (z ölçeğinde; pozitif: değer arttıkça kare daha çok tercih edilir):")
    for n_, v in sorted(zip(NAMES, w), key=lambda t: -abs(t[1])):
        print(f"  {config.FEATURES[n_][0]:<28}{v:+.3f}   (varsayılan işaret {config.FEATURES[n_][1]:+.2f})")

    # --- H6: risk–kapsam (çift düzeyi)
    conf, corr = confidence_curve(D, y, w)
    n = len(conf)
    covs = np.round(np.linspace(0.1, 1.0, 19), 2)
    accs = [float(corr[: max(1, int(round(c * n)))].mean()) for c in covs]
    a80, a100 = accs[list(covs).index(0.8)], accs[-1]
    print(f"\nRisk–kapsam (çift düzeyi, sınama): %80 kapsam {a80:.1%}, tam kapsam {a100:.1%}, "
          f"artış {100 * (a80 - a100):+.1f} puan")
    # seri düzeyi, doğrulamada seçilen eşikle
    rows = series_abstain(te, pte, w, sc, a.abstain)
    dec = [r for r in rows if not r[2]]
    allacc = np.mean([r[1] for r in rows])
    print(f"Seri düzeyi (eşik {a.abstain:.3f}, doğrulamada seçildi): kapsam {len(dec) / len(rows):.1%}, "
          f"doğruluk {np.mean([r[1] for r in dec]):.1%} (tam kapsam {allacc:.1%}); "
          f"çekimser serilerde iki kare önerilir")
    pair_rows = [r for r in rows if r[3] == 2]
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        Path(a.plot).parent.mkdir(parents=True, exist_ok=True)
        if Path(a.plot).exists():
            print(f"{a.plot} zaten var; grafik yazılmadı.")
        else:
            fig, ax = plt.subplots(figsize=(4.6, 3.0), dpi=200)
            ax.plot(covs, [100 * x for x in accs], marker="o", ms=3, color="#2456a6", label="Bradley–Terry")
            ax.axhline(100 * a100, color="#888", ls="--", lw=1, label="tam kapsam")
            ax.axvline(0.8, color="#c44", ls=":", lw=1)
            ax.set_xlabel("Kapsam (karar verilen çift oranı)")
            ax.set_ylabel("Doğruluk (%)")
            ax.grid(alpha=0.3)
            ax.legend(frameon=False, fontsize=8)
            fig.tight_layout()
            fig.savefig(a.plot)
            print(f"Grafik: {a.plot}")

    # --- H6: ablasyon
    print(f"\nAblasyon (sınama, ≥%70 çiftler; tüm ölçütler {acc(D, y, w, 0.7)[0]:.1%}):")
    print(f"  {'grup':<14}{'çıkarılınca':>13}{'fark':>9}{'yalnız bu':>12}")
    Dtr, ytr = et.design(*tr, sc)
    full = acc(D, y, w, 0.7)[0]
    for g, feats in config.FEATURE_GROUPS.items():
        m = np.array([0.0 if n_ in feats else 1.0 for n_ in NAMES])
        wa = ranking.fit_bt(Dtr, ytr, l2=a.l2, mask=m) * m
        wo = ranking.fit_bt(Dtr, ytr, l2=a.l2, mask=1 - m) * (1 - m)
        x, xo = acc(D, y, wa, 0.7)[0], acc(D, y, wo, 0.7)[0]
        print(f"  {g:<14}{x:>13.1%}{100 * (x - full):>+8.1f}p{xo:>12.1%}")

    # --- gece / gürültülü seriler
    dark = {s for s, v in te.items() if np.nanmedian(v["bright"]) < config.DARK_MEAN
            or np.nanmedian(v["X"][:, NAMES.index("noise_sigma")]) > 4.0}
    sub = [p for p in pte if p[0] in dark]
    if sub:
        Ds, ys = et.design(te, sub, sc)
        one = np.ones(1)
        print(f"\nKaranlık/gürültülü sınama serileri: {len(dark)} seri, {len(sub)} çift")
        for name, B in [("ham Laplace", et.baseline_scores(te, sub, "sharp_raw")),
                        ("gürültü farkındalıklı Laplace", et.baseline_scores(te, sub, "sharp_nr"))]:
            print(f"  {name:<34}{acc(B, ys, one)[0]:>8.1%}{acc(B, ys, one, 0.7)[0]:>9.1%}")
        print(f"  {'Bradley–Terry':<34}{acc(Ds, ys, w)[0]:>8.1%}{acc(Ds, ys, w, 0.7)[0]:>9.1%}")

    # --- hata analizi: BT'nin ≥%70 çiftlerde yanıldığı durumlarda en büyük katkı farkı
    Z = {s: ranking.relative(v["X"], sc) for s, v in te.items()}
    cnt, tot = {}, 0
    for (s, i, j, p, *_), yy in zip(pte, y):
        if abs(p - 0.5) < 1e-9 or max(p, 1 - p) < 0.7:
            continue
        d = np.nan_to_num(Z[s][i] - Z[s][j]) * w
        if (d.sum() > 0) != (p > 0.5):
            tot += 1
            k = int(np.argmax(np.abs(d)))
            cnt[NAMES[k]] = cnt.get(NAMES[k], 0) + 1
    print(f"\nHata analizi: ≥%70 çiftlerde {tot} yanlış karar; kararı en çok belirleyen ölçüt:")
    for k, v in sorted(cnt.items(), key=lambda t: -t[1]):
        print(f"  {config.FEATURES[k][0]:<28}{v:>5}  ({v / tot:.0%})")

    if a.weights:
        if Path(a.weights).exists():
            print(f"\n{a.weights} zaten var; ağırlıklar yazılmadı.")
        else:
            ranking.save_model({"features": NAMES, "weights": [float(x) for x in w], "scales": sc,
                                "trained": True, "l2": a.l2, "abstain_prob": a.abstain,
                                "egitim": "Photo Triage eğitim+doğrulama (1.795 seri)",
                                "test_accuracy": acc(D, y, w)[0],
                                "test_accuracy_agree70": acc(D, y, w, 0.7)[0]}, a.weights)
            print(f"\nAğırlıklar yazıldı: {a.weights}")


def cmd_dayaniklilik(a):
    model = ranking.load_model(a.weights)
    base_cache = et.load_cache(CACHES["sinama"])
    base = et.top_choice(base_cache, model)
    print(f"{'bozulma':<28}{'seri':>6}{'değişim oranı':>16}   (hedef ≤ %25; tek kareli seriler hariç)")
    for p in a.perturbed:
        pert = et.top_choice(et.load_cache(p), model)
        common = [s for s in base if s in pert and len(base_cache[s]["idx"]) > 1]
        rate = float(np.mean([base[s] != pert[s] for s in common]))
        # şans düzeyi: rastgele seçimde değişim olasılığı 1 − 1/n
        chance = float(np.mean([1 - 1 / len(base_cache[s]["idx"]) for s in common]))
        print(f"{Path(p).stem:<28}{len(common):>6}{rate:>16.1%}   (rastgele seçimde {chance:.1%})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["secim", "sinama", "dayaniklilik"])
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--abstain", type=float, default=config.ABSTAIN_PROB)
    ap.add_argument("--weights", default="")
    ap.add_argument("--plot", default="")
    ap.add_argument("--perturbed", nargs="*", default=[])
    a = ap.parse_args()
    {"secim": cmd_secim, "sinama": cmd_sinama, "dayaniklilik": cmd_dayaniklilik}[a.cmd](a)


if __name__ == "__main__":
    main()
