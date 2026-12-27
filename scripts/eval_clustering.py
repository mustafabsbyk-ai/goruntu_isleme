"""H2: Karıştırılmış Photo Triage serilerinin yeniden kümelenmesi (hedef küme saflığı ≥ %90).

Her denemede rastgele K seri seçilir, kareleri karıştırılır, kümelenir; saflık ve ters saflık
(bütünlük) raporlanır. --sweep ile kesme eşiği taranır.

--tune-frac verilirse seriler iki ayrık kümeye bölünür: eşik ayarlama kümesinde seçilir, sonuç
yalnızca hiç görülmemiş sınama serilerinde raporlanır. Varsayılan seçim kuralı, ayarlamada
saflığı hedefin (%90) üstünde tutan en büyük eşiktir: farklı sahneleri birleştirmek (yanlış karenin
silinmesini önermek) bir seriyi bölmekten daha zararlı olduğundan saflık kısıt, ters saflık
büyütülen nicelik olarak ele alınır. --select f ile F ölçütü kullanılabilir.

    python scripts/eval_clustering.py --images D:/veri/phototriage/test --series 40 --trials 10 --sweep
    python scripts/eval_clustering.py --images D:/veri/phototriage/test --tune-frac 0.5 --csv sonuc.csv
    python scripts/eval_clustering.py --images D:/veri/phototriage/test --fit-adaptive 10 20 40 70 100 150 200 300 \
        --trials 20 --target 0.93 --grid 0.40 0.60 0.01          # uyarlanır eşik kuralının uydurulması
    python scripts/eval_clustering.py --images <sınama> --series 100 --trials 20 --thresholds 0.52 --adaptive
"""
import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from bestframe import clustering, config, datasets  # noqa: E402
from bestframe.imageio import read_image, resize_long  # noqa: E402

SWEEP = np.round(np.arange(0.15, 0.625, 0.05), 2)


ADAPTIVE = "uyarlanır"   # eşik listesinde bu değer: eşik her denemede kare sayısından hesaplanır


def _descriptor(p):
    # tanımlayıcı kendi çalışma boyutuna kendisi küçültür (v3'te SIFT için 480 px gerekir)
    return clustering.descriptor(resize_long(read_image(p), 1024))


def _init_method(method):
    config.CLUSTER_METHOD = method


def full_distances(series, sids, workers):
    """Havuzdaki tüm karelerin uzaklık matrisi, bir kez ve paralel hesaplanır.

    Uzaklıklar kare çiftine bağlıdır (karışımdaki diğer karelerden bağımsızdır); bu yüzden her
    denemenin matrisi bu matrisin alt matrisidir ve deneme başına yeniden hesaplamakla aynı sonucu verir.
    """
    paths = [p for s in sids for p in series[s].values()]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers, initializer=_init_method, initargs=(config.CLUSTER_METHOD,)) as pool:
            descs = pool.map(_descriptor, paths, chunksize=8)
    else:
        descs = [_descriptor(p) for p in paths]
    print(f"tanımlayıcılar hazır ({len(paths)} kare); uzaklık matrisi hesaplanıyor", file=sys.stderr)
    D = clustering.distance_matrix(descs, workers=workers)
    return D, {p: i for i, p in enumerate(paths)}


def run_trials(series, sids, n_series, trials, thresholds, rng, cache, tag):
    """Her eşik için deneme başına (saflık, ters saflık, küme sayısı, gerçek seri sayısı,
    kullanılan eşik, kare sayısı). cache = (tüm karelerin uzaklık matrisi, yol → sıra)."""
    Dall, index = cache
    results = {t: [] for t in thresholds}
    for trial in range(trials):
        pick = rng.choice(sids, size=min(n_series, len(sids)), replace=False)
        items = [(s, p) for s in pick for p in series[s].values()]
        rng.shuffle(items)
        truth = [s for s, _ in items]
        ix = np.array([index[p] for _, p in items])
        D = Dall[np.ix_(ix, ix)]
        merges = clustering.linkage_merges(D)      # birleşmeler bir kez; her eşikte yeniden kullanılır
        for t in thresholds:
            tt = clustering.adaptive_threshold(len(items)) if t == ADAPTIVE else t
            lab = clustering.labels_from_merges(merges, len(items), tt)
            results[t].append((clustering.purity(lab, truth), clustering.inverse_purity(lab, truth),
                               len(set(lab)), len(set(truth)), tt, len(items)))
        print(f"\r{tag}: deneme {trial + 1}/{trials}", end="", file=sys.stderr)
    print(file=sys.stderr)
    return {t: np.array(v) for t, v in results.items()}


def f_measure(v):
    p, ip = v[:, 0].mean(), v[:, 1].mean()
    return 2 * p * ip / (p + ip)


def print_table(results, title):
    print(f"\n{title}")
    print(f"{'eşik':>9}{'saflık':>10}{'±':>7}{'ters saflık':>13}{'±':>7}{'F':>8}{'küme/gerçek':>14}")
    for t, v in results.items():
        print(f"{t:>9}{v[:, 0].mean():>10.1%}{v[:, 0].std():>7.1%}{v[:, 1].mean():>13.1%}"
              f"{v[:, 1].std():>7.1%}{f_measure(v):>8.3f}{v[:, 2].mean():>8.1f}/{v[:, 3].mean():.0f}")
        if t == ADAPTIVE:
            print(f"{'':>9}  kullanılan eşik ort. {v[:, 4].mean():.3f} (en az {v[:, 4].min():.3f}, "
                  f"en çok {v[:, 4].max():.3f}); kare sayısı ort. {v[:, 5].mean():.1f}")


def fit_adaptive(series, sids, series_counts, trials, grid, target, rng, cache):
    """Her seri sayısı K için saflığı ≥ target tutan en büyük eşiği seç; t = a − b·ln N uydur."""
    pts = []
    for k in series_counts:
        res = run_trials(series, sids, k, trials, grid, rng, cache, f"K={k}")
        ok = [t for t in grid if res[t][:, 0].mean() >= target]
        best = max(ok) if ok else min(grid)
        n_img = res[best][:, 5].mean()
        pts.append((k, n_img, best, res[best][:, 0].mean(), res[best][:, 1].mean()))
        print(f"K={k:4d}  ort. kare {n_img:7.1f}  seçilen eşik {best:.2f}  "
              f"saflık {res[best][:, 0].mean():.1%}  ters saflık {res[best][:, 1].mean():.1%}", flush=True)
    x = np.log([p[1] for p in pts])
    y = np.array([p[2] for p in pts])
    slope, a = np.polyfit(x, y, 1)
    print(f"\nuydurulan kural: t(N) = {a:.4f} − {-slope:.4f} · ln N   "
          f"(en büyük artık {np.abs(y - (a + slope * x)).max():.4f}; "
          f"ölçülen N aralığı {np.exp(x.min()):.0f}–{np.exp(x.max()):.0f})")
    return pts, a, -slope


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--series", type=int, default=40)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--tune-frac", type=float, default=None,
                    help="eşik ayarlamaya ayrılacak seri oranı (ör. 0.5); verilirse tarama da yapılır")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--select", choices=["purity", "f"], default="purity",
                    help="purity: ayarlamada saflığı --target üstünde tutan en büyük eşik (varsayılan); "
                         "f: saflık/ters saflık harmonik ortalamasını en yükselten eşik")
    ap.add_argument("--target", type=float, default=0.90)
    ap.add_argument("--w-hist", type=float, default=None,
                    help="v1: uzaklıkta histogram payı (1: yalnızca HSV histogram, 0: yalnızca küçük gri görüntü)")
    ap.add_argument("--method", choices=["v1", "v2", "v3"], default=None, help="kümeleme tanımlayıcısı (varsayılan config)")
    ap.add_argument("--grid", type=float, nargs=3, metavar=("BAŞ", "SON", "ADIM"),
                    help="eşik taraması ızgarası (varsayılan 0,15–0,60, adım 0,05)")
    ap.add_argument("--thresholds", type=float, nargs="+",
                    help="tarama yerine yalnızca bu sabit eşik(ler)i değerlendir (dondurulmuş eşikle sınama)")
    ap.add_argument("--adaptive", action="store_true",
                    help="kare sayısına göre uyarlanan eşiği de değerlendir (config.CLUSTER_ADAPT_*)")
    ap.add_argument("--fit-adaptive", type=int, nargs="+", metavar="K",
                    help="bu seri sayılarının her biri için --target kuralıyla eşik seç ve "
                         "t(N) = a − b·ln N kuralını uydur (yalnızca geliştirme verisinde kullanın)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                    help="tanımlayıcı ve SIFT eşlemesi için paralel süreç sayısı (sonuçları değiştirmez)")
    ap.add_argument("--csv", help="tüm satırları bu CSV dosyasına da yaz")
    a = ap.parse_args()

    global SWEEP
    if a.w_hist is not None:
        config.CLUSTER_W_HIST = a.w_hist
    if a.method:
        config.CLUSTER_METHOD = a.method
    if a.grid:
        SWEEP = np.round(np.arange(a.grid[0], a.grid[1] + a.grid[2] / 2, a.grid[2]), 4)
    print(f"yöntem: {config.CLUSTER_METHOD}")
    series = datasets.triage_series(a.images)
    rng = np.random.default_rng(a.seed)
    sids = np.array(sorted(series))
    n_img = sum(len(v) for v in series.values())
    print(f"{len(sids)} seri, {n_img} görüntü (seri başına ortalama {n_img / len(sids):.2f})")
    rows = []
    cache = full_distances(series, sids, a.workers)

    if a.fit_adaptive:
        pts, ca, cb = fit_adaptive(series, sids, a.fit_adaptive, a.trials, list(SWEEP), a.target, rng, cache)
        if a.csv:
            with open(a.csv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["seri_sayisi", "ort_kare", "secilen_esik", "saflik", "ters_saflik"])
                w.writerows(pts)
                w.writerow([])
                w.writerow(["a", round(ca, 4), "b", round(cb, 4)])
        return

    if a.tune_frac:
        perm = rng.permutation(sids)
        k = int(round(len(perm) * a.tune_frac))
        tune, test = np.sort(perm[:k]), np.sort(perm[k:])
        print(f"ayarlama: {len(tune)} seri, sınama: {len(test)} seri (ayrık)")
        res_tune = run_trials(series, tune, a.series, a.trials, SWEEP, rng, cache, "ayarlama")
        print_table(res_tune, "Ayarlama serileri (eşik taraması)")
        if a.select == "purity":
            ok = [t for t in SWEEP if res_tune[t][:, 0].mean() >= a.target]
            best = max(ok) if ok else min(SWEEP)
            print(f"\nseçilen eşik (ayarlamada saflık ≥ {a.target:.0%} olan en büyük): {best}")
        else:
            best = max(SWEEP, key=lambda t: f_measure(res_tune[t]))
            print(f"\nseçilen eşik (en yüksek F): {best}")
        res_test = run_trials(series, test, a.series, a.trials, SWEEP, rng, cache, "sınama")
        print_table(res_test, "Sınama serileri (görülmemiş; tüm eşikler bilgi amaçlı)")
        v = res_test[best]
        print(f"\nSONUÇ (sınama, eşik {best}): saflık {v[:, 0].mean():.1%} ± {v[:, 0].std():.1%}, "
              f"ters saflık {v[:, 1].mean():.1%} ± {v[:, 1].std():.1%}, "
              f"küme {v[:, 2].mean():.1f} / gerçek {v[:, 3].mean():.0f}")
        for part, res in (("ayarlama", res_tune), ("sınama", res_test)):
            for t, v in res.items():
                rows.append([part, t, v[:, 0].mean(), v[:, 0].std(), v[:, 1].mean(), v[:, 1].std(),
                             f_measure(v), v[:, 2].mean(), v[:, 3].mean(), int(t == best)])
    else:
        thresholds = list(a.thresholds or (SWEEP if a.sweep else [config.CLUSTER_THRESHOLD]))
        if a.adaptive:
            thresholds.append(ADAPTIVE)
        res = run_trials(series, sids, a.series, a.trials, thresholds, rng, cache, "tümü")
        print_table(res, "Tüm seriler")
        if a.sweep and not a.thresholds:
            ok = [t for t in thresholds if t != ADAPTIVE and res[t][:, 0].mean() >= a.target]
            print(f"\nkurala göre eşik (saflık ≥ {a.target:.0%} olan en büyük): {max(ok) if ok else min(SWEEP)}")
        for t, v in res.items():
            rows.append(["tümü", t, v[:, 0].mean(), v[:, 0].std(), v[:, 1].mean(), v[:, 1].std(),
                         f_measure(v), v[:, 2].mean(), v[:, 3].mean(), 0])

    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["bolum", "esik", "saflik", "saflik_std", "ters_saflik", "ters_saflik_std",
                        "F", "kume_sayisi", "gercek_seri", "secilen"])
            w.writerows(rows)


if __name__ == "__main__":
    main()
