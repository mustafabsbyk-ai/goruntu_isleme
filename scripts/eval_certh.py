"""H3: CERTH veri kümesinde net/bulanık ayrımı (hedef doğruluk ≥ %80).

Her ölçüt (ham Laplace, Gauss + Laplace, gürültü varyansı çıkarılmış Laplace ve Tenengrad) için eşik, eğitim kümesinde
(TrainingSet) doğruluğu en yüksek yapan değer olarak seçilir ve değerlendirme kümesinde
(EvaluationSet) sınanır. Değerlendirme kümesi yoksa eğitim kümesinde 5 katlı çapraz doğrulama yapılır.

--noise ile değerlendirme görüntülerine Gauss gürültüsü eklenir; eşikler yine gürültüsüz eğitim
kümesinden alınır. Böylece gürültünün "netlik" olarak ölçülüp ölçülmediği sınanır. Eşikten bağımsız
karşılaştırma için ROC eğrisi altındaki alan (AUC) da raporlanır.

    python scripts/eval_certh.py --root ../veri/certh/CERTH_ImageBlurDataset --noise 0 5 10 20
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from bestframe import datasets, quality  # noqa: E402
from bestframe.imageio import add_gaussian_noise, read_image, resize_long, to_gray  # noqa: E402

MEASURES = ["lapvar_raw", "lapvar_gauss", "lapvar", "tenengrad"]
LABELS = {"lapvar_raw": "Laplace varyansı (ham)", "lapvar_gauss": "Gauss + Laplace (2. hafta)",
          "lapvar": "Laplace − gürültü varyansı",
          "tenengrad": "Tenengrad − gürültü varyansı"}


def measure(args):
    path, noise, seed = args
    try:
        img = resize_long(read_image(path))
    except IOError:
        return None
    if noise:
        img = add_gaussian_noise(img, noise, seed)
    g = to_gray(img)
    _, g = quality.exposure(g)
    s = quality.sharpness(g)
    return [s[m] for m in MEASURES] + [quality.noise_sigma_immerkaer(g)]


def collect(items, noise, workers):
    args = [(p, noise, k) for k, (p, _, _) in enumerate(items)]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(measure, args, chunksize=16))
    keep = [k for k, r in enumerate(res) if r is not None]
    X = np.array([res[k] for k in keep])
    y = np.array([items[k][1] for k in keep])
    sub = np.array([items[k][2] for k in keep])
    return X, y, sub


def best_threshold(v, y):
    """y=1 bulanık: değer < eşik -> bulanık. En iyi eşik ve doğruluk."""
    order = np.sort(np.unique(v))
    cands = (order[:-1] + order[1:]) / 2 if len(order) > 1 else order
    accs = [np.mean((v < t) == (y == 1)) for t in cands]
    k = int(np.argmax(accs))
    return float(cands[k]), float(accs[k])


def auc(v, y):
    """Net görüntünün ölçüt değerinin bulanıktan büyük olma olasılığı (Mann–Whitney)."""
    sharp, blur = v[y == 0], v[y == 1]
    r = np.argsort(np.argsort(np.concatenate([sharp, blur]))) + 1
    return float((r[: len(sharp)].sum() - len(sharp) * (len(sharp) + 1) / 2) / (len(sharp) * len(blur)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--noise", type=float, nargs="+", default=[0.0])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    tr = datasets.certh_training(a.root)
    ev = datasets.certh_evaluation(a.root)
    if a.limit:
        rng = np.random.default_rng(0)
        tr = [tr[i] for i in rng.permutation(len(tr))[: a.limit]]
        ev = [ev[i] for i in rng.permutation(len(ev))[: a.limit]] if ev else ev
    if not tr:
        sys.exit("TrainingSet bulunamadı (Undistorted / Artificially-Blurred / Naturally-Blurred).")
    Xtr, ytr, _ = collect(tr, 0.0, a.workers)
    print(f"Eğitim: {len(ytr)} görüntü ({int(ytr.sum())} bulanık)")
    th = {m: best_threshold(Xtr[:, k], ytr) for k, m in enumerate(MEASURES)}
    if not ev:
        print("EvaluationSet bulunamadı; eğitim kümesinde 5 katlı çapraz doğrulama:\n")
        idx = np.random.default_rng(0).permutation(len(ytr))
        folds = np.array_split(idx, 5)
        for k, m in enumerate(MEASURES):
            accs = []
            for f in folds:
                trn = np.setdiff1d(idx, f)
                t, _ = best_threshold(Xtr[trn, k], ytr[trn])
                accs.append(np.mean((Xtr[f, k] < t) == (ytr[f] == 1)))
            print(f"{m:<14} doğruluk {np.mean(accs):.1%} ± {np.std(accs):.1%}")
        return
    for noise in a.noise:
        Xev, yev, sub = collect(ev, noise, a.workers)
        print(f"\nDeğerlendirme: {len(yev)} görüntü ({int(yev.sum())} bulanık); eklenen gürültü σ = {noise:g}; "
              f"kestirilen gürültü σ ortancası {np.median(Xev[:, -1]):.2f}")
        print(f"{'ölçüt':<42}{'eşik':>7}{'eğitim':>9}{'değ.':>8}{'doğal':>8}{'dijital':>9}"
              f"{'net→net':>9}{'bul.→bul.':>11}{'AUC':>7}")
        for k, m in enumerate(MEASURES):
            t, acc_tr = th[m]
            pred = Xev[:, k] < t
            ok = pred == (yev == 1)
            nat, dig = sub == "NaturalBlurSet", sub == "DigitalBlurSet"
            print(f"{LABELS[m]:<42}{t:>7.3f}{acc_tr:>9.1%}{ok.mean():>8.1%}{ok[nat].mean():>8.1%}"
                  f"{ok[dig].mean():>9.1%}{np.mean(~pred[yev == 0]):>9.1%}{np.mean(pred[yev == 1]):>11.1%}"
                  f"{auc(Xev[:, k], yev):>7.3f}")


if __name__ == "__main__":
    main()
