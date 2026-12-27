"""H3: CUHK odak bulanıklığı görüntülerinde konu maskesinin net bölgelerle örtüşmesi (IoU, F1).

Gt maskelerinde beyaz (255) bulanık bölgeyi gösterir; net bölge gt'nin tersidir (görsel olarak
doğrulandı). Tersi bir kopya için --gt-sharp-white verin.

Görüntüler sıralı listede çift/tek sıraya göre ikiye bölünür: çift sıralılar (geliştirme yarısı)
v2 ve v3 parametrelerinin seçiminde kullanıldı; tek sıralılar (sınama yarısı) yalnızca ölçüm içindir.
Kompozisyon ölçütü de tahmin edilen maske ile gt net bölgesinden ayrı ayrı hesaplanıp karşılaştırılır.

    python scripts/eval_cuhk.py --root ../veri/cuhk --save-examples sonuclar/hafta3/cuhk_ornek
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from bestframe import datasets, quality  # noqa: E402
from bestframe.imageio import add_gaussian_noise, read_image, resize_long, to_gray  # noqa: E402

METHODS = ["v1 Otsu-Canny", "v2 yerel enerji + Otsu", "taban: tüm kare net",
           "v3 kontrast + kıl. süzgeç + GrabCut"]


def scores(pred, gt):
    p, g = pred > 0, gt > 0
    inter, union = np.logical_and(p, g).sum(), np.logical_or(p, g).sum()
    prec = inter / p.sum() if p.sum() else 0.0
    rec = inter / g.sum() if g.sum() else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return inter / union if union else 0.0, f1, prec, rec


def load(ip, gp, sharp_white, noise=0.0):
    img = resize_long(read_image(ip))
    if noise:
        img = add_gaussian_noise(img, noise, seed=len(ip.stem) * 1000 + int(ip.stem[-4:]))
    gt = cv2.imread(str(gp), cv2.IMREAD_GRAYSCALE)
    gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    sharp = ((gt > 127) if sharp_white else (gt <= 127)).astype(np.uint8) * 255
    return img, sharp


def masks(gray, img=None):
    return [quality.subject_mask(gray, method="v1")[0], quality.subject_mask(gray, method="v2")[0],
            np.full_like(gray, 255), quality.subject_mask(gray, method="v3", img=img)[0]]


def one(args):
    ip, gp, sharp_white, noise = args
    img, sharp = load(ip, gp, sharp_white, noise)
    ms = masks(to_gray(img), img)
    sc = [scores(m, sharp) for m in ms]
    cg, cp = quality.composition(sharp), quality.composition(ms[3])
    if cg["centroid"] and cp["centroid"]:
        cerr = float(np.hypot(cg["centroid"][0] - cp["centroid"][0], cg["centroid"][1] - cp["centroid"][1]))
    else:
        cerr = np.nan
    return sc, (cg["composition"], cp["composition"], cerr)


def report(title, S):
    print(f"\n{title} ({len(S)} görüntü)")
    print(f"{'yöntem':<26}{'IoU':>8}{'F1':>8}{'kesinlik':>10}{'duyarlılık':>12}")
    for k, name in enumerate(METHODS):
        m = S[:, k].mean(axis=0)
        print(f"{name:<26}{m[0]:>8.3f}{m[1]:>8.3f}{m[2]:>10.3f}{m[3]:>12.3f}")
    for k in (0, 1, 3):
        win = np.mean(S[:, k, 0] > S[:, 2, 0])
        print(f"  {METHODS[k]}: IoU'nun tabandan yüksek olduğu görüntü oranı {win:.1%}")
    d = S[:, 1, 0] - S[:, 0, 0]
    rng = np.random.default_rng(0)
    boots = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"  v2 − v1 IoU farkı: {d.mean():+.3f} (%95 önyükleme aralığı {lo:+.3f} … {hi:+.3f}); "
          f"v2'nin daha iyi olduğu görüntü oranı {np.mean(d > 0):.1%}")
    d = S[:, 3, 0] - S[:, 1, 0]
    boots = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"  v3 − v2 IoU farkı: {d.mean():+.3f} (%95 önyükleme aralığı {lo:+.3f} … {hi:+.3f}); "
          f"v3'ün daha iyi olduğu görüntü oranı {np.mean(d > 0):.1%}")


def save_examples(pairs, S, out, sharp_white, noise=0.0):
    """Sınama yarısından v3 IoU'suna göre en iyi 3, ortanca 3 ve en kötü 3 örnek (sütunlar: gt, v2, v3)."""
    out.mkdir(parents=True, exist_ok=True)
    order = np.argsort(S[:, 3, 0])
    picks = list(order[-3:][::-1]) + list(order[len(order) // 2 - 1: len(order) // 2 + 2]) + list(order[:3])
    tiles = []
    for k in picks:
        ip, gp = pairs[k]
        img, sharp = load(ip, gp, sharp_white, noise)
        ms = masks(to_gray(img), img)
        row = []
        for m in (sharp, ms[1], ms[3]):
            vis = (0.45 * img).astype(np.uint8)
            vis[m > 0] = img[m > 0]
            cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnt, -1, (0, 220, 255), 2)
            row.append(cv2.resize(vis, (300, 200), interpolation=cv2.INTER_AREA))
        cv2.putText(row[2], f"IoU {S[k, 3, 0]:.2f}".replace(".", ","), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(row[1], f"IoU {S[k, 1, 0]:.2f}".replace(".", ","), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(cv2.hconcat([np.pad(r, ((3, 3), (3, 3), (0, 0)), constant_values=255) for r in row]))
        cv2.imwrite(str(out / f"{ip.stem}.jpg"), tiles[-1])
    cv2.imwrite(str(out / "ozet_iyi_ortanca_kotu.jpg"), cv2.vconcat(tiles))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--gt-sharp-white", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save-examples")
    ap.add_argument("--noise", type=float, default=0.0, help="eklenecek Gauss gürültüsünün σ değeri")
    a = ap.parse_args()
    pairs = datasets.cuhk_pairs(a.root)[: a.limit or None]
    print(f"{len(pairs)} odak bulanıklığı görüntüsü" + (f", eklenen gürültü σ = {a.noise:g}" if a.noise else ""))
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, [(i, g, a.gt_sharp_white, a.noise) for i, g in pairs], chunksize=8))
    S = np.array([r[0] for r in res])            # görüntü × yöntem × (IoU, F1, P, R)
    C = np.array([r[1] for r in res])
    dev, test = np.arange(0, len(S), 2), np.arange(1, len(S), 2)
    report("Geliştirme yarısı (çift sıra)", S[dev])
    report("Sınama yarısı (tek sıra)", S[test])
    report("Tümü", S)
    ct = C[test]
    ok = ~np.isnan(ct[:, 2])
    r = np.corrcoef(ct[ok, 0], ct[ok, 1])[0, 1]
    print(f"\nKompozisyon (sınama yarısı, {ok.sum()} görüntü): v3 maskesi ile gt net bölgesinin ağırlık "
          f"merkezleri arasındaki uzaklık ortancası {np.median(ct[ok, 2]):.3f} (kare boyutuna oranla), "
          f"%90'lık değer {np.percentile(ct[ok, 2], 90):.3f}; kompozisyon puanları arasında Pearson r = {r:.2f}")
    if a.save_examples:
        save_examples([pairs[k] for k in test], S[test], Path(a.save_examples), a.gt_sharp_white, a.noise)


if __name__ == "__main__":
    main()
