"""H3: hareket bulanıklığı ve kurtarılabilir pozlama ölçütlerinin denetimli sınanması.

Gerçek doğruluğu bilinen bozulmalar CERTH eğitim kümesinin net (Undistorted) görüntülerine ve CUHK
odak bulanıklığı görüntülerine uygulanır. Bozulma parametreleri her görüntü için sabit tohumla
rastgele seçilir; sonuçlar yeniden üretilebilir.

  motion    (a) bilinen yön ve uzunlukta doğrusal hareket bulanıklığında tespit ve yön hatası;
            (b) CUHK gt net bölgesi konu kabul edilerek kaynak ayrımı: bulanıklık yok / tüm kare
                (kamera titremesi) / yalnızca konu (konu hareketi);
            (c) CUHK'nin gerçek 296 hareket ve 704 odak bulanıklığı görüntüsünde bulanık bölge anizotropisi.
  exposure  (a) karartılmış net kare ile normal pozlanmış bulanık kare çiftinde netlik sıralaması,
                gama düzeltmesiyle ve düzeltmesiz; (b) kırpılmış parlak ve kurtarılamaz karanlık oranları.

    python scripts/eval_quality.py motion --certh ../veri/certh/CERTH_ImageBlurDataset --cuhk ../veri/cuhk
    python scripts/eval_quality.py exposure --certh ../veri/certh/CERTH_ImageBlurDataset
"""
import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from bestframe import config, datasets, quality  # noqa: E402
from bestframe.imageio import read_image, resize_long, to_gray  # noqa: E402
from make_synthetic import motion_blur  # noqa: E402

LENGTHS = (9, 15, 25)
SOURCES = ["yok", "kamera titremesi", "konu hareketi"]


def auc(pos, neg):
    """pos değerinin neg değerinden büyük olma olasılığı (Mann–Whitney)."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def sharp_certh(root):
    return [p for p, lab, sub in datasets.certh_training(root) if sub == "Undistorted"]


# ------------------------------------------------------------------ hareket
def motion_synthetic(args):
    k, path = args
    rng = np.random.default_rng(k)
    g = to_gray(resize_long(read_image(path)))
    a0, _ = quality.gradient_orientation(g)
    out = [a0]
    for L in LENGTHS:
        ang = float(rng.uniform(0, 180))
        b = motion_blur(g, L, ang)
        a, theta = quality.gradient_orientation(b)
        out += [a, quality.angle_diff(quality.blur_direction(theta), ang)]
    return out


def motion_source(args):
    k, ip, gp = args
    rng = np.random.default_rng(10_000 + k)
    img = resize_long(read_image(ip))
    gt = cv2.imread(str(gp), cv2.IMREAD_GRAYSCALE)
    gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    subj = ((gt <= 127) * 255).astype(np.uint8)
    if subj.mean() < 0.05 * 255 or subj.mean() > 0.95 * 255:
        return None
    g = to_gray(img)
    ang = float(rng.uniform(0, 180))
    whole = motion_blur(g, 15, ang)
    soft = cv2.GaussianBlur(subj, (0, 0), 2).astype(np.float32) / 255.0
    subject_only = (soft * whole + (1 - soft) * g).astype(np.uint8)
    res = []
    for truth, im in zip(SOURCES, (g, whole, subject_only)):
        res.append((truth, quality.motion_analysis(im, subj)["source"]))
    return res


def motion_real(args):
    ip, gp = args
    img = to_gray(resize_long(read_image(ip)))
    gt = cv2.imread(str(gp), cv2.IMREAD_GRAYSCALE)
    gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    blurred = ((gt > 127) * 255).astype(np.uint8)
    if blurred.sum() == 0:
        return None
    return quality.gradient_orientation(img, blurred)[0]


def run_motion(a, ex):
    paths = sharp_certh(a.certh)
    R = np.array(list(ex.map(motion_synthetic, enumerate(paths), chunksize=8)))
    thr = config.MOTION_ANISO
    print(f"(a) Sentetik doğrusal hareket bulanıklığı, CERTH net görüntüleri ({len(R)} görüntü)")
    print(f"    özgün görüntülerde anizotropi ortancası {np.median(R[:, 0]):.3f}; "
          f"eşik {thr} ile yanlış alarm oranı {np.mean(R[:, 0] >= thr):.1%}")
    print(f"    {'uzunluk':>8}{'aniz. ort.':>12}{'tespit':>9}{'AUC':>8}{'yön hatası ortanca':>21}{'≤15° oranı':>12}")
    for j, L in enumerate(LENGTHS):
        an, err = R[:, 1 + 2 * j], R[:, 2 + 2 * j]
        print(f"    {L:>6}px{np.median(an):>12.3f}{np.mean(an >= thr):>9.1%}{auc(an, R[:, 0]):>8.3f}"
              f"{np.median(err):>19.1f}°{np.mean(err <= 15):>12.1%}")

    pairs = datasets.cuhk_pairs(a.cuhk)
    src = [r for r in ex.map(motion_source, [(k, i, g) for k, (i, g) in enumerate(pairs)], chunksize=8) if r]
    conf = Counter(x for r in src for x in r)
    labels = SOURCES + ["arka plan hareketi", "karışık"]
    print(f"\n(b) Kaynak ayrımı, CUHK odak görüntüleri, konu = gt net bölgesi ({len(src)} görüntü × 3 koşul,"
          f" L = 15 px)")
    print("    " + f"{'gerçek \\ tahmin':<20}" + "".join(f"{x:>20}" for x in labels) + f"{'doğruluk':>10}")
    total_ok = 0
    for t in SOURCES:
        n = sum(conf[(t, p)] for p in labels)
        total_ok += conf[(t, t)]
        print("    " + f"{t:<20}" + "".join(f"{conf[(t, p)]:>20}" for p in labels) + f"{conf[(t, t)] / n:>10.1%}")
    print(f"    genel doğruluk {total_ok / (3 * len(src)):.1%}")

    allp = datasets.cuhk_pairs(a.cuhk, prefix="")
    mot = [r for r in ex.map(motion_real, [p for p in allp if p[0].stem.startswith("motion")], chunksize=8)
           if r is not None]
    foc = [r for r in ex.map(motion_real, [p for p in allp if p[0].stem.startswith("out_of_focus")], chunksize=8)
           if r is not None]
    print(f"\n(c) CUHK gerçek görüntüler, gt bulanık bölgesinde anizotropi: hareket ({len(mot)}) ortanca "
          f"{np.median(mot):.3f}, odak ({len(foc)}) ortanca {np.median(foc):.3f}; AUC {auc(mot, foc):.3f}; "
          f"eşik {thr} ile hareket görüntülerinde tespit {np.mean(np.array(mot) >= thr):.1%}, "
          f"odak görüntülerinde yanlış alarm {np.mean(np.array(foc) >= thr):.1%}")


# ------------------------------------------------------------------ pozlama
def exposure_one(args):
    k, path = args
    rng = np.random.default_rng(20_000 + k)
    g = to_gray(resize_long(read_image(path))).astype(np.float32)

    def make(scale, blur=0.0):
        x = cv2.GaussianBlur(g, (0, 0), blur) if blur else g
        x = x * scale + rng.normal(0, 1.5, x.shape)        # algılayıcı gürültüsü
        return np.clip(np.round(x), 0, 255).astype(np.uint8)

    ref, blurred = make(1.0), make(1.0, 1.5)
    dark, very_dark, bright = make(0.25), make(0.06), make(2.0)

    def feats(im):
        e, corr = quality.exposure(im)
        return e, quality.sharpness(im)["lapvar"], quality.sharpness(corr)["lapvar"]

    eb, sb_raw, sb = feats(blurred)
    ed, sd_raw, sd = feats(dark)
    ev, sv_raw, sv = feats(very_dark)
    eo, _, _ = feats(bright)
    er, _, _ = feats(ref)
    return [sd_raw > sb_raw, sd > sb, sv_raw > sb_raw, sv > sb,
            er["clip_high"], eo["clip_high"], ed["crushed_dark"], ev["crushed_dark"], ed["gamma"], ev["gamma"]]


def run_exposure(a, ex):
    paths = sharp_certh(a.certh)
    R = np.array(list(ex.map(exposure_one, enumerate(paths), chunksize=8)), dtype=float)
    print(f"Pozlama deneyi, CERTH net görüntüleri ({len(R)} görüntü); her bozulmaya σ = 1,5 algılayıcı gürültüsü eklendi")
    print("(a) Net ama karanlık kare, normal pozlanmış ama bulanık (Gauss σ = 1,5) kareden net bulunuyor mu?")
    print(f"    ×0,25 karartma: düzeltmesiz {R[:, 0].mean():.1%}, gama düzeltmeli {R[:, 1].mean():.1%} "
          f"(gama ortancası {np.median(R[:, 8]):.2f})")
    print(f"    ×0,06 karartma: düzeltmesiz {R[:, 2].mean():.1%}, gama düzeltmeli {R[:, 3].mean():.1%} "
          f"(gama ortancası {np.median(R[:, 9]):.2f})")
    print("(b) Kurtarılamaz bilgi oranları (ortanca; %90'lık değer)")
    print(f"    kırpılmış parlak: özgün {np.median(R[:, 4]):.2%} ({np.percentile(R[:, 4], 90):.2%}), "
          f"×2 aşırı pozlama {np.median(R[:, 5]):.2%} ({np.percentile(R[:, 5], 90):.2%}); "
          f"AUC {auc(R[:, 5], R[:, 4]):.3f}")
    print(f"    gama sonrası ezik karanlık: ×0,25 {np.median(R[:, 6]):.2%} ({np.percentile(R[:, 6], 90):.2%}), "
          f"×0,06 {np.median(R[:, 7]):.2%} ({np.percentile(R[:, 7], 90):.2%}); AUC {auc(R[:, 7], R[:, 6]):.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["motion", "exposure"])
    ap.add_argument("--certh", required=True)
    ap.add_argument("--cuhk")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        if a.cmd == "motion":
            if not a.cuhk:
                sys.exit("--cuhk gerekli")
            run_motion(a, ex)
        else:
            run_exposure(a, ex)


if __name__ == "__main__":
    main()
