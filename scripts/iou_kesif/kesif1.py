"""CUHK geliştirme yarısında (çift sıra) konu maskesi varyantlarının keşfi. Sınama yarısına dokunmaz."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(PROJ / "scripts"))

import cv2
import numpy as np

from bestframe import datasets, quality, config
from bestframe.imageio import to_gray
import eval_cuhk as ec


def gf(I, p, r, eps):
    """Kılavuzlu süzgeç (He vd., 2010), gri kılavuz."""
    k = (2 * r + 1, 2 * r + 1)
    mI, mp = cv2.boxFilter(I, -1, k), cv2.boxFilter(p, -1, k)
    cov = cv2.boxFilter(I * p, -1, k) - mI * mp
    var = cv2.boxFilter(I * I, -1, k) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return cv2.boxFilter(a, -1, k) * I + cv2.boxFilter(b, -1, k)


def energy(gray, win_frac):
    sn = quality.noise_sigma_immerkaer(gray)
    den, _ = quality.denoise_for_sharpness(gray, sn)
    lap = cv2.Laplacian(den.astype(np.float32), cv2.CV_32F, ksize=3)
    w = max(3, int(min(gray.shape) * win_frac) | 1)
    return np.log1p(cv2.boxFilter(lap * lap, -1, (w, w))), lap, den


def norm01(e):
    lo, hi = np.percentile(e, 1), np.percentile(e, 99)
    return np.clip((e - lo) / (hi - lo + 1e-9), 0, 1).astype(np.float32)


def otsu(m01):
    e8 = (m01 * 255).astype(np.uint8)
    t, m = cv2.threshold(e8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return m, t / 255.0


def iou(m, g):
    return ec.scores(m, g)[0]


def one(args):
    ip, gp = args
    img, gt = ec.load(ip, gp, False)
    gray = to_gray(img)
    G = gray.astype(np.float32) / 255.0
    out = {}
    out["v2"] = iou(quality.subject_mask(gray, method="v2")[0], gt)
    e2, lap, den = energy(gray, 0.02)
    n2 = norm01(e2)
    m, t = otsu(n2)
    out["v2_p1p99"] = iou(quality._clean_mask(m, 0.01), gt)
    # çok ölçekli
    ms = np.mean([norm01(energy(gray, f)[0]) for f in (0.01, 0.02, 0.04)], axis=0)
    out["cok_olcek"] = iou(quality._clean_mask(otsu(ms)[0], 0.01), gt)
    # kontrast normalizasyonu: Laplace enerjisi / yerel gri varyansı
    w = max(3, int(min(gray.shape) * 0.02) | 1)
    d = den.astype(np.float32)
    var = cv2.boxFilter(d * d, -1, (w, w)) - cv2.boxFilter(d, -1, (w, w)) ** 2
    lapE = cv2.boxFilter(lap * lap, -1, (w, w))
    for c in (10.0, 100.0):
        r = np.log1p(lapE / (var + c))
        out[f"kontrast_c{int(c)}"] = iou(quality._clean_mask(otsu(norm01(r))[0], 0.01), gt)
    # kılavuzlu süzgeçle rafine
    for r_frac in (0.02, 0.05):
        for eps in (1e-3, 1e-2):
            r = max(2, int(min(gray.shape) * r_frac))
            f = np.clip(gf(G, n2, r, eps), 0, 1)
            out[f"gf_r{r_frac}_e{eps}"] = iou(quality._clean_mask(otsu(f)[0], 0.01), gt)
            out[f"gf_ms_r{r_frac}_e{eps}"] = iou(quality._clean_mask(otsu(np.clip(gf(G, ms, r, eps), 0, 1))[0], 0.01), gt)
    # eşik kaydırma
    for k in (0.8, 0.9, 1.1):
        mm = ((n2 > t * k).astype(np.uint8) * 255)
        out[f"v2_esik_x{k}"] = iou(quality._clean_mask(mm, 0.01), gt)
    # GrabCut: kesin ön/arka plan uçlardan
    try:
        mask = np.full(gray.shape, cv2.GC_PR_BGD, np.uint8)
        mask[n2 > t] = cv2.GC_PR_FGD
        mask[n2 > min(0.98, t + 0.25)] = cv2.GC_FGD
        mask[n2 < max(0.02, t - 0.25)] = cv2.GC_BGD
        small = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        msm = cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
        bg, fg = np.zeros((1, 65)), np.zeros((1, 65))
        cv2.grabCut(small, msm, None, bg, fg, 3, cv2.GC_INIT_WITH_MASK)
        res = ((msm == cv2.GC_FGD) | (msm == cv2.GC_PR_FGD)).astype(np.uint8) * 255
        res = cv2.resize(res, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
        out["grabcut"] = iou(quality._clean_mask(res, 0.01), gt)
    except cv2.error:
        out["grabcut"] = out["v2"]
    out["taban"] = iou(np.full_like(gray, 255), gt)
    return out


if __name__ == "__main__":
    pairs = datasets.cuhk_pairs(PROJ.parent / "veri" / "cuhk")
    dev = pairs[0::2]
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(one, dev, chunksize=4))
    keys = list(res[0])
    base = np.array([r["v2"] for r in res])
    print(f"geliştirme yarısı: {len(dev)} görüntü")
    for k in keys:
        v = np.array([r[k] for r in res])
        print(f"{k:<26}IoU {v.mean():.3f}   v2'den iyi {np.mean(v > base + 1e-9):.0%}")
