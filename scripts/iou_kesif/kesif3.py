"""3. tur (dar tarama): kontrast normalizasyonu + kılavuzlu süzgeç + GrabCut birleşimleri (yalnızca geliştirme yarısı)."""
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kesif1 import PROJ, ec, quality, datasets, to_gray, gf, norm01, otsu, iou  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402


def cmap(gray, c, win=0.02):
    sn = quality.noise_sigma_immerkaer(gray)
    den, _ = quality.denoise_for_sharpness(gray, sn)
    d = den.astype(np.float32)
    lap = cv2.Laplacian(d, cv2.CV_32F, ksize=3)
    w = max(3, int(min(gray.shape) * win) | 1)
    var = cv2.boxFilter(d * d, -1, (w, w)) - cv2.boxFilter(d, -1, (w, w)) ** 2
    lapE = cv2.boxFilter(lap * lap, -1, (w, w))
    return norm01(np.log1p(lapE / (np.maximum(var, 0) + c)))


def grab(img, n, t, margin, iters, scale):
    mask = np.full(n.shape, cv2.GC_PR_BGD, np.uint8)
    mask[n > t] = cv2.GC_PR_FGD
    mask[n > min(0.98, t + margin)] = cv2.GC_FGD
    mask[n < max(0.02, t - margin)] = cv2.GC_BGD
    if not (mask == cv2.GC_FGD).any() or not (mask == cv2.GC_BGD).any():
        return ((n > t).astype(np.uint8) * 255)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else img
    msm = cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    bg, fg = np.zeros((1, 65)), np.zeros((1, 65))
    try:
        cv2.grabCut(small, msm, None, bg, fg, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return ((n > t).astype(np.uint8) * 255)
    res = ((msm == cv2.GC_FGD) | (msm == cv2.GC_PR_FGD)).astype(np.uint8) * 255
    return cv2.resize(res, (n.shape[1], n.shape[0]), interpolation=cv2.INTER_NEAREST)


CS = [100.0]
WINS = [0.02, 0.03]
GFR = [0.05, 0.08, 0.12]
MARG = [0.10, 0.15, 0.20]


def one(args):
    ip, gp = args
    img, gt = ec.load(ip, gp, False)
    gray = to_gray(img)
    G = gray.astype(np.float32) / 255.0
    out = {"v2": iou(quality.subject_mask(gray, method="v2")[0], gt)}
    for c, win in [(c, w) for c in CS for w in WINS]:
        n0 = cmap(gray, c, win)
        for r_frac in GFR:
            n = np.clip(gf(G, n0, max(2, int(min(gray.shape) * r_frac)), 1e-3), 0, 1) if r_frac else n0
            m, t = otsu(n)
            out[f"w{win}_gf{r_frac}_otsu"] = iou(quality._clean_mask(m, 0.01), gt)
            for mg in MARG:
                res = grab(img, n, t, mg, 3, 0.5)
                out[f"w{win}_gf{r_frac}_gc{mg}"] = iou(quality._clean_mask(res, 0.01), gt)
    return out


if __name__ == "__main__":
    pairs = datasets.cuhk_pairs(PROJ.parent / "veri" / "cuhk")
    dev = pairs[0::2]
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(one, dev, chunksize=4))
    base = np.array([r["v2"] for r in res])
    rows = []
    for k in res[0]:
        v = np.array([r[k] for r in res])
        rows.append((v.mean(), k, np.mean(v > base + 1e-9)))
    for m, k, w in sorted(rows, reverse=True):
        print(f"{k:<26}IoU {m:.3f}   v2'den iyi {w:.0%}")
