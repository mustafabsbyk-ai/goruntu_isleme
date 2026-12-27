"""Duman testi için sentetik seri üretir (gerçek veri yerine geçmez).

Her sahne: dokulu arka plan + belirgin bir konu. Varyantlar:
  net, gauss_bulanik, hareket_bulanik, asiri_pozlu, karanlik_gurultulu, gurultulu_net
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def scene(seed, w=900, h=600):
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 200, 3)
    img = np.full((h, w, 3), base, np.uint8)
    for _ in range(60):  # arka plan dokusu
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        p = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.circle(img, p, int(rng.integers(5, 40)), c, -1)
    img = cv2.GaussianBlur(img, (0, 0), 6)  # arka plan bilinçli olarak yumuşak
    cx, cy = int(w * rng.uniform(0.3, 0.7)), int(h * rng.uniform(0.35, 0.65))
    for k in range(25):  # keskin ayrıntılı konu
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        p1 = (cx + int(rng.integers(-120, 120)), cy + int(rng.integers(-110, 110)))
        p2 = (p1[0] + int(rng.integers(-60, 60)), p1[1] + int(rng.integers(-60, 60)))
        cv2.rectangle(img, p1, p2, c, -1 if k % 2 else 2)
    cv2.putText(img, f"S{seed}", (cx - 60, cy), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
    return img


def motion_blur(img, length=21, angle=0):
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1)
    k = cv2.warpAffine(k, M, (length, length))
    return cv2.filter2D(img, -1, k / k.sum())


def noise(img, s, seed):
    rng = np.random.default_rng(seed)
    return np.clip(img.astype(np.float32) + rng.normal(0, s, img.shape), 0, 255).astype(np.uint8)


def variants(img, seed):
    rng = np.random.default_rng(seed + 100)
    jitter = lambda im: np.roll(im, (int(rng.integers(-6, 6)), int(rng.integers(-6, 6))), (0, 1))
    return {
        "net": jitter(noise(img, 2, seed)),
        "gauss_bulanik": jitter(cv2.GaussianBlur(img, (0, 0), 3)),
        "hareket_bulanik": jitter(motion_blur(img, 25, 30)),
        "asiri_pozlu": jitter(np.clip(img.astype(np.int16) + 110, 0, 255).astype(np.uint8)),
        "karanlik_gurultulu": jitter(noise((img * 0.22).astype(np.uint8), 6, seed)),
        "gurultulu_bulanik": jitter(noise(cv2.GaussianBlur(img, (0, 0), 2.5), 18, seed)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--scenes", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in range(a.scenes):
        for name, im in variants(scene(s), s).items():
            cv2.imwrite(str(out / f"sahne{s}_{name}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"{a.scenes * 6} kare yazıldı: {out}")


if __name__ == "__main__":
    main()
