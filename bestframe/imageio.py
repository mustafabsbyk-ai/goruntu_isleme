"""Görüntü okuma, ölçekleme ve temel renk uzayı dönüşümleri (Ders: matris işlemleri, renk uzayları)."""
from pathlib import Path

import cv2
import numpy as np

from . import config

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
HEIF_EXTS = {".heic", ".heif"}   # iPhone; yalnızca pillow-heif kuruluysa okunur


def _read_heif(path):
    try:
        import pillow_heif
        from PIL import Image, ImageOps
    except ImportError:
        raise IOError(f"HEIC dosyası okunamadı: {Path(path).name} (okumak için: pip install pillow-heif; "
                      f"ya da telefonda 'En uyumlu / JPEG' biçimini seçin)")
    pillow_heif.register_heif_opener()
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def list_images(folder):
    folder = Path(folder)
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS | HEIF_EXTS)


def read_image(path):
    """Unicode (Türkçe karakterli) yollarda da çalışan okuma; BGR uint8 döner. EXIF yönü uygulanır."""
    if Path(path).suffix.lower() in HEIF_EXTS:
        return _read_heif(path)
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Görüntü okunamadı: {path}")
    return img


class LazyImages:
    """Yol listesinden, istendiğinde diskten okunan tam çözünürlüklü kareler (en çok FULL_MAX_SIDE).
    Bellekte yalnızca çalışma boyutundaki kopyalar ve kare boyutları kalır; son okunan kare önbellekte
    tutulur. Dizi gibi kullanılır: images[i], len(images), images.subset(idx)."""

    def __init__(self, paths, _store=None):
        self.paths = [Path(p) for p in paths]
        self._store = _store if _store is not None else {}   # yol -> (boyut, çalışma kopyası)
        self._last = (None, None)

    def _read(self, p):
        if self._last[0] == p:
            return self._last[1]
        im = resize_long(read_image(p), config.FULL_MAX_SIDE)
        if p not in self._store:
            self._store[p] = (im.shape[:2], resize_long(im, config.WORK_LONG_SIDE))
        self._last = (p, im)
        return im

    def load(self, i):
        """Kareyi bir kez okuyup boyutunu ve çalışma kopyasını saklar (okunamazsa hata verir)."""
        p = self.paths[i]
        if p not in self._store:
            self._read(p)
            self._last = (None, None)      # doğrulama sırasında tam kare bellekte bekletilmez

    def shape(self, i):
        self.load(i)
        return self._store[self.paths[i]][0]

    def work(self, i):
        self.load(i)
        return self._store[self.paths[i]][1]

    def subset(self, idx):
        return LazyImages([self.paths[i] for i in idx], self._store)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self._read(self.paths[i])


def image_shape(images, i):
    return images.shape(i) if isinstance(images, LazyImages) else images[i].shape[:2]


def resize_long(img, long_side=config.WORK_LONG_SIDE):
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if s >= 1.0:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def to_hsv(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2HSV)


def skin_mask_ycbcr(img):
    """YCbCr uzayında klasik Cr/Cb aralığıyla ten rengi maskesi (0/255)."""
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    lo = np.array([0, config.SKIN_CR[0], config.SKIN_CB[0]], np.uint8)
    hi = np.array([255, config.SKIN_CR[1], config.SKIN_CB[1]], np.uint8)
    return cv2.inRange(ycrcb, lo, hi)


def gamma(img, g):
    """Güç (gama) dönüşümü: out = 255 * (in/255)^g ; LUT ile."""
    lut = np.clip(255.0 * (np.arange(256) / 255.0) ** g, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def add_gaussian_noise(img, sigma, seed=0):
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float32) + rng.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(noisy, 0, 255).astype(np.uint8)
