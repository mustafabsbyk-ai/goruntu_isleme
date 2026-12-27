"""Teknik kalite ölçütleri.

* Gürültü: Immerkær (1996) 3x3 maske + medyan filtre artığı   (Ders: konvolüsyon, filtreleme)
* Netlik: gürültüye göre seçilen Gauss sonrası Laplace varyansı ve Tenengrad (Sobel)
                                                                (Ders: kenar bulma)
* Hareket bulanıklığı: Sobel gradyan yönlerinin yapı tensörü anizotropisi ve yönü
* Pozlama: kırpılmış parlak oran + karanlık karede gama düzeltmesi (Ders: yoğunluk dönüşümleri)
* Konu maskesi: eşikleri Otsu ile belirlenen Canny + kapama + delik doldurma
                                                                (Ders: eşikleme, morfoloji)
"""
import math

import cv2
import numpy as np

from . import config
from .imageio import gamma

# İki Laplace maskesinin farkı: L2 - 2*L1 (Immerkær 1996)
IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


# ------------------------------------------------------------------ gürültü
def noise_sigma_immerkaer(gray, mask=None):
    """Gürültü standart sapması kestirimi. Güçlü kenarlar dışlanır."""
    g = gray.astype(np.float32)
    conv = np.abs(cv2.filter2D(g, -1, IMMERKAER, borderType=cv2.BORDER_REFLECT))[1:-1, 1:-1]
    edges = cv2.Canny(gray, 50, 150)
    keep = cv2.dilate(edges, np.ones((3, 3), np.uint8))[1:-1, 1:-1] == 0
    if mask is not None:
        keep &= mask[1:-1, 1:-1] > 0
    vals = conv[keep] if keep.sum() > 500 else conv.ravel()
    return float(math.sqrt(math.pi / 2.0) * vals.mean() / 6.0)


def noise_median_residual(gray):
    """Medyan filtre artığının ortalama mutlak değeri (ikinci, bağımsız kestirim)."""
    med = cv2.medianBlur(gray, 3)
    return float(np.mean(np.abs(gray.astype(np.int16) - med.astype(np.int16))))


# ------------------------------------------------------------------- netlik
def denoise_for_sharpness(gray, sigma_n):
    """Gürültü düzeyine göre seçilen Gauss filtresi; düşük gürültüde dokunmaz."""
    if sigma_n < config.NOISE_SIGMA_LOW:
        return gray, 0.0
    s = float(np.clip(config.NOISE_GAUSS_K * sigma_n, 0.5, 2.5))
    return cv2.GaussianBlur(gray, (0, 0), s), s


def laplacian_var(gray, mask=None):
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    vals = lap[mask > 0] if mask is not None and mask.sum() > 0 else lap
    return float(vals.var())


def tenengrad(gray, mask=None):
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    g2 = gx * gx + gy * gy
    vals = g2[mask > 0] if mask is not None and mask.sum() > 0 else g2
    return float(vals.mean())


def _kernel_energy(kind):
    """Birim dürtü yanıtının kareler toplamı: σ² varyanslı beyaz gürültünün çıkıştaki varyans çarpanı.

    OpenCV'de ksize=3 Laplace çekirdeği [[2,0,2],[0,-8,0],[2,0,2]] olduğundan değer 80'dir;
    Sobel x ve y çekirdeklerinin toplamı 24'tür.
    """
    d = np.zeros((9, 9))
    d[4, 4] = 1.0
    if kind == "laplace":
        return float((cv2.Laplacian(d, cv2.CV_64F, ksize=3) ** 2).sum())
    gx, gy = cv2.Sobel(d, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(d, cv2.CV_64F, 0, 1, ksize=3)
    return float((gx ** 2).sum() + (gy ** 2).sum())


LAPLACE_NOISE_GAIN = _kernel_energy("laplace")   # 80
SOBEL_NOISE_GAIN = _kernel_energy("sobel")       # 24


def sharpness(gray, mask=None, sigma_n=None):
    """Netlik değerleri (log ölçekte).

    lapvar      gürültü farkındalıklı Laplace varyansı: ölçülen varyanstan gürültünün beklenen katkısı
                (σ̂² · ‖L‖²) çıkarılır. Gürültü ile içerik ilişkisiz olduğundan varyanslar toplanır.
    tenengrad   aynı düzeltmenin Sobel gradyan enerjisine uygulanmış biçimi (σ̂² · (‖Sx‖² + ‖Sy‖²)).
    lapvar_raw  düzeltmesiz Laplace varyansı (karşılaştırma tabanı).
    lapvar_gauss 2. hafta yöntemi: gürültüye göre seçilen Gauss filtresinden sonra Laplace varyansı.
    """
    if sigma_n is None:
        sigma_n = noise_sigma_immerkaer(gray)
    raw = laplacian_var(gray, mask)
    den, s = denoise_for_sharpness(gray, sigma_n)
    nv = sigma_n * sigma_n
    return {
        "lapvar_raw": math.log1p(raw),
        "lapvar": math.log1p(max(raw - nv * LAPLACE_NOISE_GAIN, 1.0)),
        "tenengrad": math.log1p(max(tenengrad(gray, mask) - nv * SOBEL_NOISE_GAIN, 1.0)),
        "lapvar_gauss": math.log1p(laplacian_var(den, mask)),
        "gauss_sigma": s,
    }


# ------------------------------------------------------- hareket bulanıklığı
def gradient_orientation(gray, mask=None):
    """Yapı tensörü: anizotropi (0 izotrop .. 1 tek yön) ve baskın gradyan yönü (derece)."""
    g = cv2.GaussianBlur(gray, (0, 0), 1.0)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    if mask is not None and mask.sum() > 0:
        sel = mask > 0
        gx, gy = gx[sel], gy[sel]
    jxx, jyy, jxy = float((gx * gx).mean()), float((gy * gy).mean()), float((gx * gy).mean())
    tr = jxx + jyy + 1e-9
    diff = math.sqrt((jxx - jyy) ** 2 + 4 * jxy * jxy)
    aniso = diff / tr
    # Baskın gradyan yönü. Görüntü satırları aşağı doğru arttığından açı saat yönünde çıkar;
    # işaret çevrilerek yatay eksenden saat yönünün tersine ölçülen açıya dönüştürülür.
    theta = -0.5 * math.degrees(math.atan2(2 * jxy, jxx - jyy))
    return aniso, theta % 180.0


def blur_direction(theta_grad):
    """Bulanıklık, kendi yönündeki gradyanları söndürür: yön = gradyan yönü + 90°."""
    return (theta_grad + 90.0) % 180.0


def angle_diff(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def motion_analysis(gray, subject_mask):
    a_s, t_s = gradient_orientation(gray, subject_mask)
    bg = None
    if subject_mask is not None:
        bg = cv2.bitwise_not(subject_mask)
        if bg.sum() < 0.05 * 255 * bg.size:
            bg = None
    a_b, t_b = gradient_orientation(gray, bg) if bg is not None else (a_s, t_s)
    thr = config.MOTION_ANISO
    if a_s < thr and a_b < thr:
        source = "yok"
    elif a_s >= thr and a_b >= thr and angle_diff(t_s, t_b) < config.MOTION_ANGLE_TOL:
        source = "kamera titremesi"
    elif a_s >= thr and a_b < thr:
        source = "konu hareketi"
    elif a_b >= thr and a_s < thr:
        source = "arka plan hareketi"
    else:
        source = "karışık"
    return {
        "aniso_subject": a_s, "aniso_background": a_b,
        "dir_subject": blur_direction(t_s), "dir_background": blur_direction(t_b),
        "source": source,
    }


# ------------------------------------------------------------------ pozlama
def exposure(gray):
    n = gray.size
    mean = float(gray.mean()) / 255.0
    clip_high = float((gray >= config.CLIP_HIGH).sum()) / n
    out = {"mean": mean, "clip_high": clip_high, "gamma": 1.0}
    if mean < config.DARK_MEAN and mean > 0.01:
        g = math.log(config.GAMMA_TARGET_MEAN) / math.log(mean)
        out["gamma"] = g
        gray = gamma(gray, g)
    # Gama sonrası hâlâ ezik kalan pikseller kurtarılamaz karanlıktır
    out["crushed_dark"] = float((gray <= config.CLIP_LOW).sum()) / n
    out["exposure_dev"] = abs(float(gray.mean()) / 255.0 - 0.5)
    return out, gray


def recover_dark(img_bgr, g):
    return gamma(img_bgr, g) if g != 1.0 else img_bgr


# ------------------------------------------------------------- konu maskesi
def fill_holes(mask):
    """Kenara bağlı olmayan boşlukları doldurur.

    Taşma doldurması, kareye eklenen 1 piksellik boş çerçeveden başlatılır. (Önceki sürüm (0, 0)
    pikselinden başlıyordu; bu piksel maskeye dahilse tüm kare dolduruluyordu.)
    """
    h, w = mask.shape
    ff = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(ff, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 255)
    return mask | cv2.bitwise_not(ff[1:-1, 1:-1])


def _clean_mask(m, min_area_frac):
    """Delik doldurma, açma ve küçük bileşenlerin atılması."""
    m = fill_holes(m)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    out = np.zeros_like(m)
    min_area = min_area_frac * m.size
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lab == i] = 255
    return out


def local_sharpness_map(gray, sigma_n=None):
    """Yerel netlik haritası: log(1 + Laplace yanıtının karesinin pencere ortalaması).

    Gürültülü karede Laplace öncesi gürültüye göre seçilen Gauss filtresi uygulanır.
    """
    if sigma_n is None:
        sigma_n = noise_sigma_immerkaer(gray)
    den, _ = denoise_for_sharpness(gray, sigma_n)
    lap = cv2.Laplacian(den.astype(np.float32), cv2.CV_32F, ksize=3)
    w = max(3, int(min(gray.shape) * config.SUBJECT_ENERGY_WIN) | 1)
    return np.log1p(cv2.boxFilter(lap * lap, -1, (w, w)))


def guided_filter(guide, src, r, eps):
    """Kılavuzlu süzgeç (He vd.): src'yi guide'ın kenarlarını koruyarak yumuşatır (kutu süzgeçleriyle)."""
    k = (2 * r + 1, 2 * r + 1)
    mI, mp = cv2.boxFilter(guide, -1, k), cv2.boxFilter(src, -1, k)
    cov = cv2.boxFilter(guide * src, -1, k) - mI * mp
    var = cv2.boxFilter(guide * guide, -1, k) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return cv2.boxFilter(a, -1, k) * guide + cv2.boxFilter(b, -1, k)


def contrast_sharpness_map(gray, sigma_n=None):
    """Kontrasta göre normalleştirilmiş yerel netlik: log(1 + E[L²] / (yerel gri varyansı + c)), 0–1.

    Dokulu ama bulanık arka planda Laplace enerjisi yerel kontrastla birlikte büyür; oran bu etkiyi
    azaltır. c, düz bölgelerde oranın patlamasını önler. Ölçek 1. ve 99. yüzdeliklerle sabitlenir.
    """
    if sigma_n is None:
        sigma_n = noise_sigma_immerkaer(gray)
    den, _ = denoise_for_sharpness(gray, sigma_n)
    d = den.astype(np.float32)
    lap = cv2.Laplacian(d, cv2.CV_32F, ksize=3)
    w = max(3, int(min(gray.shape) * config.SUBJECT_ENERGY_WIN) | 1)
    var = cv2.boxFilter(d * d, -1, (w, w)) - cv2.boxFilter(d, -1, (w, w)) ** 2
    e = np.log1p(cv2.boxFilter(lap * lap, -1, (w, w)) / (np.maximum(var, 0) + config.SUBJECT_V3_C))
    lo, hi = np.percentile(e, 1), np.percentile(e, 99)
    return np.clip((e - lo) / (hi - lo + 1e-9), 0, 1).astype(np.float32)


def subject_mask_v3(gray, img=None, min_area_frac=0.01, sigma_n=None):
    """v3: kontrast normalleştirilmiş netlik + kılavuzlu süzgeç + Otsu, ardından GrabCut.

    Otsu eşiği t'nin ±pay dışındaki pikseller kesin ön/arka plan, arası olası ön/arka plan olarak
    GrabCut'a (renk karışım modeli + çizge kesmesi) verilir; böylece maske sınırları nesne
    kenarlarına oturur. Renkli görüntü verilmezse gri görüntü üç kanala çoğaltılır.
    """
    n = contrast_sharpness_map(gray, sigma_n)
    G = gray.astype(np.float32) / 255.0
    r = max(2, int(min(gray.shape) * config.SUBJECT_V3_GF_RADIUS))
    n = np.clip(guided_filter(G, n, r, config.SUBJECT_V3_GF_EPS), 0, 1)
    t8, m = cv2.threshold((n * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t, mg = t8 / 255.0, config.SUBJECT_V3_MARGIN
    gc = np.full(gray.shape, cv2.GC_PR_BGD, np.uint8)
    gc[n > t] = cv2.GC_PR_FGD
    gc[n > min(0.98, t + mg)] = cv2.GC_FGD
    gc[n < max(0.02, t - mg)] = cv2.GC_BGD
    if (gc == cv2.GC_FGD).any() and (gc == cv2.GC_BGD).any():
        col = img if img is not None and img.ndim == 3 else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        sc = config.SUBJECT_V3_SCALE
        small = cv2.resize(col, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        gsm = cv2.resize(gc, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
        try:
            cv2.setRNGSeed(0)  # GrabCut'ın renk modeli k-ortalamalarla rastgele başlar; sonuç tekrarlanabilir olsun
            cv2.grabCut(small, gsm, None, np.zeros((1, 65)), np.zeros((1, 65)),
                        config.SUBJECT_V3_ITERS, cv2.GC_INIT_WITH_MASK)
            m = ((gsm == cv2.GC_FGD) | (gsm == cv2.GC_PR_FGD)).astype(np.uint8) * 255
            m = cv2.resize(m, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
        except cv2.error:
            pass  # GrabCut başarısızsa Otsu maskesi kullanılır
    return _clean_mask(m, min_area_frac), float(t8)


def subject_mask(gray, min_area_frac=0.01, method=None, sigma_n=None, img=None):
    """Net bölge/konu maskesi (0/255) ve kullanılan Otsu eşiği.

    v3: kontrast normalleştirilmiş netlik + kılavuzlu süzgeç + GrabCut (renkli img ile daha iyi).
    v2: yerel netlik haritası 0–255 aralığına ölçeklenir ve Otsu ile eşiklenir.
    v1: gri görüntünün Otsu eşiği T için Canny(0.5T, T), ardından kapama.
    """
    method = method or config.SUBJECT_MASK_METHOD
    if method == "v3":
        return subject_mask_v3(gray, img, min_area_frac, sigma_n)
    if method == "v2":
        e = local_sharpness_map(gray, sigma_n)
        e8 = cv2.normalize(e, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        t_otsu, m = cv2.threshold(e8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return _clean_mask(m, min_area_frac), float(t_otsu)
    return subject_mask_v1(gray, min_area_frac)


def subject_mask_v1(gray, min_area_frac=0.01):
    """2. hafta yöntemi: Otsu eşiği T için Canny(0.5T, T) + kapama + delik doldurma."""
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    t_otsu, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t_hi = max(30.0, t_otsu)
    edges = cv2.Canny(g, 0.5 * t_hi, t_hi)
    k = max(7, (min(gray.shape) // 40) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, ker, iterations=2)
    return _clean_mask(m, min_area_frac), float(t_otsu)


def composition(mask):
    """Maske ağırlık merkezinin üçte bir noktalarına yakınlığı ve kenardan kesilme cezası."""
    h, w = mask.shape
    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] < 1:
        return {"composition": 0.0, "centroid": None}
    cx, cy = m["m10"] / m["m00"] / w, m["m01"] / m["m00"] / h
    pts = [(x, y) for x in (1 / 3, 1 / 2, 2 / 3) for y in (1 / 3, 1 / 2, 2 / 3)]
    d = min(math.hypot(cx - x, cy - y) for x, y in pts)
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    cut = float((border > 0).mean())
    score = max(0.0, 1.0 - d / 0.35) - 0.5 * cut
    return {"composition": score, "centroid": (cx, cy), "border_cut": cut}
