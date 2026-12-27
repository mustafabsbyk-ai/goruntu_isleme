"""Az pozlama ve gürültü kurallarının ölçümleri (seri içinde, karşılaştırmalı).

* Az pozlama: kareler ORB eşleşmeleri ve RANSAC ile hizalanır, AYNI sahne noktalarının parlaklığı karşılaştırılır.
  Karenin ortalama parlaklığı kadraja göre değiştiğinden tek başına yanıltıcıdır. Fark durak (log2) cinsindendir;
  hem ortak alanın tamamında hem de gölgelerde (aydınlık karenin en koyu %25'i) ölçülür.
* Gürültü: Immerkær kestirimi 16×16 bloklarda yapılır; en düz %5'lik dilimin değeri alınır. Böylece doku ve ince
  ayrıntı gürültü sayılmaz. Kırpılmış ve ezik bloklar dışlanır.
"""
import math

import cv2
import numpy as np

from . import config, quality, tercih

ORB_N, ORB_RATIO, ORB_MIN, ORB_PX = 800, 0.78, 10, 4.0
MAX_REFS = 12
BLOCK = 16


def flat_noise(gray, b=BLOCK):
    """En düz bloklardaki gürültü standart sapması."""
    f = gray.astype(np.float32)
    h, w = (gray.shape[0] // b) * b, (gray.shape[1] // b) * b
    if h * w == 0:
        return quality.noise_sigma_immerkaer(gray)
    c = np.abs(cv2.filter2D(f, -1, quality.IMMERKAER, borderType=cv2.BORDER_REFLECT))

    def blocks(a):
        return a[:h, :w].reshape(h // b, b, w // b, b).mean((1, 3))
    s, m = blocks(c) * math.sqrt(math.pi / 2) / 6, blocks(f)
    ok = (blocks(((gray <= 8) | (gray >= 247)).astype(np.float32)) < 0.02) & (m > 20) & (m < 235)
    return float(np.percentile(s[ok] if ok.sum() >= 20 else s, 5))


def soft_sharpness(gray, sigma):
    """Gauss filtresinden (σ = 2) sonra kalan gradyan enerjisi. İnce ölçekli netlik ölçülerinde gürültü, beklenen payı
    çıkarıldıktan sonra da iz bırakır; gürültülü ve temiz kare bu yüzden kaba ölçekte karşılaştırılır."""
    e = tercih._blur_energy(gray.astype(np.float32)) - sigma * sigma * tercih.BLUR_GAIN
    return math.log1p(max(e, 1.0))


def _compare(x, y):
    """Hizalı iki bölge: (gölge farkı, tüm fark, gölgede koyu taraf, tümde koyu taraf). Fark > 0: x aydınlık."""
    r, b, out = np.log2((x + 4) / (y + 4)), np.maximum(x, y), []
    for p in (25, 100):
        q = b <= np.percentile(b, p)
        out.append((float(np.median(r[q])), min(float(np.median(x[q])), float(np.median(y[q]))) / 255))
    return out[0][0], out[1][0], out[0][1], out[1][1]


def measure(grays):
    """grays: ortak boyuttaki, gama uygulanmamış gri kareler. Dönüş: kare başına gürültü ve kırpılma, çift farkları."""
    n = len(grays)
    out = {"noise": [flat_noise(g) for g in grays], "clip": [float((g >= config.CLIP_HIGH).mean()) for g in grays], "pairs": {}}
    out["sharp"] = [soft_sharpness(g, s) for g, s in zip(grays, out["noise"])]
    if n < 2:
        return out
    orb, bf = cv2.ORB_create(ORB_N), cv2.BFMatcher(cv2.NORM_HAMMING)
    half = [cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for g in grays]
    keys = [orb.detectAndCompute(cv2.equalizeHist(g), None) for g in half]   # eşitleme: karanlık karede de nokta bulunur
    soft = [cv2.GaussianBlur(g, (0, 0), 3).astype(np.float32) for g in half]
    refs = set(range(n)) if n <= MAX_REFS + 1 else set(np.linspace(0, n - 1, MAX_REFS).round().astype(int).tolist())
    for i in range(n):
        for j in range(i + 1, n):
            if (i not in refs and j not in refs) or keys[i][1] is None or keys[j][1] is None:
                continue
            m = [q[0] for q in bf.knnMatch(keys[i][1], keys[j][1], k=2)
                 if len(q) == 2 and q[0].distance < ORB_RATIO * q[1].distance]
            if len(m) < ORB_MIN:
                continue
            a = np.float32([keys[i][0][q.queryIdx].pt for q in m])
            b = np.float32([keys[j][0][q.trainIdx].pt for q in m])
            M, inl = cv2.estimateAffinePartial2D(b, a, ransacReprojThreshold=ORB_PX)
            if M is None or inl.sum() < ORB_MIN:
                continue
            if abs(math.log(math.hypot(M[0, 0], M[1, 0]) + 1e-9)) > 1.2 or abs(math.atan2(M[1, 0], M[0, 0])) > 0.6:
                continue
            h, w = soft[i].shape
            y = cv2.warpAffine(soft[j], M, (w, h), flags=cv2.INTER_LINEAR, borderValue=-1)
            q = (y >= 0) & (soft[i] < 245) & (y < 245)
            if q.mean() >= 0.15:
                out["pairs"][i, j] = _compare(soft[i][q], y[q])
    return out


def is_dark(shadow, whole, shadow_level, whole_level):
    """Koyu taraf belirgin biçimde az pozlanmış mı (farkların mutlak değeriyle)?"""
    return ((abs(shadow) > config.DARK_RULE_SHADOW and shadow_level < config.DARK_RULE_LEVEL) or
            (abs(whole) > config.DARK_RULE_ALL and whole_level < config.DARK_RULE_LEVEL and shadow * whole >= 0))


def defects(m):
    """ranking.select için: dark[i][j] = i, j'ye göre belirgin biçimde az pozlanmış; noise = kare başına gürültü,
    sharp = kare başına kaba ölçekli netlik.
    Aydınlık kare belirgin biçimde daha çok kırpılmışsa karşılaştırma yapılmaz: o fark aşırı pozlama kuralının işidir."""
    n = len(m["noise"])
    dark = np.zeros((n, n), bool)
    for (i, j), v in m["pairs"].items():
        if not is_dark(*v):
            continue
        d = v[0] if abs(v[0]) > config.DARK_RULE_SHADOW and v[2] < config.DARK_RULE_LEVEL else v[1]
        lo, hi = (j, i) if d > 0 else (i, j)
        if m["clip"][hi] - m["clip"][lo] < config.DARK_RULE_CLIP:
            dark[lo, hi] = True
    return {"dark": dark, "noise": list(m["noise"]), "sharp": list(m["sharp"])}
