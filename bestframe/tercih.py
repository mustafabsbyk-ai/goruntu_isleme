"""Tercih ölçütleri: insan tercihini açıklayan ek klasik ölçütler (scripts/h7_tercih_olcutleri.py ile seçildi).

* tenengrad_center  karenin orta bölgesinde Sobel gradyan enerjisi               (Ders: kenar bulma)
* laplace_half      yarı ölçekte (Gauss piramidi) ölçüm bölgesinin Laplace enerjisi (Ders: filtreleme, kenar bulma)
  İkisinden de gürültünün beklenen katkısı çıkarılır (quality.sharpness ile aynı ilke). Gürültü renkliliği ve
  entropiyi de artırır, kenarları keskin gösterir: renklilikte kanal gürültüsünün varyansı çıkarılır, entropi Gauss
  filtresinden sonra hesaplanır, reblur gürültü payı çıkarılmış iki gradyan enerjisinin oranıdır.
* reblur            kare Gauss filtresiyle yeniden bulanıklaştırılınca kalan gradyan oranı; bulanık karede 1'e yakındır
* entropy           gri düzey histogramının entropisi                            (Ders: histogram)
* colorfulness      karşıt renk kanallarının yayılımı ve ortalaması (Hasler ve Süsstrunk 2003) (Ders: renk uzayları)
* line_clutter      Canny kenarlarından Hough dönüşümüyle bulunan doğru parçalarının toplam uzunluğu
* subject_low       konu maskesinin ağırlık merkezinin dikey konumu (−1 üst, +1 alt) (Ders: eşikleme, morfoloji)
* closeness         serideki diğer karelere göre yakınlık: ORB eşleşmeleri ve RANSAC ile bulunan ölçek oranının logaritması
* face_count, smile, blink  yüz sayısı, gülümseme ve göz kırpma katsayıları      (Ders: MediaPipe)
"""
import math

import cv2
import numpy as np

from . import quality

NAMES = ["tenengrad_center", "laplace_half", "reblur", "entropy", "colorfulness", "line_clutter", "subject_low",
         "closeness", "face_count", "smile", "blink"]
ORB_N, ORB_RATIO, ORB_MIN, ORB_PX = 800, 0.78, 10, 4.0
MAX_REFS = 12        # kalabalık seride her kare en çok bu kadar kareyle eşleştirilir


def _half_laplace(gray):
    return cv2.Laplacian(cv2.pyrDown(gray.astype(np.float32)), cv2.CV_32F)


def _half_gain():
    """Beyaz gürültünün pyrDown + Laplace çıkışındaki varyans çarpanı (birim dürtülerle, iki örnekleme evresi)."""
    out = 0.0
    for dy in (0, 1):
        for dx in (0, 1):
            d = np.zeros((32, 32), np.float32)
            d[16 + dy, 16 + dx] = 1.0
            out += float((_half_laplace(d) ** 2).sum())
    return out


def _blur_energy(g):
    b = cv2.GaussianBlur(g, (0, 0), 2)
    return float((cv2.Sobel(b, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(b, cv2.CV_32F, 0, 1) ** 2).mean())


def _blur_gain():
    d = np.zeros((64, 64), np.float32)
    d[32, 32] = 1.0
    return _blur_energy(d) * d.size


HALF_GAIN = _half_gain()
BLUR_GAIN = _blur_gain()


def _plane_noise_var(p, keep):
    """Fark kanalında Immerkær gürültü varyansı; güçlü gri kenarlar dışlanır."""
    v = np.abs(cv2.filter2D(p, -1, quality.IMMERKAER, borderType=cv2.BORDER_REFLECT))[1:-1, 1:-1]
    v = v[keep] if keep.sum() > 500 else v.ravel()
    return float(math.pi / 2 * (v.mean() / 6) ** 2)


def measure_frame(st, roi, sigma_n):
    """st: features.analyze çıktısı; roi: serinin ölçüm bölgesi (None: tüm kare)."""
    from .features import _main_faces
    img, gray = st["img"], st["gray"]
    g = gray.astype(np.float32)
    h, w = g.shape
    nv = sigma_n * sigma_n
    out = dict.fromkeys(NAMES, math.nan)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    center = mag[h // 4:3 * h // 4, w // 4:3 * w // 4]
    out["tenengrad_center"] = math.log1p(max(float((center ** 2).mean()) - nv * quality.SOBEL_NOISE_GAIN, 1.0))
    e = _half_laplace(gray) ** 2
    m = np.ones((h, w), np.uint8) if roi is None or (roi > 0).sum() < 100 else (roi > 0).astype(np.uint8)
    m = cv2.resize(m, (e.shape[1], e.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    out["laplace_half"] = math.log1p(max(float(e[m].mean() if m.any() else e.mean()) - nv * HALF_GAIN, 1.0))
    sharp = max(float((mag ** 2).mean()) - nv * quality.SOBEL_NOISE_GAIN, 1.0)
    out["reblur"] = min(1.0, math.sqrt(max(_blur_energy(g) - nv * BLUR_GAIN, 0.0) / sharp))
    raw = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    p = np.bincount(cv2.GaussianBlur(raw, (0, 0), 2).ravel(), minlength=256) / raw.size
    out["entropy"] = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    B, G, R = (c.astype(np.float32) for c in cv2.split(img))
    rg, yb = R - G, (R + G) / 2 - B
    keep = cv2.dilate(cv2.Canny(raw, 50, 150), np.ones((3, 3), np.uint8))[1:-1, 1:-1] == 0
    var = float(rg.var()) + float(yb.var()) - _plane_noise_var(rg, keep) - _plane_noise_var(yb, keep)
    out["colorfulness"] = float((math.sqrt(max(var, 0.0)) + 0.3 * math.hypot(rg.mean(), yb.mean())) / 100)
    ln = cv2.HoughLinesP(cv2.Canny(raw, 60, 160), 1, np.pi / 360, 80, minLineLength=max(1, w // 6), maxLineGap=8)
    total = 0.0 if ln is None else float(np.hypot(*(ln.reshape(-1, 4)[:, 2:] - ln.reshape(-1, 4)[:, :2]).T.astype(float)).sum())
    out["line_clutter"] = math.log1p(total / w)
    ys = np.nonzero(st["smask"])[0]
    if len(ys):
        out["subject_low"] = float(ys.mean() / max(1, h - 1) * 2 - 1)
    faces = _main_faces(st["roi_faces"])
    out["face_count"] = float(min(len(faces), 6))
    if faces:
        smile = [f.details["mouth"]["smile"] for f in faces if f.details.get("mouth")]
        blink = [f.blink for f in faces if f.blink == f.blink]
        out["smile"] = float(np.mean(smile)) if smile else math.nan
        out["blink"] = float(np.mean(blink)) if blink else math.nan
    return out


def closeness(states):
    """Her kare için: serinin diğer karelerinden bu kareye benzerlik dönüşümünün ortalama log ölçeği
    (pozitif: sahne bu karede daha yakından). Eşleşme bulunamazsa NaN."""
    n = len(states)
    if n < 2:
        return [math.nan] * n
    orb, bf = cv2.ORB_create(ORB_N), cv2.BFMatcher(cv2.NORM_HAMMING)
    keys = [orb.detectAndCompute(cv2.resize(s["gray"], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), None)
            for s in states]
    refs = set(range(n)) if n <= MAX_REFS + 1 else set(np.linspace(0, n - 1, MAX_REFS).round().astype(int).tolist())
    vals = [[] for _ in range(n)]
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
            M, inl = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=ORB_PX)
            if M is None or inl.sum() < ORB_MIN:
                continue
            z, r = math.log(math.hypot(M[0, 0], M[1, 0]) + 1e-9), math.atan2(M[1, 0], M[0, 0])
            if abs(z) > 1.2 or abs(r) > 0.6:      # olanaksız dönüşüm: yanlış eşleşme
                continue
            vals[j].append(z)
            vals[i].append(-z)
    return [float(np.mean(v)) if v else math.nan for v in vals]
