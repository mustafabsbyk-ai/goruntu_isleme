"""Aynı sahneye ait karelerin gruplanması (Ders: renk uzayları, histogram, filtreleme, kenar bulma).

v2 — üç bileşenli uzaklık:
    d = w_renk · d_renk + w_gri · d_gri + w_gradyan · d_gradyan
  d_renk    : 2×2 bölgede HSV ton–doygunluk histogramları, bölge başına Bhattacharyya uzaklığı (ortalama)
  d_gri     : 32×32 gri görüntünün (z-normalize) ortalama mutlak farkı
  d_gradyan : 4×4 hücrede 8 yönlü Sobel gradyan yönü histogramının (HOG benzeri) Öklid uzaklığı
v3 (varsayılan) — v2 + geometrik doğrulama: v2 uzaklığı aday sınırının altındaki çiftlerde SIFT
  anahtar noktaları oran testiyle eşlenir, RANSAC homografisiyle doğrulanan eşleşme sayısı (n) kadar
  uzaklık azaltılır: d_v3 = max(0, d_v2 − β · min(1, n / τ)).
v1 (eski taban) — 0,5·(1 − HSV histogram korelasyonu) + 0,5·küçük gri fark.

Gruplama, ortalama bağlantılı hiyerarşik kümeleme ile yapılır. Kesme eşiği varsayılan olarak
klasördeki kare sayısına göre uyarlanır (adaptive_threshold); sabit eşik config'de seçilebilir.
"""
from collections import Counter

import cv2
import numpy as np

from . import config
from .imageio import resize_long, to_gray, to_hsv


# ------------------------------------------------------------------- v2
def _zscore(a):
    a = a.astype(np.float32)
    return (a - a.mean()) / (a.std() + 1e-6)   # parlaklık/kontrast farkına dayanıklı


def descriptor(img):
    """v2: (2×2 HSV histogramları, 32×32 gri, Sobel yön histogramı); v3: v2 + SIFT anahtar noktaları."""
    if config.CLUSTER_METHOD == "v1":
        return descriptor_v1(img)
    if config.CLUSTER_METHOD == "v3":
        return descriptor_v2(img) + (sift_keypoints(img),)
    return descriptor_v2(img)


def sift_keypoints(img):
    """Geometrik doğrulama için SIFT anahtar noktaları (konumlar, tanımlayıcılar)."""
    g = to_gray(resize_long(img, config.CLUSTER_SIFT_SIDE))
    kp, des = cv2.SIFT_create(nfeatures=config.CLUSTER_SIFT_N).detectAndCompute(g, None)
    if des is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    return np.float32([k.pt for k in kp]), des.astype(np.float32)


def geometric_inliers(ka, kb):
    """Oran testinden geçen eşleşmeler arasında RANSAC homografisiyle doğrulanan eşleşme sayısı.

    Aynı sahnenin kayan, yakınlaşan ya da çerçevesi değişen kareleri, küresel histogram ve küçük
    görüntü farkı büyük olsa bile çok sayıda geometrik olarak tutarlı eşleşme verir.

    Oran testi ve homografi yöne bağlıdır (A→B ile B→A farklı sayı verebilir). Sonucun karelerin
    klasördeki sırasına bağlı olmaması için yön sabit bir kuralla seçilir: anahtar noktası az olan
    kare sorgu olur; eşitlikte ilk tanımlayıcı satırı ve ilk nokta konumu karşılaştırılır.
    """
    def key(k):
        p, d = k
        return (len(d), d[:1].tobytes(), p[:1].tobytes())

    if key(kb) < key(ka):
        ka, kb = kb, ka
    (pa, da), (pb, db) = ka, kb
    if len(da) < 8 or len(db) < 8:
        return 0
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [a for a, *b in m if b and a.distance < config.CLUSTER_SIFT_RATIO * b[0].distance]
    if len(good) < 8:
        return len(good) // 2
    src = pa[[g.queryIdx for g in good]]
    dst = pb[[g.trainIdx for g in good]]
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, config.CLUSTER_RANSAC_PX)
    return int(mask.sum()) if mask is not None else 0


def descriptor_v2(img):
    img = resize_long(img, config.CLUSTER_WORK_SIDE)
    # Medyan filtre: gürültülü (ör. düşük ışık) karelerde histogramın yayılmasını önler
    img = cv2.medianBlur(img, 5)
    hsv, g = to_hsv(img), to_gray(img)

    # Renk: 2×2 bölge, her bölgede H×S histogramı (V dışarıda: pozlama farkına dayanıklı)
    h, w = g.shape
    hb, sb = config.CLUSTER_GRID_BINS
    cells = []
    for i in range(2):
        for j in range(2):
            sub = hsv[i * h // 2:(i + 1) * h // 2, j * w // 2:(j + 1) * w // 2]
            hist = cv2.calcHist([sub], [0, 1], None, [hb, sb], [0, 180, 0, 256]).ravel()
            cells.append(hist / (hist.sum() + 1e-9))
    color = np.sqrt(np.stack(cells)).astype(np.float32)          # Bhattacharyya için karekök

    # Yapı: küçültülmüş gri görüntü
    t = config.CLUSTER_TINY
    tiny = _zscore(cv2.resize(g, (t, t), interpolation=cv2.INTER_AREA)).ravel()

    # Kenar: Sobel gradyan yönü histogramı, 4×4 hücre × 8 yön, genlik ağırlıklı
    g2 = cv2.resize(g, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx, gy = cv2.Sobel(g2, cv2.CV_32F, 1, 0), cv2.Sobel(g2, cv2.CV_32F, 0, 1)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    bins = np.minimum((np.mod(ang, 180) / 22.5).astype(int), 7)
    hog = []
    for i in range(4):
        for j in range(4):
            sl = (slice(i * 32, (i + 1) * 32), slice(j * 32, (j + 1) * 32))
            hog.append(np.bincount(bins[sl].ravel(), weights=mag[sl].ravel(), minlength=8))
    hog = np.sqrt(np.concatenate(hog) / (np.sum(hog) + 1e-9))   # Hellinger normalleştirmesi
    hog = (hog / (np.linalg.norm(hog) + 1e-9)).astype(np.float32)
    return color, tiny, hog


_POOL_KP = None


def _pool_init(kp):
    global _POOL_KP
    _POOL_KP = kp


def _pool_inliers(pair):
    return geometric_inliers(_POOL_KP[pair[0]], _POOL_KP[pair[1]])


def distance_matrix(descs, workers=1):
    """Kare çiftleri arası uzaklık matrisi. workers > 1: v3 eşlemesi paralel süreçlerde (sonuç aynı)."""
    if config.CLUSTER_METHOD == "v1":
        return distance_matrix_v1(descs)
    color = np.stack([d[0] for d in descs]).astype(np.float64)     # N × 4 × bölme
    tiny = np.stack([d[1] for d in descs]).astype(np.float64)
    hog = np.stack([d[2] for d in descs]).astype(np.float64)
    n = len(descs)
    # Bhattacharyya: sqrt(1 − Σ sqrt(p·q)), bölge başına, sonra ortalama
    bc = np.einsum("icb,jcb->ijc", color, color)
    d_color = np.sqrt(np.clip(1.0 - bc, 0.0, 1.0)).mean(axis=2)
    d_tiny = np.empty((n, n))
    for i in range(n):
        d_tiny[i] = np.abs(tiny - tiny[i]).mean(axis=1)
    d_tiny = np.minimum(1.0, d_tiny / 1.6)                            # ~[0,1]
    d_hog = np.sqrt(np.clip(2.0 - 2.0 * hog @ hog.T, 0.0, 4.0))
    wc, wt, wh = config.CLUSTER_WEIGHTS
    D = wc * d_color + wt * d_tiny + wh * d_hog
    np.fill_diagonal(D, 0.0)
    if config.CLUSTER_METHOD == "v3":
        # Geometrik doğrulama: yalnızca aday çiftlerde (v2 uzaklığı sınırın altında) SIFT + RANSAC;
        # doğrulanan eşleşme arttıkça uzaklık en çok β kadar azaltılır.
        beta, tau = config.CLUSTER_GEO_BETA, config.CLUSTER_GEO_TAU
        ii, jj = np.where(np.triu(D < config.CLUSTER_GEO_CANDIDATE, 1))
        pairs = list(zip(ii.tolist(), jj.tolist()))
        if workers > 1 and len(pairs) > 2000:
            from multiprocessing import Pool
            with Pool(workers, initializer=_pool_init, initargs=([d[3] for d in descs],)) as pool:
                counts = pool.map(_pool_inliers, pairs, chunksize=500)
        else:
            counts = [geometric_inliers(descs[i][3], descs[j][3]) for i, j in pairs]
        for (i, j), inl in zip(pairs, counts):
            if inl:
                D[i, j] = D[j, i] = max(0.0, D[i, j] - beta * min(1.0, inl / tau))
    return D


# ------------------------------------------------------------------- v1 (eski taban)
def descriptor_v1(img):
    img = cv2.medianBlur(resize_long(img, config.CLUSTER_WORK_SIDE), 5)
    hsv = to_hsv(img)
    hist = cv2.calcHist([hsv], [0, 1], None, list(config.CLUSTER_HSV_BINS), [0, 180, 0, 256])
    cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
    t = config.CLUSTER_TINY
    tiny = _zscore(cv2.resize(to_gray(img), (t, t), interpolation=cv2.INTER_AREA))
    return hist.astype(np.float32), tiny


def distance_matrix_v1(descs):
    n = len(descs)
    D = np.zeros((n, n), np.float64)
    w = config.CLUSTER_W_HIST
    for i in range(n):
        for j in range(i + 1, n):
            corr = cv2.compareHist(descs[i][0], descs[j][0], cv2.HISTCMP_CORREL)
            d_hist = 1.0 - max(-1.0, min(1.0, corr))
            d_tiny = float(np.mean(np.abs(descs[i][1] - descs[j][1]))) / 1.6  # ~[0,1]
            D[i, j] = D[j, i] = w * d_hist + (1 - w) * min(1.0, d_tiny)
    return D


# ------------------------------------------------------------------- kümeleme
def linkage_merges(D):
    """Ortalama bağlantılı (UPGMA) kümelemenin birleşme sırası: [(yükseklik, a, b), ...].

    Her adımda en yakın iki küme birleştirilir; yeni kümenin uzaklıkları üye sayısıyla ağırlıklı
    ortalamadır. Birleşmeler bir kez hesaplanır, farklı eşikler için yeniden kullanılır.
    """
    n = D.shape[0]
    C = D.astype(np.float64).copy()
    np.fill_diagonal(C, np.inf)
    size = np.ones(n)
    merges = []
    for _ in range(n - 1):
        k = int(np.argmin(C))
        a, b = divmod(k, n)                 # satır öncelikli ilk en küçük: a < b
        h = C[a, b]
        if not np.isfinite(h):
            break
        merges.append((h, a, b))
        na, nb = size[a], size[b]
        row = (na * C[a] + nb * C[b]) / (na + nb)
        C[a, :] = row
        C[:, a] = row
        C[a, a] = np.inf
        C[b, :] = np.inf
        C[:, b] = np.inf
        size[a] += nb
    return merges


def labels_from_merges(merges, n, threshold):
    """Yüksekliği eşiği aşan ilk birleşmeye kadar olan birleşmelerden küme etiketleri."""
    parent = list(range(n))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for h, a, b in merges:
        if h > threshold:
            break
        parent[root(b)] = root(a)
    roots = [root(i) for i in range(n)]
    order = {}
    for r in roots:                         # etiketler, kümenin en küçük üye sırasına göre
        order.setdefault(r, len(order))
    return np.array([order[r] for r in roots], int)


def average_linkage(D, threshold):
    """Ortalama bağlantılı (UPGMA) kümeleme; küme etiketleri döner."""
    return labels_from_merges(linkage_merges(D), D.shape[0], threshold)


def adaptive_threshold(n_images):
    """Kesme eşiği, klasördeki kare sayısına göre: t(N) = a − b · ln N, ölçülen aralıkla sınırlı.

    Kare sayısı arttıkça birbirine benzeyen yabancı kare çiftlerinin sayısı N² ile, aynı serideki
    çiftlerin sayısı ise N ile büyür; sabit bir eşik büyük klasörlerde yanlış birleştirmeyi artırır.
    Katsayılar Photo Triage geliştirme serilerinde (scripts/eval_clustering.py --fit-adaptive)
    her seri sayısı için saflığı ≥ %93 tutan en büyük eşiğe uydurulmuştur.
    """
    a, b = config.CLUSTER_ADAPT_A, config.CLUSTER_ADAPT_B
    lo, hi = config.CLUSTER_ADAPT_RANGE
    return float(np.clip(a - b * np.log(max(n_images, 2)), lo, hi))


def cluster_images(images, threshold=None):
    """threshold verilmezse config.CLUSTER_ADAPTIVE'e göre uyarlanır ya da sabit eşik kullanılır."""
    if threshold is None:
        threshold = (adaptive_threshold(len(images)) if config.CLUSTER_ADAPTIVE
                     else config.CLUSTER_THRESHOLD)
    if len(images) == 1:
        return np.zeros(1, int)
    descs = [descriptor(im) for im in images]
    return average_linkage(distance_matrix(descs), threshold)


def purity(labels, truth):
    """Küme saflığı: her kümedeki en sık gerçek sınıfın toplam orana katkısı."""
    total = 0
    for c in set(labels):
        members = [t for l, t in zip(labels, truth) if l == c]
        total += Counter(members).most_common(1)[0][1]
    return total / len(labels)


def inverse_purity(labels, truth):
    """Ters saflık (bütünlük): tekil kümelerle saflığın şişirilmesini denetler."""
    return purity(truth, labels)
