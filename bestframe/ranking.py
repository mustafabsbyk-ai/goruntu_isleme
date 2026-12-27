"""Seri içi göreli ölçütler + Bradley–Terry modeli + çekimser karar + karşıtlıklı açıklama.

Seri içi göreli ölçüt:  z_ik = (x_ik - ortalama_seri_k) / ölçek_k
Skor:                   s_i  = Σ_k w_k z_ik           (eksik ölçütler çıkarılır, ağırlıklar
                                                       kalan |w| toplamına yeniden normalleştirilir)
Bradley–Terry:          P(i ≻ j) = σ(s_i − s_j)
Ağırlıklar, insan tercih oranlarıyla (yumuşak etiket) L2 cezalı lojistik regresyonla öğrenilir.
"""
import json
import math
import warnings

import numpy as np

from . import config

NAMES = list(config.FEATURES)                       # temel ölçütler (ilk model)
ALL_NAMES = NAMES + list(config.EXTRA_FEATURES)     # tercih ölçütleriyle genişletilmiş model
LABELS = {**config.FEATURES, **config.EXTRA_FEATURES}
Z_CLIP = 3.0

# Eğitim yapılmadığında kullanılan, seri içi tipik sapma büyüklükleri (z ölçeği)
DEFAULT_SCALES = {
    "sharp_lapvar": 0.5, "sharp_tenengrad": 0.5, "motion_aniso": 0.1, "noise_sigma": 1.0,
    "clip_high": 0.05, "crushed_dark": 0.05, "exposure_dev": 0.08, "composition": 0.2,
    "eyes_open": 0.5, "gaze_center": 0.3,
}


def default_model():
    return {
        "features": NAMES,
        "weights": [config.FEATURES[n][1] for n in NAMES],
        "scales": [DEFAULT_SCALES[n] for n in NAMES],
        "trained": False,
    }


def load_model(path=config.WEIGHTS_FILE):
    try:
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        if m.get("features") in (NAMES, ALL_NAMES):
            return m
    except (OSError, ValueError):
        pass
    return default_model()


def save_model(model, path=config.WEIGHTS_FILE):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False, indent=2)


def matrix(feature_dicts, names=NAMES):
    return np.array([[d.get(n, math.nan) for n in names] for d in feature_dicts], float)


def relative(X, scales):
    """Seri ortalamasından sapma / genel ölçek. Eksik değer -> NaN korunur."""
    X = np.asarray(X, float)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = np.nanmean(X, axis=0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    # Aşırı uçların tek başına kararı belirlemesini önlemek için ±Z_CLIP ile sınırla
    return np.clip((X - mu) / np.asarray(scales, float), -Z_CLIP, Z_CLIP)


def series_scores(X, model, disabled=()):
    """Her kare için skor ve ölçüt katkıları. X'in sütunları ALL_NAMES sırasındadır; temel model ilk 10 sütunu
    kullanır. Eksik ölçüt: temel modelde kalan ağırlıklar yeniden normalleştirilir; model "renormalize": False
    taşıyorsa (genişletilmiş model) eksik ölçüt eğitimde olduğu gibi katkısız (seri ortalamasında) sayılır."""
    w = np.array(model["weights"], float)
    X = np.asarray(X, float)[:, :len(w)]
    for n in disabled:
        w[ALL_NAMES.index(n)] = 0.0
    Z = relative(X, model["scales"])
    avail = ~np.isnan(Z)
    total = np.abs(w).sum() + 1e-12
    contrib = np.zeros_like(Z)
    for i in range(len(Z)):
        a = avail[i] & (w != 0)
        norm = total / (np.abs(w[a]).sum() + 1e-12) if model.get("renormalize", True) else 1.0
        contrib[i, a] = w[a] * Z[i, a] * norm
    return contrib.sum(1), contrib


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def frame_all_clear(faces):
    """Karedeki tüm yüzlerde gözler açık olarak değerlendirilebildi mi (belirsiz/dönük yüz yok)?"""
    return bool(faces) and all(f.evaluable and f.state == "açık" for f in faces)


def frame_eye_openness(faces):
    """Karedeki gözü açık (değerlendirilebilen) yüzlerin en küçük EAR değeri; yoksa NaN."""
    v = [f.ear for f in faces if f.evaluable and f.state == "açık" and f.ear == f.ear]
    return float(min(v)) if v else math.nan


def face_tiers(X, openness=None, clear=None, n_faces=None, missing=None, rel_open=None):
    """Kişili seri önceliği (yalnızca seride en az bir karede gözler değerlendirilebildiyse).

    2: tüm değerlendirilebilen yüzlerde gözler açık ve bakış kameraya (gaze_center ≥ GAZE_OK)
    1: gözler açık ama kameraya bakılmıyor ya da bakış ölçülemedi
    0: gözlerin açık olduğu doğrulanamadı (kapalı, belirsiz ya da yüz bulunamadı)
    openness (frame_eye_openness) verilirse, göz açıklığı serideki en açık karenin EYE_REL_OPEN
    katından küçük olan kare "gözler kısık" sayılır ve en çok 1. düzeye iner: aynı kişide göreli
    karşılaştırma, kişiden kişiye değişen mutlak EAR eşiğinden daha güvenilirdir.
    clear (frame_all_clear) verilirse, bir yüzünün gözü belirsiz ya da başı dönük olan kare 2. düzeye çıkamaz.
    n_faces (kare başına yüz sayısı) verilirse kural yalnızca karelerin en az yarısında yüz bulunan
    serilere uygulanır: tek karedeki yanlış yüz tespiti (ör. karanlık, kumlu doku) seçimi belirlemesin.
    İnsanlar portrede önce gözlere bakar; bu nedenle göz kusuru, netlik gibi küçük farklarla telafi
    edilmez. Aynı düzeydeki kareler Bradley–Terry skoruyla sıralanır. Seride hiç yüz yoksa None.
    missing (kare başına bulunamayan seri kişisi sayısı) verilirse, kişilerden biri eksik olan karede
    herkesin gözünün açık olduğu doğrulanamadığından kare 0. düzeye iner.
    rel_open (kisiler.relative_openness) verilirse kısıklık openness yerine kişi bazında ölçülür:
    her kişinin göz açıklığı kendi en açık karesine oranlanır."""
    X = np.asarray(X, float)
    eyes, gaze = X[:, NAMES.index("eyes_open")], X[:, NAMES.index("gaze_center")]
    if np.all(np.isnan(eyes)):
        return None
    if n_faces is not None and sum(1 for n in n_faces if n > 0) < 0.5 * len(n_faces):
        return None
    t = np.where(eyes >= 1.0 - 1e-9, 1, 0)
    t = np.where((t == 1) & ~np.isnan(gaze) & (gaze >= config.GAZE_OK), 2, t)
    if clear is not None:
        t = np.where((t == 2) & ~np.asarray(clear, bool), 1, t)
    if rel_open is not None and np.any(~np.isnan(np.asarray(rel_open, float))):
        r = np.asarray(rel_open, float)
        t = np.where((t >= 1) & ~np.isnan(r) & (r < config.EYE_REL_OPEN), np.minimum(t, 1), t)
    elif openness is not None:
        o = np.asarray(openness, float)
        if np.any(~np.isnan(o)):
            squint = (t >= 1) & ~np.isnan(o) & (o < config.EYE_REL_OPEN * np.nanmax(o))
            t = np.where(squint, np.minimum(t, 1), t)
    if missing is not None:
        t = np.where(np.asarray(missing) > 0, 0, t)
    return t.tolist()


def blown_out(X, excluded=None):
    """Pozlama kuralı: kırpılmış parlak piksel oranı, serinin en az kırpılan adayından CLIP_RULE'dan fazla
    olan kareler. Kırpılan bölgedeki bilgi geri getirilemez; parlaklık artışı ise kontrastı ve netlik
    ölçülerini yükseltir, bu yüzden kayıp doğrusal skorda telafi edilebilir görünür."""
    c = np.asarray(X, float)[:, NAMES.index("clip_high")]
    keep = np.ones(len(c), bool) if excluded is None else ~np.asarray(excluded, bool)
    if config.CLIP_RULE is None or not keep.any():
        return [False] * len(c)
    return (c - np.nanmin(c[keep]) > config.CLIP_RULE).tolist()


def _sharp_enough(defects, i, j):
    """j, i'den belirgin biçimde bulanık değil mi? (kusur.soft_sharpness)"""
    return defects["sharp"][j] >= defects["sharp"][i] - config.NOISE_SHARP_DROP


def dark_and_noisy(defects, t, ex, blown):
    """Az pozlama ve gürültü kuralları (kusur.defects). Kare, aynı düzeydeki bir adaya göre belirgin biçimde az
    pozlanmış ya da olağan dışı gürültülüyse işaretlenir. Daha temiz kare bulanıksa gürültü kuralı uygulanmaz."""
    n = len(t)
    if defects is None:
        return [False] * n, [False] * n
    s = defects["noise"]
    ref = [[j for j in range(n) if j != i and not ex[j] and not blown[j] and t[j] == t[i]] for i in range(n)]
    dark = [config.DARK_RULE_SHADOW is not None and any(defects["dark"][i][j] for j in ref[i]) for i in range(n)]
    noisy = [config.NOISE_RULE is not None and
             any(s[i] - s[j] > config.NOISE_RULE and _sharp_enough(defects, i, j) for j in ref[i]) for i in range(n)]
    return dark, [bool(v) for v in noisy]


def select(X, model, abstain_prob=config.ABSTAIN_PROB, disabled=(), tiers=None, excluded=None, defects=None):
    """En iyi kare(ler)i seç. Fark güvenilir değilse ilk iki kare birlikte önerilir.
    tiers verilirse (face_tiers) önce düzeye, sonra skora göre sıralanır; ilk iki kare farklı
    düzeydeyse karar göz kuralına dayanır ve çekimser kalınmaz (rule=True).
    excluded: kesin eleme (ör. ağız yamuk). Elenen kare aday olmaz, sıralamada en sona gider; en az
    bir aday kalıyorsa seçim yalnızca adaylar arasından yapılır. Tek aday kalırsa o önerilir.
    Aynı düzeydeki kareler arasında önce pozlama kuralı (blown_out), sonra skor geçerlidir; ilk iki kareyi
    bu kural ayırıyorsa çekimser kalınmaz (exposure_rule=True).
    defects (kusur.defects) verilirse az pozlanmış ve olağan dışı gürültülü kareler de aynı biçimde geriye alınır;
    birinci kare ikinciden belirgin biçimde gürültülüyse iki kare birlikte önerilir (noise_abstain=True)."""
    s, contrib = series_scores(X, model, disabled)
    n = len(s)
    ex = [False] * n if excluded is None else [bool(e) for e in excluded]
    if all(ex):
        ex = [False] * n
    t = [0] * n if tiers is None else tiers
    blown = blown_out(X, ex)
    dark, noisy = dark_and_noisy(defects, t, ex, blown)
    bad = [a or b or c for a, b, c in zip(blown, dark, noisy)]
    order = np.array(sorted(range(n), key=lambda i: (ex[i], -t[i], bad[i], -s[i])))
    cand = [int(i) for i in order if not ex[i]]
    if len(cand) == 1:
        return {"order": order.tolist(), "scores": s.tolist(), "contrib": contrib,
                "best": [cand[0]], "prob": 1.0, "abstain": False, "rule": n > 1 and any(ex),
                "tiers": tiers, "excluded": ex, "blown": blown, "exposure_rule": False,
                "dark": dark, "noisy": noisy, "noise_rule": False, "noise_abstain": False}
    rule = tiers is not None and tiers[order[0]] > tiers[order[1]]
    a, b = int(order[0]), int(order[1])
    kusurlu = not rule and bad[b] and not bad[a] and not ex[b]
    exposure = kusurlu and (blown[b] or dark[b])
    p = 1.0 if rule or kusurlu else float(sigmoid(s[a] - s[b]))
    grainy = bool(defects is not None and config.NOISE_ABSTAIN is not None and not rule and not kusurlu and not ex[b] and
                  p >= abstain_prob and defects["noise"][a] - defects["noise"][b] > config.NOISE_ABSTAIN and
                  _sharp_enough(defects, a, b))
    abstain = p < abstain_prob or grainy
    best = [int(order[0]), int(order[1])] if abstain else [int(order[0])]
    return {"order": order.tolist(), "scores": s.tolist(), "contrib": contrib,
            "best": best, "prob": p, "abstain": abstain, "rule": rule, "tiers": tiers, "excluded": ex,
            "blown": blown, "exposure_rule": exposure, "dark": dark, "noisy": noisy,
            "noise_rule": kusurlu and not exposure, "noise_abstain": grainy}


def contrast(contrib, winner, loser, top=3):
    """Kazanan ile kaybeden arasındaki ölçüt bazında fark (pozitif: kaybeden geride)."""
    d = contrib[winner] - contrib[loser]
    idx = np.argsort(-d)
    return [(ALL_NAMES[k], float(d[k])) for k in idx if d[k] > 0.005][:top], \
           [(ALL_NAMES[k], float(d[k])) for k in idx[::-1] if d[k] < -0.005][:top]


def num(v, nd=2, sign=False):
    """Sayıyı Türkçe ondalık virgülüyle biçimlendirir (ör. 0,56)."""
    return f"{v:{'+' if sign else ''}.{nd}f}".replace(".", ",")


def contrast_text(contrib, winner, loser, loser_label="ikinci kare"):
    behind, ahead = contrast(contrib, winner, loser)
    fmt = num
    parts = [f"{LABELS[n][2]} {fmt(v)}" for n, v in behind]
    txt = f"{loser_label.capitalize()} " + (", ".join(parts) + " puan geride kaldı" if parts
                                            else "hiçbir ölçütte belirgin biçimde geride kalmadı")
    if ahead:
        txt += "; buna karşın " + ", ".join(f"{LABELS[n][2]} {fmt(-v)}" for n, v in ahead) + " puan önde"
    return txt + "."


# ---------------------------------------------------------------- eğitim
def pair_diffs(series_X, pairs, scales):
    """pairs: (seri_no, i, j, p_i) listesi -> fark matrisi ve hedef."""
    Zs = {k: relative(X, scales) for k, X in series_X.items()}
    D, y = [], []
    for sid, i, j, p in pairs:
        Z = Zs[sid]
        d = Z[i] - Z[j]
        D.append(np.where(np.isnan(d), 0.0, d))
        y.append(p)
    return np.array(D), np.array(y, float)


def robust_scales(series_X):
    """Seri içi sapmaların ölçüt bazında MAD tabanlı ölçeği."""
    devs = []
    for X in series_X.values():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nanmean(X, axis=0)
        devs.append(X - mu)
    dev = np.vstack(devs)
    s = []
    for k in range(dev.shape[1]):
        v = dev[:, k][~np.isnan(dev[:, k])]
        m = 1.4826 * np.median(np.abs(v)) if len(v) else 1.0
        if m < 1e-6:
            m = v.std() if len(v) and v.std() > 1e-6 else 1.0
        s.append(float(m))
    return s


def fit_bt(D, y, l2=1.0, iters=50, mask=None):
    """Newton yöntemiyle L2 cezalı lojistik regresyon (kesişimsiz; BT simetrik)."""
    d = D.shape[1]
    w = np.zeros(d)
    m = np.ones(d) if mask is None else np.asarray(mask, float)
    Dm = D * m
    for _ in range(iters):
        p = sigmoid(Dm @ w)
        g = Dm.T @ (p - y) + l2 * w
        H = (Dm * (p * (1 - p))[:, None]).T @ Dm + l2 * np.eye(d)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w * m


def fit_signed(D, y, signs, l2=1.0):
    """Ağırlıkları ölçütlerin anlamıyla uyumlu Bradley–Terry: işareti beklenenle çelişen ölçütlerden en büyük
    ağırlıklısı çıkarılır ve model yeniden uydurulur. Böylece her katkı sade dille doğru okunur."""
    signs = np.asarray(signs, float)
    keep = np.ones(D.shape[1])
    while True:
        w = fit_bt(D, y, l2=l2, mask=keep)
        wrong = np.where(w * signs < 0, np.abs(w), 0.0)
        if wrong.max() == 0:
            return w
        keep[int(np.argmax(wrong))] = 0.0


def pair_accuracy(D, y, w, min_agree=0.0):
    """Çoğunluk tercihine uyum. Eşit oylu çiftler dışlanır."""
    keep = (np.abs(y - 0.5) > 1e-9) & (np.maximum(y, 1 - y) >= min_agree)
    if keep.sum() == 0:
        return math.nan, 0
    m = D[keep] @ w
    # Skor farkı tam sıfırsa (ölçüt ayırt edemiyor) yarım puan verilir
    hit = np.where(m == 0, 0.5, ((m > 0) == (y[keep] > 0.5)).astype(float))
    return float(hit.mean()), int(keep.sum())
