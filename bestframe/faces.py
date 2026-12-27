"""Yüz ve göz ölçütleri (Ders: Haar kaskadı, MediaPipe, YCbCr ten maskesi).

Haar: önden/profil yüz ve yüz içinde göz tespiti (karşılaştırma için basit göz kararı).
MediaPipe Face Landmarker: 478 işaret + blendshape katsayıları ->
    göz açıklık oranı (EAR, Soukupová & Čech 2016), göz kırpma katsayısı, iris konumu,
    baş yaw açısı. Her yüz için üç durumlu karar: açık / kapalı / belirsiz.
"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config
from .imageio import skin_mask_ycbcr, to_gray

# MediaPipe yüz ağı indisleri (p1..p6: köşe, üst, üst, köşe, alt, alt)
EYE_R = [33, 160, 158, 133, 153, 144]
EYE_L = [362, 385, 387, 263, 373, 380]
IRIS_R, IRIS_L = 468, 473

_haar = {}
_landmarker = None


def _cascade(path):
    key = str(path)
    if key not in _haar:
        c = cv2.CascadeClassifier(key)
        if c.empty():
            raise IOError(f"Haar kaskadı yüklenemedi: {path} (models/ klasörünü kontrol edin)")
        _haar[key] = c
    return _haar[key]


def mediapipe_available():
    """MediaPipe kurulu ve model dosyası yerinde mi? Değilse göz ölçütü kapatılır, hat çalışmaya devam eder."""
    try:
        import mediapipe  # noqa: F401
        from mediapipe.tasks.python import vision  # noqa: F401
    except Exception:
        return False
    return config.MP_FACE_LANDMARKER.exists()


def landmarker():
    global _landmarker
    if _landmarker is None:
        from mediapipe.tasks.python import BaseOptions, vision
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(config.MP_FACE_LANDMARKER)),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=6,
            min_face_detection_confidence=0.4,
            min_face_presence_confidence=0.4,
        )
        _landmarker = vision.FaceLandmarker.create_from_options(opts)
    return _landmarker


# ------------------------------------------------------------------ Haar
def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / float(aw * ah + bw * bh - inter + 1e-9)


def haar_faces(img):
    """Ten maskesiyle süzülmüş önden yüzler ve profil yüzler."""
    gray = cv2.equalizeHist(to_gray(img))
    min_size = (max(30, img.shape[1] // 30),) * 2
    frontal = _cascade(config.HAAR_FACE).detectMultiScale(gray, 1.1, 5, minSize=min_size)
    skin = skin_mask_ycbcr(img)
    faces = []
    for (x, y, w, h) in (frontal if len(frontal) else []):
        ratio = float((skin[y:y + h, x:x + w] > 0).mean())
        if ratio >= config.SKIN_MIN_RATIO:
            faces.append((int(x), int(y), int(w), int(h)))
    prof = []
    pc = _cascade(config.HAAR_PROFILE)
    for flip in (False, True):
        g = cv2.flip(gray, 1) if flip else gray
        for (x, y, w, h) in pc.detectMultiScale(g, 1.1, 5, minSize=min_size):
            if flip:
                x = gray.shape[1] - x - w
            prof.append((int(x), int(y), int(w), int(h)))
    return faces, prof


def haar_eye_state(img, face):
    """Ders yaklaşımı: yüzün üst yarısında Haar göz sayısı -> 2 açık, 0 kapalı, 1 belirsiz."""
    x, y, w, h = face
    roi = cv2.equalizeHist(to_gray(img[y:y + int(0.6 * h), x:x + w]))
    eyes = []
    for path in (config.HAAR_EYE, config.HAAR_EYE_GLASSES):
        eyes = _cascade(path).detectMultiScale(roi, 1.1, 6, minSize=(max(8, w // 10),) * 2)
        if len(eyes) >= 2:
            break
    n = min(len(eyes), 2)
    return {0: "kapalı", 1: "belirsiz", 2: "açık"}[n], n


# ------------------------------------------------------------- MediaPipe
def _pt(lms, i, w, h):
    return np.array([lms[i].x * w, lms[i].y * h])


def eye_aspect_ratio(lms, idx, w, h):
    p = [_pt(lms, i, w, h) for i in idx]
    return (np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2.0 * np.linalg.norm(p[0] - p[3]) + 1e-9)


def iris_position(lms, idx, iris, w, h):
    """Yatay konum (0..1, köşeler arası) ve nötr bakışa göre dikey iniş (göz genişliği oranı)."""
    a, b = _pt(lms, idx[0], w, h), _pt(lms, idx[3], w, h)
    c = _pt(lms, iris, w, h)
    if a[0] > b[0]:
        a, b = b, a
    width = np.linalg.norm(b - a) + 1e-9
    horiz = float(np.dot(c - a, b - a) / width ** 2)
    down = float(((c[1] - (a[1] + b[1]) / 2.0)) / width) - config.IRIS_DOWN_NEUTRAL
    return horiz, down


def yaw_deg(matrix):
    if matrix is None:
        return 0.0
    R = np.asarray(matrix)[:3, :3]
    return math.degrees(math.atan2(R[0, 2], R[2, 2]))


# ------------------------------------------------------------------ ağız / ifade
MOUTH_R, MOUTH_L = 61, 291          # dudak köşeleri (MOUTH_R görüntünün solunda)
LIP_IN_UP, LIP_IN_DOWN = 13, 14     # iç dudak orta noktaları
EYE_OUT_R, EYE_OUT_L = 33, 263      # göz dış köşeleri
NOSE_RIDGE = [168, 6, 197, 195, 5, 4]   # yüz orta çizgisi: kemik/kıkırdak, ifadeyle oynamaz
CHIN, BROW_MID = 152, 9


def _p3(lms, i, w, h):
    p = lms[i]
    return np.array([p.x * w, p.y * h, p.z * w], float)   # MediaPipe z, x ile aynı ölçektedir


def face_frame(lms, w, h):
    """Yüzün kendi 3B eksenleri: x göz dış köşesinden diğerine, y çeneden alın ortasına (x'e dik),
    z = x × y. Bu eksenlerde ölçülen değerler başın dönüklüğünden (yaw), eğikliğinden (roll) ve
    büyük ölçüde öne/arkaya eğilmesinden (pitch) arındırılmış olur. Ölçek: gözler arası uzaklık."""
    er, el = _p3(lms, EYE_OUT_R, w, h), _p3(lms, EYE_OUT_L, w, h)
    o = (er + el) / 2
    x = el - er
    iod = float(np.linalg.norm(x))
    x /= iod + 1e-9
    up = _p3(lms, BROW_MID, w, h) - _p3(lms, CHIN, w, h)
    y = up - x * (up @ x)
    y /= np.linalg.norm(y) + 1e-9
    z = np.cross(x, y)
    R = np.stack([x, y, z])
    return (lambda i: R @ (_p3(lms, i, w, h) - o) / iod), iod


def mouth_metrics(lms, w, h, bs):
    """Ağız ölçümleri (hepsi gözler arası uzaklığa bölünmüş, boyutsuz).

    tilt:    iki dudak köşesinin göz çizgisine göre dikey yükseklik farkı (yüz ekseninde).
    shift:   köşelerin yüz orta çizgisine (burun sırtı) yatay uzaklıkları farkı / ağız genişliği:
             ağız bir yana çekilmişse büyür.
    open:    iç dudak aralığı / ağız genişliği (konuşurken yarım açık ağız).
    tilt_2d: aynı dikey farkın görüntü düzleminde, poz düzeltmesiz hesabı (karşılaştırma için)."""
    f, iod = face_frame(lms, w, h)
    cr, cl = f(MOUTH_R), f(MOUTH_L)
    mid_x = float(np.mean([f(i)[0] for i in NOSE_RIDGE]))
    width = float(np.linalg.norm(cl - cr)) + 1e-9
    tilt = float(cl[1] - cr[1])
    shift = float(((cl[0] - mid_x) - (mid_x - cr[0])) / width)
    gap = float(np.linalg.norm(f(LIP_IN_UP) - f(LIP_IN_DOWN)))
    # 2B (poz düzeltmesiz): köşelerin göz çizgisine dik uzaklık farkı / 2B göz arası
    e_r, e_l = np.array([lms[EYE_OUT_R].x * w, lms[EYE_OUT_R].y * h]), np.array([lms[EYE_OUT_L].x * w, lms[EYE_OUT_L].y * h])
    m_r, m_l = np.array([lms[MOUTH_R].x * w, lms[MOUTH_R].y * h]), np.array([lms[MOUTH_L].x * w, lms[MOUTH_L].y * h])
    ex = (e_l - e_r) / (np.linalg.norm(e_l - e_r) + 1e-9)
    n = np.array([-ex[1], ex[0]])
    tilt_2d = float(((m_l - e_r) @ n - (m_r - e_r) @ n) / (np.linalg.norm(e_l - e_r) + 1e-9))
    smile = (bs.get("mouthSmileLeft", 0) + bs.get("mouthSmileRight", 0)) / 2
    return {"tilt": tilt, "shift": shift, "open": gap / width, "tilt_2d": tilt_2d,
            "width": width, "smile": smile, "jaw_open": bs.get("jawOpen", 0),
            "smile_asym": abs(bs.get("mouthSmileLeft", 0) - bs.get("mouthSmileRight", 0)),
            "side_pull": max(bs.get("mouthLeft", 0), bs.get("mouthRight", 0))}


def mouth_status(f):
    """Yüz için ağız kararı: ("düzgün" | "yamuk" | "konuşurken" | "ölçülemedi", gerekçe)."""
    m = f.details.get("mouth")
    if m is None:
        return "ölçülemedi", "ağız noktaları yok"
    if abs(f.yaw) > config.MOUTH_MAX_YAW:
        return "ölçülemedi", f"baş çok dönük (yaw {f.yaw:.0f}°)"
    if abs(m["tilt"]) > config.MOUTH_TILT_MAX:
        return "yamuk", f"dudak köşeleri arasında dikey fark {abs(m['tilt']):.3f} > {config.MOUTH_TILT_MAX}"
    if abs(m["shift"]) > config.MOUTH_SHIFT_MAX:
        return "yamuk", f"ağız bir yana çekik {abs(m['shift']):.3f} > {config.MOUTH_SHIFT_MAX}"
    if m["open"] > config.MOUTH_OPEN_MAX and m["smile"] < config.MOUTH_SMILE_EXEMPT:
        return "konuşurken", (f"ağız açıklığı {m['open']:.3f} > {config.MOUTH_OPEN_MAX}, "
                              f"gülümseme {m['smile']:.2f} < {config.MOUTH_SMILE_EXEMPT}")
    return "düzgün", ""


def eye_decision(ear, blink, look_down_bs, iris_down):
    """Tek göz için üç durumlu karar ve gerekçe."""
    look_down = look_down_bs >= config.LOOK_DOWN or iris_down >= config.IRIS_DOWN_OFFSET
    if look_down and ear >= config.EAR_DOWN_MIN:
        return "açık", "aşağı bakış (kapak inik, iris görünür)"
    if ear <= config.EAR_CLOSED and blink >= config.BLINK_OPEN:
        return "kapalı", "düşük EAR ve yüksek kırpma katsayısı"
    if blink >= config.BLINK_CLOSED and ear < config.EAR_OPEN:
        return "kapalı", "yüksek kırpma katsayısı"
    if ear >= config.EAR_OPEN and blink <= config.BLINK_CLOSED:
        return "açık", "yüksek EAR"
    return "belirsiz", "ara değerler (yarı kapalı olabilir)"


def combine_eyes(a, b):
    s = {a, b}
    if s == {"açık"} or s == {"açık", "belirsiz"}:
        return "açık"
    if s == {"kapalı"} or s == {"kapalı", "belirsiz"}:
        return "kapalı"
    return "belirsiz"


@dataclass
class FaceResult:
    box: tuple                    # x, y, w, h
    state: str                    # açık / kapalı / belirsiz
    reason: str
    evaluable: bool
    ear: float = float("nan")
    blink: float = float("nan")
    yaw: float = 0.0
    gaze: float = float("nan")    # 1: kameraya bakıyor
    gaze_label: str = ""
    haar_state: str = ""
    details: dict = field(default_factory=dict)


def analyze_faces(img):
    import mediapipe as mp
    h, w = img.shape[:2]
    haar_frontal, haar_prof = haar_faces(img)
    rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    res = landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    faces = []
    for k, lms in enumerate(res.face_landmarks):
        xs = np.array([p.x for p in lms]) * w
        ys = np.array([p.y for p in lms]) * h
        box = (int(max(0, xs.min())), int(max(0, ys.min())),
               int(min(w, xs.max()) - max(0, xs.min())), int(min(h, ys.max()) - max(0, ys.min())))
        bs = {c.category_name: c.score for c in res.face_blendshapes[k]} if res.face_blendshapes else {}
        yaw = yaw_deg(res.facial_transformation_matrixes[k]) if res.facial_transformation_matrixes else 0.0

        frontal_match = any(_iou(box, f) > 0.2 for f in haar_frontal)
        profile_match = any(_iou(box, f) > 0.2 for f in haar_prof)
        haar_state = haar_eye_state(img, box)[0] if box[2] > 20 else "belirsiz"

        ear_r, ear_l = eye_aspect_ratio(lms, EYE_R, w, h), eye_aspect_ratio(lms, EYE_L, w, h)
        hr, dr = iris_position(lms, EYE_R, IRIS_R, w, h)
        hl, dl = iris_position(lms, EYE_L, IRIS_L, w, h)
        # MediaPipe blendshape adları kişinin kendi sağ/soluna göredir; EYE_R görüntünün solundadır
        st_r, why_r = eye_decision(ear_r, bs.get("eyeBlinkRight", 0), bs.get("eyeLookDownRight", 0), dr)
        st_l, why_l = eye_decision(ear_l, bs.get("eyeBlinkLeft", 0), bs.get("eyeLookDownLeft", 0), dl)
        state = combine_eyes(st_r, st_l)
        reason = why_r if st_r == state else why_l

        evaluable = True
        if abs(yaw) > config.MAX_YAW_DEG:
            evaluable, reason = False, f"baş dönük (yaw {yaw:.0f}°)"
        elif profile_match and not frontal_match and abs(yaw) > config.PROFILE_MIN_YAW:
            evaluable, reason = False, "profil kaskadı tetiklendi"
        elif box[2] < config.MIN_FACE_WIDTH:
            evaluable, reason = False, f"yüz çok küçük ({box[2]} px)"
        if not evaluable:
            state = "belirsiz"

        horiz = (hr + hl) / 2.0
        down = (dr + dl) / 2.0
        gaze = max(0.0, 1.0 - abs(horiz - 0.5) / 0.22 - max(0.0, down) / 0.15)
        if down >= config.IRIS_DOWN_OFFSET:
            gl = "aşağı"
        elif horiz < 0.40:
            gl = "görüntünün soluna"
        elif horiz > 0.60:
            gl = "görüntünün sağına"
        else:
            gl = "kameraya"

        faces.append(FaceResult(
            box=box, state=state, reason=reason, evaluable=evaluable,
            ear=(ear_r + ear_l) / 2, blink=(bs.get("eyeBlinkRight", 0) + bs.get("eyeBlinkLeft", 0)) / 2,
            yaw=yaw, gaze=gaze, gaze_label=gl, haar_state=haar_state,
            details={"ear_r": ear_r, "ear_l": ear_l, "iris_h": horiz, "iris_down": down,
                     "look_down_bs": (bs.get("eyeLookDownRight", 0) + bs.get("eyeLookDownLeft", 0)) / 2,
                     "haar_frontal": frontal_match, "haar_profile": profile_match,
                     "eye_r": st_r, "eye_l": st_l,
                     # göz başına girdiler (eşik taraması kararı birebir yeniden üretebilsin diye)
                     "blink_r": bs.get("eyeBlinkRight", 0), "blink_l": bs.get("eyeBlinkLeft", 0),
                     "look_r": bs.get("eyeLookDownRight", 0), "look_l": bs.get("eyeLookDownLeft", 0),
                     "down_r": dr, "down_l": dl,
                     "mouth": mouth_metrics(lms, w, h, bs)},
        ))
    return faces, haar_frontal, haar_prof


def _nms(boxes, iou=0.3):
    keep = []
    for b in sorted(boxes, key=lambda b: -b[2] * b[3]):
        if all(_iou(b, k) < iou for k in keep):
            keep.append(b)
    return keep


def analyze_faces_hires(full, work_scale, known=(), det_side=None, max_faces=6):
    """Boydan çekimde yüz çalışma boyutunda MediaPipe'ın bulamayacağı kadar küçülür.
    Tam çözünürlükte (det_side'a küçültülmüş) Haar önden/profil adayları bulunur, her adayın çevresi
    (yüz genişliğinin üç katı) kırpılıp MediaPipe ile incelenir; kutular çalışma koordinatlarına çevrilir.
    known: çalışma boyutunda zaten bulunmuş yüz kutuları (yeniden incelenmez).
    work_scale: çalışma boyutu / tam boyut."""
    det_side = det_side or config.FACE_HIRES_DET_SIDE
    h, w = full.shape[:2]
    s = min(1.0, det_side / max(h, w))
    g0 = to_gray(cv2.resize(full, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
    gw = g0.shape[1]
    cand = []
    # Histogram eşitleme açık renkli düz arka planda (duvar) yüzü Haar için bozabiliyor; eşitlenmemiş
    # ve eşitlenmiş gri görüntünün adayları birleştirilir. Yanlış adayları MediaPipe eler.
    for g in (g0, cv2.equalizeHist(g0)):
        for path, flip in ((config.HAAR_FACE, False), (config.HAAR_PROFILE, False), (config.HAAR_PROFILE, True)):
            src = cv2.flip(g, 1) if flip else g
            for (x, y, bw, bh) in _cascade(path).detectMultiScale(src, 1.1, 5, minSize=(24, 24)):
                x = gw - x - bw if flip else x
                cand.append(tuple(int(round(v / s)) for v in (x, y, bw, bh)))   # tam boyut koordinatı
    known_full = [tuple(v / work_scale for v in b) for b in known]
    out = []
    for (x, y, bw, bh) in _nms(cand)[:max_faces]:
        if any(_iou((x, y, bw, bh), k) > 0.1 for k in known_full + [tuple(v / work_scale for v in f.box) for f in out]):
            continue
        cx, cy, side = x + bw / 2, y + bh / 2, 3.0 * max(bw, bh)
        x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        x1, y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
        crop = full[y0:y1, x0:x1]
        side_px = max(crop.shape[:2])
        if side_px > config.FACE_HIRES_CROP_SIDE:
            cs = config.FACE_HIRES_CROP_SIDE / side_px
        else:   # küçük kırpıntı MediaPipe için büyütülür; yüzün gerçek boyutu aşağıda ayrıca denetlenir
            cs = min(4.0, max(1.0, 512 / side_px))
        crop = cv2.resize(crop, None, fx=cs, fy=cs,
                          interpolation=cv2.INTER_AREA if cs < 1 else cv2.INTER_CUBIC) if cs != 1 else crop
        found, _, _ = analyze_faces(crop)
        for f in found:
            bx, by, bw2, bh2 = f.box
            if bw2 / cs < config.MIN_FACE_WIDTH and f.evaluable:   # büyütme ayrıntı eklemez
                f.evaluable, f.state, f.reason = False, "belirsiz", f"yüz çok küçük ({bw2 / cs:.0f} px)"
            f.box = tuple(int(round((o + v / cs) * work_scale)) for o, v in ((x0, bx), (y0, by), (0, bw2), (0, bh2)))
            f.box = (f.box[0], f.box[1], max(1, f.box[2]), max(1, f.box[3]))
            f.details["hires"] = True
            if all(_iou(f.box, o.box) < 0.3 for o in out):
                out.append(f)
    return out


def _analyze_crop(full, cx, cy, side, work_scale):
    """Tam görüntüde (cx, cy) merkezli kare bölgeyi kırpıp (gerekirse büyütüp) MediaPipe ile inceler;
    kutular çalışma koordinatına çevrilir. Büyütülen küçük yüzlerin gerçek boyutu denetlenir."""
    h, w = full.shape[:2]
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    crop = full[y0:y1, x0:x1]
    if crop.size == 0:
        return []
    side_px = max(crop.shape[:2])
    cs = (config.FACE_HIRES_CROP_SIDE / side_px if side_px > config.FACE_HIRES_CROP_SIDE
          else min(4.0, max(1.0, 512 / side_px)))
    if cs != 1:
        crop = cv2.resize(crop, None, fx=cs, fy=cs, interpolation=cv2.INTER_AREA if cs < 1 else cv2.INTER_CUBIC)
    out = []
    for f in analyze_faces(crop)[0]:
        bx, by, bw2, bh2 = f.box
        if bw2 / cs < config.MIN_FACE_WIDTH and f.evaluable:
            f.evaluable, f.state, f.reason = False, "belirsiz", f"yüz çok küçük ({bw2 / cs:.0f} px)"
        f.box = tuple(int(round((o + v / cs) * work_scale)) for o, v in ((x0, bx), (y0, by), (0, bw2), (0, bh2)))
        f.box = (f.box[0], f.box[1], max(1, f.box[2]), max(1, f.box[3]))
        out.append(f)
    return out


def retry_faces(full, work_scale, prior_boxes=(), tiles=True):
    """Yüz bulunamayan karede yeniden arama.
    1) prior_boxes: aynı sahnenin diğer karelerinde bulunan yüzlerin (çalışma koordinatı) çevresi,
       yüz genişliğinin 3,5 katı kırpılıp büyütülerek denenir (el, gözlük gibi kısmi örtmede işe yarar).
    2) Bulunamazsa görüntü üst üste binen pencerelerle taranır; bulunan yüz, tutarlı sonuç için
       kendisini ortalayan kırpıntıda yeniden incelenir."""
    found = []
    for (x, y, bw, bh) in prior_boxes:
        s = 1 / work_scale
        for f in _analyze_crop(full, (x + bw / 2) * s, (y + bh / 2) * s, 3.5 * max(bw, bh) * s, work_scale):
            f.details["retry"] = "sahnedeki yüz konumu"
            if all(_iou(f.box, o.box) < 0.3 for o in found):
                found.append(f)
    if found or not tiles:
        return found
    h, w = full.shape[:2]
    s = min(1.0, 1536 / max(h, w))
    small = cv2.resize(full, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else full
    H, W = small.shape[:2]
    T = min(512, H, W)
    st = T // 2
    ys = sorted(set(list(range(0, max(1, H - T + 1), st)) + [H - T]))
    xs = sorted(set(list(range(0, max(1, W - T + 1), st)) + [W - T]))
    cand = []
    for y in ys:
        for x in xs:
            for f in analyze_faces(small[y:y + T, x:x + T])[0]:
                bx, by, bw, bh = f.box
                cand.append(((x + bx) / s, (y + by) / s, bw / s, bh / s))
    for (x, y, bw, bh) in _nms(cand):
        for f in _analyze_crop(full, x + bw / 2, y + bh / 2, 3.0 * max(bw, bh), work_scale):
            f.details["retry"] = "pencereli tarama"
            if all(_iou(f.box, o.box) < 0.3 for o in found):
                found.append(f)
    return found


def face_mask(shape, faces, haar_boxes=()):
    """Netlik ölçümü için yüz bölgesi maskesi (MediaPipe kutuları, yoksa Haar)."""
    m = np.zeros(shape[:2], np.uint8)
    # Haar tek başına (MediaPipe doğrulaması olmadan) dokulu sahnelerde yanlış pozitif verdiğinden
    # yalnızca açıkça istenirse kullanılır.
    boxes = [f.box for f in faces] or list(haar_boxes)
    for (x, y, w, h) in boxes:
        m[y:y + h, x:x + w] = 255
    return m if boxes else None
