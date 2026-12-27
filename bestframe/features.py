"""Bir kare için tüm ölçütlerin hesaplanması.

Akış (iki aşamalı):
  analyze():
    1. Kare çalışma boyutuna küçültülür, gri tona çevrilir.
    2. Pozlama: kırpılmış parlak oran; karanlıksa gama düzeltmesi -> sonraki ölçütler
       düzeltilmiş kare üzerinde (kurtarılabilir pozlama).
    3. Yüz/göz analizi (Haar + MediaPipe).
    4. Konu maskesi: Otsu eşikli Canny + kapama + delik doldurma.
  measure(roi):
    5. Gürültü (Immerkær) -> gürültüye göre Gauss -> ölçüm bölgesinde netlik.
    6. Hareket bulanıklığı yönü ve kaynağı, kompozisyon, göz/bakış ölçütleri.

Ölçüm bölgesi (ROI): MediaPipe yüzü varsa yüz kutuları; yoksa konu maskesi. Seri içinde
karelerin aynı bölgede karşılaştırılabilmesi için pipeline, seri kareleri konu maskelerinin
birleşimini ortak ROI olarak verir (series_roi).
"""
import math

import cv2
import numpy as np

from . import kusur, quality, tercih
from .config import WORK_LONG_SIDE
from .imageio import image_shape, read_image, resize_long, to_gray
from .quality import recover_dark


def common_side(images):
    """Seride ortak ölçüm boyutu: en küçük karenin uzun kenarı (en çok WORK_LONG_SIDE)."""
    return min([WORK_LONG_SIDE] + [max(image_shape(images, i)) for i in range(len(images))])


def analyze(img, use_faces=True, long_side=None):
    """long_side: ölçüm boyutu (varsayılan WORK_LONG_SIDE); seride ortak ölçek için compute_series verir."""
    full = img
    img = resize_long(img, long_side or WORK_LONG_SIDE)
    gray0 = to_gray(img)
    expo, gray = quality.exposure(gray0)
    img_c = recover_dark(img, expo["gamma"])
    faces, haar_f, haar_p, roi_faces = [], [], [], []
    from . import config
    if use_faces:
        from .faces import analyze_faces, analyze_faces_hires
        faces, haar_f, haar_p = analyze_faces(img_c)
        roi_faces = list(faces)
        scale = img.shape[1] / full.shape[1]
        if config.FACE_HIRES:   # küçük (uzak) yüzler tam çözünürlükte, kırpılarak aranır
            faces = faces + analyze_faces_hires(recover_dark(full, expo["gamma"]), scale,
                                                known=[f.box for f in faces])
        faces = _main_faces(faces)   # asıl kişiler: en büyük yüzün en az FACE_MAIN_FRAC'i boyutundakiler
    smask, t_otsu = quality.subject_mask(gray, img=img_c)
    # roi_faces: çalışma boyutunda bulunan yüzler. Netlik, hareket ve kompozisyonun ölçüm bölgesi yalnızca
    # bunlardan kurulur; Bradley–Terry ağırlıkları bu tanımla öğrenildi. Tam çözünürlükte bulunan küçük
    # yüzler göz, ağız ve kişi denetiminde kullanılır, ölçüm bölgesini değiştirmez.
    return {"img": img, "gray": gray, "expo": expo, "faces": faces, "roi_faces": roi_faces, "haar_f": haar_f,
            "haar_p": haar_p, "smask": smask, "t_otsu": t_otsu}


def own_roi(st):
    if st["roi_faces"]:
        from .faces import face_mask
        return face_mask(st["gray"].shape, st["roi_faces"]), "yüz bölgesi"
    if st["smask"].sum() > 0:
        return st["smask"], "konu maskesi"
    return None, "tüm kare"


def series_roi(states):
    """Seri için ortak ölçüm bölgesi: karelerin en az yarısında yüz varsa her kare kendi yüzü, yoksa
    maskelerin birleşimi. Yarı koşulu, tek bir karedeki sahte (ya da arka plandaki) yüzün serinin
    geri kalanını tüm kareden ölçtürmesini önler (kesin eleme ve yeniden aramadaki koşulla aynı)."""
    n_face = sum(bool(st["roi_faces"]) for st in states)
    if n_face and n_face >= 0.5 * len(states):
        return [own_roi(st) if st["roi_faces"] else (None, "tüm kare") for st in states]
    h, w = states[0]["gray"].shape
    union = np.zeros((h, w), np.uint8)
    for st in states:
        m = st["smask"]
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        union |= m
    if union.sum() == 0:
        return [(None, "tüm kare")] * len(states)
    out = []
    for st in states:
        hh, ww = st["gray"].shape
        m = union if (hh, ww) == (h, w) else cv2.resize(union, (ww, hh), interpolation=cv2.INTER_NEAREST)
        out.append((m, "ortak konu maskesi"))
    return out


def measure(st, roi=None, roi_kind=None, keep_mask=False):
    if roi_kind is None:
        roi, roi_kind = own_roi(st)
    gray, expo, faces = st["gray"], st["expo"], st["faces"]
    sigma_n = quality.noise_sigma_immerkaer(gray)
    sh = quality.sharpness(gray, roi, sigma_n)
    motion = quality.motion_analysis(gray, roi if roi is not None else st["smask"])
    comp = quality.composition(roi if roi_kind == "yüz bölgesi" else st["smask"])

    evaluable = [f for f in faces if f.evaluable and f.state != "belirsiz"]
    eyes = float(np.mean([f.state == "açık" for f in evaluable])) if evaluable else math.nan
    open_faces = [f for f in faces if f.evaluable and f.state == "açık"]
    # Başı belirgin biçimde dönük yüzde göz değerlendirilemez ama kameraya bakmadığı kesindir: bakış 0.
    from . import config
    turned = [f for f in faces if abs(f.yaw) > config.MAX_YAW_DEG]
    g_vals = [f.gaze for f in open_faces] + [0.0] * len(turned)
    gaze = float(np.mean(g_vals)) if g_vals else math.nan

    feats = {
        "sharp_lapvar": sh["lapvar"],
        "sharp_tenengrad": sh["tenengrad"],
        "motion_aniso": motion["aniso_subject"],
        "noise_sigma": sigma_n,
        "clip_high": expo["clip_high"],
        "crushed_dark": expo["crushed_dark"],
        "exposure_dev": expo["exposure_dev"],
        "composition": comp["composition"],
        "eyes_open": eyes,
        "gaze_center": gaze,
    }
    info = {
        "size": gray.shape,
        "lapvar_raw": sh["lapvar_raw"],
        "gauss_sigma": sh["gauss_sigma"],
        "noise_median_residual": quality.noise_median_residual(gray),
        "mean_brightness": expo["mean"],
        "gamma": expo["gamma"],
        "otsu_threshold": st["t_otsu"],
        "roi": roi_kind,
        "motion": motion,
        "centroid": comp.get("centroid"),
        "faces": faces,
        "haar_faces": st["haar_f"],
        "haar_profiles": st["haar_p"],
    }
    if keep_mask:
        info["subject_mask"] = st["smask"]
    return feats, info


def compute_features(img, use_faces=True, keep_mask=False):
    """Tek kare için (seri bağlamı olmadan) ölçütler."""
    return measure(analyze(img, use_faces), keep_mask=keep_mask)


def _main_faces(faces):
    if not faces:
        return faces
    from . import config
    wmax = max(f.box[2] for f in faces)
    return [f for f in faces if f.box[2] >= config.FACE_MAIN_FRAC * wmax]


def compute_series(images, use_faces=True, progress=None):
    """images: dizi listesi ya da imageio.LazyImages. Bütün kareler ortak boyutta ölçülür (common_side)."""
    side = common_side(images)
    states = []
    for i in range(len(images)):
        states.append(analyze(images[i], use_faces, long_side=side))
        if progress:
            progress(i + 1, len(images))
    if use_faces and sum(bool(st["faces"]) for st in states) >= 0.5 * len(states):
        # Sahnenin karelerinin en az yarısında yüz varken bu karede bulunamadıysa: o konumlarda kırpıp
        # büyüterek, olmazsa pencereli taramayla yeniden ara (el ya da gözlükle kısmi örtme).
        # Yarı koşulu, gürültülü tek bir karedeki sahte yüzün aramayı tetiklemesini önler.
        from .faces import retry_faces
        for i, st in enumerate(states):
            if st["faces"]:
                continue
            scale = st["img"].shape[1] / images[i].shape[1]
            prior = [f.box for j, o in enumerate(states) if j != i for f in o["faces"]]
            full = recover_dark(images[i], st["expo"]["gamma"])
            st["faces"] = _main_faces(retry_faces(full, scale, prior))
    people = _link_people(images, states) if use_faces else None
    rois = series_roi(states)
    out = [measure(st, r, k) for st, (r, k) in zip(states, rois)]
    for (feats, _), st, (r, _), near in zip(out, states, rois, tercih.closeness(states)):
        feats.update(tercih.measure_frame(st, r, feats["noise_sigma"]), closeness=near)
    fark = kusur.measure([to_gray(st["img"]) for st in states])   # gama uygulanmamış gri kareler
    for i, (_, info) in enumerate(out):
        info["flat_noise"] = fark["noise"][i]
        info["kusur"] = fark
        info["missing_people"] = people["missing"][i] if people else []
        info["n_people"] = len(people["series"]) if people else 0
        info["work_side"] = side
        info["native_side"] = max(image_shape(images, i))
    return out


def _link_people(images, states):
    """Kareler arası kişi eşleştirmesi. Serinin bir kişisi bir karede bulunamadıysa, beklenen konumunda
    kırpılıp büyütülerek yeniden aranır; yine bulunamazsa kare için "eksik kişi" olarak kaydedilir.
    Her yüze details["kisi"] (1'den başlayan, soldan sağa) yazılır."""
    from . import kisiler
    from .faces import _analyze_crop, _iou
    sizes = [(st["img"].shape[1], st["img"].shape[0]) for st in states]
    fls = [st["faces"] for st in states]
    ids, n = kisiler.match_people(fls, sizes)
    series = kisiler.series_people(ids, n)
    if len(states) > 1 and series:
        added = False
        for i, st in enumerate(states):
            for p in series:
                if p in ids[i]:
                    continue
                box = kisiler.expected_box(fls, ids, sizes, p, sizes[i])
                if box is None:
                    continue
                scale = sizes[i][0] / images[i].shape[1]
                x, y, bw, bh = box
                full = recover_dark(images[i], st["expo"]["gamma"])
                for f in _analyze_crop(full, (x + bw / 2) / scale, (y + bh / 2) / scale,
                                       3.0 * max(bw, bh) / scale, scale):
                    if _iou(f.box, box) > 0.2 and all(_iou(f.box, o.box) < 0.3 for o in st["faces"]):
                        f.details["retry"] = "kişinin diğer karelerdeki konumu"
                        st["faces"] = st["faces"] + [f]
                        added = True
                        break
        if added:
            fls = [st["faces"] for st in states]
            ids, n = kisiler.match_people(fls, sizes)
            series = kisiler.series_people(ids, n)
    rank = {p: k + 1 for k, p in enumerate(series)}
    for fl, il in zip(fls, ids):
        for f, k in zip(fl, il):
            f.details["kisi"] = rank.get(k)          # seri kişisi değilse None (geçici yüz)
    missing = [[rank[p] for p in series if p not in il] for il in ids]
    return {"ids": ids, "series": series, "missing": missing,
            "rel_open": kisiler.relative_openness(fls, ids)}


def features_from_path(path, **kw):
    return compute_features(read_image(path), **kw)
