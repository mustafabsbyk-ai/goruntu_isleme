"""Seçimin herkesin anlayacağı dilde açıklanması (teknik terim ve sayı kullanılmaz).

Teknik açıklama (ölçüt adları ve puan farkları) pipeline.explain_series'te kalır; arayüzde
"Teknik ayrıntılar" altında gösterilir.
"""
import math

import numpy as np

from . import config, ranking

# ölçüt grubu -> (ölçütler, önde: belirgin / hafif, geride: belirgin / hafif)
GROUPS = {
    "netlik": (("sharp_lapvar", "sharp_tenengrad", "tenengrad_center", "laplace_half", "reblur"), ("daha net", "biraz daha net"),
               ("daha bulanık", "biraz daha bulanık")),
    "hareket": (("motion_aniso",), ("kıpırdama izi taşımıyor", "kıpırdama izi daha az"),
                ("kıpırdama nedeniyle bulanık", "hafif kıpırdama izi var")),
    "kumlanma": (("noise_sigma",), ("daha az kumlu", "biraz daha az kumlu"),
                 ("daha kumlu (karıncalı)", "biraz daha kumlu")),
    "patlama": (("clip_high",), ("parlak yerler beyaza patlamamış",) * 2,
                ("parlak yerler beyaza patlamış", "parlak yerlerin bir kısmı beyaza patlamış")),
    "karanlik": (("crushed_dark",), ("karanlık yerlerdeki ayrıntı korunmuş",) * 2,
                 ("karanlık yerler simsiyah kalmış", "karanlık yerlerin bir kısmı simsiyah kalmış")),
    "isik": (("exposure_dev",), ("ışığı daha dengeli", "ışığı biraz daha dengeli"),
             ("ya çok karanlık ya çok parlak", "ışığı biraz dengesiz")),
    "kadraj": (("composition",), ("konu kadraja daha iyi yerleşmiş", "konu kadraja biraz daha iyi yerleşmiş"),
               ("kadrajı daha zayıf", "kadrajı biraz daha zayıf")),
    "renk": (("colorfulness",), ("renkleri daha canlı", "renkleri biraz daha canlı"),
             ("renkleri daha soluk", "renkleri biraz daha soluk")),
    "ton": (("entropy",), ("açık ve koyu tonları daha zengin", "açık ve koyu tonları biraz daha zengin"),
            ("açık ve koyu tonları daha sınırlı", "açık ve koyu tonları biraz daha sınırlı")),
    "sadelik": (("line_clutter",), ("görüntüsü daha sade", "görüntüsü biraz daha sade"),
                ("görüntüsü daha karışık", "görüntüsü biraz daha karışık")),
    "konum": (("subject_low",), ("konunun üstünde daha çok boşluk var",) * 2, ("konu kadrajın üst tarafında kalmış",) * 2),
    "yakinlik": (("closeness",), ("konuya daha yakın", "konuya biraz daha yakın"),
                 ("konuya daha uzak", "konuya biraz daha uzak")),
    "yuzler": (("face_count",), ("yüzler daha iyi görünüyor",) * 2, ("yüzler daha az görünüyor",) * 2),
    "gulus": (("smile",), ("gülümseme daha belirgin", "gülümseme biraz daha belirgin"),
              ("gülümseme daha az", "gülümseme biraz daha az")),
    "kirpma": (("blink",), ("gözler daha açık", "gözler biraz daha açık"), ("gözler daha kısık", "gözler biraz daha kısık")),
    "goz": (("eyes_open",), ("gözler açık",) * 2, ("gözler kapalı",) * 2),
    "bakis": (("gaze_center",), ("bakış kameraya daha yakın",) * 2, ("bakış kameradan daha uzak",) * 2),
}
SMALL, CLEAR = 0.02, 0.06     # katkı farkı: bunun altı söylenmez / "biraz" / belirgin


def _group_diffs(contrib, a, b):
    d = contrib[a] - contrib[b]
    out = {}
    for g, (names, *_rest) in GROUPS.items():
        out[g] = float(sum(d[k] for k in map(ranking.ALL_NAMES.index, names) if k < len(d)))
    return out


def _phrase(g, v, better):
    _, good, bad = GROUPS[g]
    return (good if better else bad)[0 if abs(v) >= CLEAR else 1]


def _join(parts):
    parts = [p for p in parts if p]
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " ve " + parts[-1]


def _maybe_down(f):
    """Kapalı kararında aşağı bakış belirtisi de var mı? Kapak irisi örttüğünden ikisi ayrılamaz."""
    d = f.details
    return (d.get("look_down_bs", 0) >= config.LOOK_DOWN or d.get("iris_down", 0) >= config.IRIS_DOWN_OFFSET)


def people_text(faces):
    """Bir karedeki yüzlerin durumu, sade dille. Yüz yoksa boş."""
    if not faces:
        return ""
    turned = [f for f in faces if abs(f.yaw) > config.MAX_YAW_DEG]
    closed = [f for f in faces if f.state == "kapalı"]
    opened = [f for f in faces if f.state == "açık"]
    away = [f for f in opened if f.gaze_label != "kameraya"]
    unsure = [f for f in faces if f.state == "belirsiz" and f not in turned]
    n = len(faces)
    if n == 1:
        f = faces[0]
        if f in turned:
            return "başı yana dönük"
        if f.state == "kapalı":
            return "gözler kapalı ya da aşağı bakıyor" if _maybe_down(f) else "gözler kapalı"
        if f.state == "belirsiz":
            return "gözler net görülemiyor"
        if f in away:
            yon = {"aşağı": "aşağı", "görüntünün soluna": "yana", "görüntünün sağına": "yana"}.get(f.gaze_label, "başka yöne")
            return f"gözler açık ama {yon} bakıyor"
        return "gözler açık, kameraya bakıyor"
    def who(lst, gen=True):
        if len(lst) == n:
            return ("ikisinin de" if n == 2 else "hepsinin") if gen else ("ikisi de" if n == 2 else "hiçbiri")
        return f"{len(lst)} kişinin" if gen else f"{len(lst)} kişi"
    parts = []
    if closed:
        parts.append(f"{who(closed)} gözü kapalı" + (" ya da aşağı bakıyor" if any(map(_maybe_down, closed)) else ""))
    if turned:
        parts.append(f"{who(turned)} başı dönük")
    if away:
        parts.append("hiçbiri kameraya bakmıyor" if len(away) == n else f"{who(away, False)} kameraya bakmıyor")
    if unsure:
        parts.append(f"{who(unsure)} gözü net görülemiyor")
    return f"{n} kişi: " + (_join(parts) if parts else "herkesin gözü açık")


def missing_text(frame):
    """Serideki kişilerden bu karede bulunamayanlar (kareler arası kişi eşleştirmesi)."""
    m = frame.info.get("missing_people") or []
    if not m:
        return ""
    who = "1 kişinin" if len(m) == 1 else f"{len(m)} kişinin"
    return f"{who} yüzü bulunamadı (dönmüş ya da kadraj dışında olabilir)"


def frame_people_text(frame):
    """Karedeki yüzlerin durumu ve eksik kişiler, sade dille."""
    seen, miss = people_text(frame.info["faces"]), missing_text(frame)
    if miss and seen:
        n = len(frame.info["faces"])
        if seen.startswith(f"{n} kişi: "):
            seen = f"görünen {n} kişi: " + seen[len(f"{n} kişi: "):].replace("herkesin gözü açık", "gözleri açık")
        else:
            seen = "görünen kişi: " + seen
    return "; ".join(t for t in (seen, miss) if t)


def _tier_reason(frames, tiers, openness, i, squint=None):
    """Kişili seri kuralıyla geride kalan karenin nedeni."""
    t = tiers[i]
    txt = frame_people_text(frames[i])
    if t == 0 and missing_text(frames[i]):
        return txt
    if t == 1 and frames[i].info["faces"] and not all(f.evaluable and f.state == "açık" for f in frames[i].info["faces"]):
        return txt
    if t == 1 and squint is not None:
        if squint[i]:
            return "gözler kısık ya da yarı kapalı" if len(frames[i].info["faces"]) < 2 else \
                "bir kişinin gözleri kısık ya da yarı kapalı"
    elif t == 1 and openness is not None:
        o = np.asarray(openness, float)
        if not math.isnan(o[i]) and o[i] < config.EYE_REL_OPEN * np.nanmax(o):
            return "gözler kısık ya da yarı kapalı"
    if t == 0 and not frames[i].info["faces"]:
        return "yüz bulunamadı (kişi dönük, çok uzakta ya da kadraj dışında olabilir)"
    return txt or "gözler değerlendirilemedi"


def summarize(res, sel, openness=None, squint=None):
    """SeriesResult için sade özet: (başlık, açıklama satırları, kare başına not sözlüğü)."""
    frames, order, contrib = res.frames, res.order, sel["contrib"]
    tiers = sel.get("tiers")
    notes = {}
    for k, f in enumerate(frames):
        notes[k] = frame_people_text(f)
    if len(frames) == 1:
        return "Bu sahnede tek fotoğraf var.", [], notes

    w, r = order[0], order[1]
    name = lambda i: frames[i].path.name  # noqa: E731
    lines = []
    if tiers is not None and max(tiers) < 2:
        lines.append("Hiçbir fotoğrafta gözler açıkken kameraya bakılmıyor; aşağıdakiler eldeki en iyi seçenekler."
                     if max(tiers) == 1 else "Hiçbir fotoğrafta gözlerin açık olduğu doğrulanamadı.")
    if sel.get("noise_abstain"):
        head = f"Kesin bir seçim yapılmadı; ikisinden birini seçebilirsiniz: {name(w)} ya da {name(r)}."
        lines.append(f"{name(w)}: daha çok beğenilebilir ama belirgin biçimde kumlu (gürültülü); {name(r)} daha temiz.")
    elif res.abstain:
        head = (f"İki fotoğraf neredeyse aynı kalitede; ikisinden birini seçebilirsiniz: "
                f"{name(w)} ya da {name(r)}.")
        d = _group_diffs(contrib, w, r)
        pro = [_phrase(g, v, True) for g, v in sorted(d.items(), key=lambda x: -x[1]) if v >= SMALL][:2]
        con = [_phrase(g, -v, True) for g, v in sorted(d.items(), key=lambda x: x[1]) if v <= -SMALL][:2]
        if pro or con:
            lines.append(f"{name(w)}: " + (_join(pro) if pro else "belirgin bir üstünlüğü yok") +
                         (f"; {name(r)} ise {_join(con)}." if con else "."))
    else:
        kural = sel.get("exposure_rule") or sel.get("noise_rule")
        n_cand = len(frames) - len(res.eliminated)
        if res.eliminated and n_cand == 1:
            strength = "diğer fotoğraf elendi" if len(frames) == 2 else "diğer fotoğraflar elendi"
        elif sel.get("rule") or kural:
            strength = "açık farkla"
        else:
            strength = "açık farkla" if res.prob >= 0.65 else "az farkla"
        head = f"Önerilen fotoğraf: {name(w)} ({strength})."
        if res.eliminated and n_cand == 1:
            pass
        elif sel.get("rule"):
            lines.append("Kişili fotoğraflarda önce gözlere bakılır; diğer fotoğrafların gözlerle ilgili "
                         "sorunu aşağıda yazıyor.")
        if kural and not (res.eliminated and n_cand == 1):
            lines.append("Neden: diğer fotoğrafta " + (
                "parlak yerlerin büyük bölümü beyaza patlamış; buradaki ayrıntı geri getirilemez." if sel["blown"][r] else
                "aynı yerler belirgin biçimde karanlık kalmış." if sel["dark"][r] else "belirgin kumlanma (gürültü) var."))
        d = _group_diffs(contrib, w, r)
        pro = [_phrase(g, v, True) for g, v in sorted(d.items(), key=lambda x: -x[1]) if v >= SMALL][:3]
        if not kural and pro and not sel.get("rule"):
            lines.append("Neden: " + _join(pro) + ".")
    # diğer kareler
    for i in order[1:]:
        if res.abstain and i == r:
            continue
        if i in res.eliminated:
            why = "elendi: " + res.eliminated[i]
        elif tiers is not None and tiers[i] < tiers[w]:
            why = _tier_reason(frames, tiers, openness, i, squint)
        elif sel["blown"][i] and not sel["blown"][w]:
            why = "parlak yerlerin büyük bölümü beyaza patlamış"
        elif sel["dark"][i] and not sel["dark"][w]:
            why = "belirgin biçimde karanlık kalmış"
        elif sel["noisy"][i] and not sel["noisy"][w]:
            why = "belirgin biçimde kumlu (gürültülü)"
        else:
            d = _group_diffs(contrib, w, i)
            behind = [_phrase(g, v, False) for g, v in sorted(d.items(), key=lambda x: -x[1]) if v >= SMALL][:2]
            why = _join(behind) if behind else "önerilenle neredeyse aynı"
        lines.append(f"{name(i)}: {why}.")
    return head, lines, notes
