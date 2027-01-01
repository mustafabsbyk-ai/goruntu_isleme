"""Seçim sonuçlarının tek dosyalık (gömülü küçük resimli) HTML raporu ve JSON dökümü."""
import base64
import html
import json
import re

import cv2
import numpy as np

from . import config, ranking
from .gorunum import CARPI, CEMBER, CSS, SHARED_JS
from .imageio import read_image, resize_long


def thumb(frame, size=420):
    ok, buf = cv2.imencode(".jpg", resize_long(read_image(frame.path), size), [cv2.IMWRITE_JPEG_QUALITY, 84])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def _face_boxes(frame):
    """Yüz kutuları görüntünün üzerine çizilmez; istenince gösterilen katman olarak (yüzde konumla) verilir."""
    h, w = frame.info["size"]
    cls = {"açık": "acik", "kapalı": "kapali", "belirsiz": "belirsiz"}
    return "".join(f"<i class='yuz y-{cls[f.state]}' style='left:{100 * f.box[0] / w:.1f}%;top:{100 * f.box[1] / h:.1f}%;"
                   f"width:{100 * f.box[2] / w:.1f}%;height:{100 * f.box[3] / h:.1f}%'></i>" for f in frame.info["faces"])


def _bars(contrib):
    m = max(0.5, float(np.abs(contrib).max()))
    rows = []
    for n, v in zip(ranking.ALL_NAMES, contrib):
        if abs(v) < 1e-9:
            continue
        pct = abs(v) / m * 50
        side = f"left:50%;width:{pct:.1f}%" if v > 0 else f"left:{50 - pct:.1f}%;width:{pct:.1f}%"
        cls = "arti" if v > 0 else "eksi"
        txt = ranking.num(v, sign=True)
        if txt in ("+0,00", "-0,00"):
            txt = "0,00"
        rows.append(f'<div class="cubuk"><span>{html.escape(ranking.LABELS[n][0])}</span>'
                    f'<span class="yol"><i class="{cls}" style="{side}"></i></span>'
                    f'<span class="deg">{txt}</span></div>')
    return "".join(rows)


def _face_tech(frame):
    """Teknik ayrıntılarda yüz başına göz ve ağız ölçümleri ile eşikler."""
    rows = []
    for k, f in enumerate(frame.info["faces"], 1):
        m = f.details.get("mouth")
        ms = dict(zip(range(len(frame.info.get("mouth", []))), frame.info.get("mouth", []))).get(k - 1)
        kisi = f.details.get("kisi")
        r = [(f"kişi {kisi} (soldan)" if kisi else f"yüz {k} (seride eşleşmedi)") +
             f": göz {f.state} ({f.reason}); yaw {f.yaw:.0f}°"]
        if f.details.get("retry"):
            r.append(f"yeniden aramayla bulundu ({f.details['retry']})")
        if m:
            r.append(f"ağız: dikey fark {abs(m['tilt']):.3f} (eşik {config.MOUTH_TILT_MAX}), yana kayma "
                     f"{abs(m['shift']):.3f} (eşik {config.MOUTH_SHIFT_MAX}), açıklık {m['open']:.3f} "
                     f"(eşik {config.MOUTH_OPEN_MAX}, gülümseme {m['smile']:.2f}; muafiyet ≥ {config.MOUTH_SMILE_EXEMPT}); "
                     f"poz düzeltmesiz dikey fark {abs(m['tilt_2d']):.3f}; ağız ölçümü yaw ≤ {config.MOUTH_MAX_YAW:.0f}°")
        if ms:
            r.append(f"ağız kararı: {ms[0]}" + (f" — {ms[1]}" if ms[1] else ""))
        rows.append("<li>" + html.escape(re.sub(r"(\d)\.(\d)", r"\1,\2", "; ".join(r))) + "</li>")
    miss = frame.info.get("missing_people") or []
    if miss:
        rows.append("<li>" + html.escape("bulunamayan kişi: " + ", ".join(f"kişi {m}" for m in miss) +
                                         " (beklenen konumda yeniden arandı)") + "</li>")
    if not rows:
        return "<ul class=notlar><li>yüz bulunamadı (yeniden arama dahil)</li></ul>"
    return "<ul class=notlar>" + "".join(rows) + "</ul>"


def series_head(r):
    if len(r.frames) == 1:
        return "tek kare"
    if r.abstain:
        return "iki kare birlikte önerildi"
    if r.exposure_rule:
        return "pozlama kuralıyla seçildi"
    if r.noise_rule:
        return "gürültü kuralıyla seçildi"
    return "göz kuralıyla seçildi" if r.rule else f"seçim güveni P = {ranking.num(r.prob)}"


def _frame_line(r, idx):
    """Kare kartının altındaki sade not: önerilen karede yüz durumu, diğerlerinde geride kalma nedeni."""
    name = r.frames[idx].path.name
    for line in r.summary:
        if line.startswith(name + ": "):
            return line[len(name) + 2:].rstrip(".")
    return r.notes.get(idx, "")


def _kare(r, k, idx, rank, live):
    """Tek karenin kartı. live: arayüzde "tut" kutusu eklenir."""
    f, best, elim = r.frames[idx], idx in r.best, r.eliminated.get(idx)
    name, m = html.escape(f.path.name), f.info
    line = _frame_line(r, idx)
    meta = (f"skor {ranking.num(f.score, sign=True)} · gürültü σ {ranking.num(f.feats['noise_sigma'], 1)} · "
            f"Laplace ham/düzeltilmiş {ranking.num(m['lapvar_raw'])}/{ranking.num(f.feats['sharp_lapvar'])} · "
            f"ölçüm bölgesi: {m['roi']}")
    notes = "".join(f"<li>{html.escape(t)}</li>" for t in m.get("notes", []))
    img = f"<img src='{thumb(f, 1100 if best else 640)}' alt='{name}' loading=lazy>{_face_boxes(f)}"
    if best:
        photo = f"<div class=foto>{img}{CEMBER}</div>"
    else:
        photo = f"<div class=foto><div class=ic>{img}{CARPI if elim else ''}</div></div><div class=no><span>{rank}</span><span>{rank}A</span></div>"
    keep = (f"<label class=tut><input type=checkbox class=tutk value='{k}:{idx}'{' checked' if best else ''}>Bu kareyi tut</label>"
            if live else "")
    return (f"<figure class='kare{' elendi' if elim else ''}'>{photo}<figcaption><p class=ad>{name}</p>"
            f"{f'<p class=not>{html.escape(line)}</p>' if line else ''}{keep}"
            f"<details><summary>Teknik ayrıntılar</summary><p class=olcu>{html.escape(meta)}</p>"
            f"{_face_tech(f)}{_bars(f.contrib)}{'<ul class=notlar>' + notes + '</ul>' if notes else ''}</details></figcaption></figure>")


def _sahne(r, k, live):
    names = [f.path.name for f in r.frames]
    lines = [t for t in r.summary if not any(t.startswith(n + ": ") for n in names)]
    order = [i for i in r.order if i in r.best] + [i for i in r.order if i not in r.best]
    if len(r.frames) == 1 or r.abstain:
        conf = ""
    elif r.rule:
        conf = "<p class=guven>Bu seçimi yüz, göz ve ağız denetimi belirledi.</p>"
    elif r.exposure_rule:
        conf = "<p class=guven>Bu seçimi pozlama denetimi belirledi.</p>"
    elif r.noise_rule:
        conf = "<p class=guven>Bu seçimi gürültü denetimi belirledi.</p>"
    else:   # P(1. ≻ 2.) 0,5 ile 1 arasındadır
        conf = (f"<div class=guven>İkinci kareye göre tercih olasılığı: %{100 * r.prob:.0f}"
                f"<div class=cetvel><i style='left:{min(100, max(0, 200 * (r.prob - 0.5))):.0f}%'></i></div>"
                "<div class=uc><span>%50, ayırt edilemez</span><span>%100, herkes bunu seçer</span></div></div>")
    why = "<ul class=neden>" + "".join(f"<li>{html.escape(t)}</li>" for t in lines) + "</ul>" if lines else ""
    rest = "".join(_kare(r, k, i, r.order.index(i) + 1, live) for i in order if i not in r.best)
    return (f"<section class=sahne><div class=sbas><h2>Sahne {k + 1}</h2><span>{len(r.frames)} fotoğraf</span></div>"
            f"<div class='ust{' iki' if len(r.best) > 1 else ''}'><div class=secilen>"
            + "".join(_kare(r, k, i, r.order.index(i) + 1, live) for i in order if i in r.best)
            + f"</div><div><p class=karar>{html.escape(r.summary_head)}</p>{why}{conf}</div></div>"
            + (f"<div class=serit>{rest}</div>" if rest else "")
            + f"<details class=teknik><summary>Kararın teknik açıklaması</summary><ul><li>{html.escape(series_head(r))}</li>"
            + "".join(f"<li>{html.escape(t)}</li>" for t in r.explanation) + "</ul></details></section>")


def render_body(results, warnings=(), live=False):
    """Sonuç bölümü; arayüz bunu sayfaya yerleştirir, rapor tek başına dosyaya koyar."""
    n, n_best = sum(len(r.frames) for r in results), sum(len(r.best) for r in results)
    n_elim, n_abst = sum(len(r.eliminated) for r in results), sum(1 for r in results if r.abstain)
    say = [(n, "fotoğraf"), (len(results), "sahne"), (n_best, "önerilen kare")]
    say += [(n_elim, "elenen kare")] if n_elim else []
    say += [(n_abst, "sahnede karar size kaldı")] if n_abst else []
    model_note = "eğitilmiş ağırlıklar" if ranking.load_model().get("trained") else "varsayılan (eğitilmemiş) ağırlıklar"
    out = "<div class=say>" + "".join(f"<span><b>{v}</b>{t}</span>" for v, t in say) + "</div>"
    if warnings:
        out += "<ul class=uyari>" + "".join(f"<li>{html.escape(w)}</li>" for w in warnings) + "</ul>"
    out += "".join(_sahne(r, k, live) for k, r in enumerate(results))
    if any(f.info["faces"] for r in results for f in r.frames):
        legend = ("<label class=tut><input type=checkbox id=yuzgoster>Yüz çerçevelerini göster</label>"
                  "<span><i class=y-acik></i>gözler açık</span><span><i class=y-kapali></i>kapalı</span>"
                  "<span><i class=y-belirsiz></i>belirlenemedi</span>")
    else:
        legend = ""
    return out + f"<div class=dip>{legend}<span>Sıralama modeli: {model_note}</span></div>"


def render_html(results, title="En İyi Kare Seçimi", warnings=()):
    return (f"<!doctype html><html lang=tr><head><meta charset=utf-8>"
            f"<meta name=viewport content='width=device-width,initial-scale=1'><title>{html.escape(title)}</title>"
            f"<style>{CSS}</style></head><body><main class=kap><h1 style='padding-top:34px'>{html.escape(title)}</h1>"
            f"{render_body(results, warnings)}</main><script>{SHARED_JS}</script></body></html>")


def to_json(results):
    out = []
    for r in results:
        out.append({
            "best": [str(r.frames[i].path) for i in r.best],
            "abstain": r.abstain, "prob": r.prob, "rule": r.rule, "exposure_rule": r.exposure_rule, "noise_rule": r.noise_rule,
            "summary": [r.summary_head] + r.summary, "explanation": r.explanation,
            "frames": [{
                "path": str(f.path), "score": f.score,
                "features": {k: (None if v != v else v) for k, v in f.feats.items()},
                "contributions": dict(zip(ranking.ALL_NAMES, map(float, f.contrib))),
                "motion_source": f.info["motion"]["source"],
                "faces": [{"box": fa.box, "state": fa.state, "reason": fa.reason,
                           "haar_state": fa.haar_state, "gaze": fa.gaze_label,
                           "ear": fa.ear, "yaw": fa.yaw} for fa in f.info["faces"]],
            } for f in r.frames],
        })
    return json.dumps(out, ensure_ascii=False, indent=2)
