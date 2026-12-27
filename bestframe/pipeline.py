"""Klasör girdisi -> sahne kümeleri -> her kümede en iyi kare + açıklama."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import aciklama, config, kusur, ranking
from .clustering import cluster_images
from .features import compute_series
from .imageio import LazyImages, list_images, resize_long


@dataclass
class Frame:
    path: Path
    feats: dict
    info: dict
    score: float = 0.0
    contrib: np.ndarray = None


@dataclass
class SeriesResult:
    frames: list
    best: list
    prob: float
    abstain: bool
    order: list
    explanation: list = field(default_factory=list)   # teknik (ölçüt adları ve puan farkları)
    summary_head: str = ""                             # herkesin anlayacağı dilde karar
    summary: list = field(default_factory=list)        # herkesin anlayacağı dilde gerekçeler
    notes: dict = field(default_factory=dict)          # kare -> yüz durumu (sade dil)
    rule: bool = False                                 # karar kişili seri kuralına mı dayandı
    exposure_rule: bool = False                        # ilk iki kareyi pozlama kuralı mı ayırdı
    noise_rule: bool = False                           # ilk iki kareyi gürültü kuralı mı ayırdı
    eliminated: dict = field(default_factory=dict)     # kare -> kesin eleme nedeni (sade dil)


def explain_series(frames, sel):
    order = sel["order"]
    contrib = sel["contrib"]
    lines = []
    w = order[0]
    if len(frames) == 1:
        lines.append("Bu sahnede tek kare var; karşılaştırma yapılmadı.")
    elif sel.get("noise_abstain"):
        a, b = order[0], order[1]
        lines.append(f"{frames[a].path.name} önde (P = {ranking.num(sel['prob'])}) ancak düz bölgelerde belirgin biçimde gürültülü (σ "
                     f"{ranking.num(frames[a].info['flat_noise'], 1)}; {frames[b].path.name}: {ranking.num(frames[b].info['flat_noise'], 1)}); "
                     "iki kare birlikte önerildi.")
    elif sel["abstain"]:
        lines.append(f"Kareler güvenilir biçimde ayırt edilemedi (P = {ranking.num(sel['prob'])} < "
                     f"{ranking.num(sel.get('threshold', config.ABSTAIN_PROB), 3)}); {frames[order[0]].path.name} ve "
                     f"{frames[order[1]].path.name} birlikte önerildi.")
    for j in order:
        if sel["blown"][j]:
            lines.append(f"{frames[j].path.name}: pozlama kuralıyla geriye alındı (kırpılmış parlak piksel oranı "
                         f"%{ranking.num(100 * frames[j].feats['clip_high'], 0)}).")
        elif sel["dark"][j]:
            lines.append(f"{frames[j].path.name}: az pozlama kuralıyla geriye alındı (aynı sahne noktaları belirgin biçimde karanlık).")
        elif sel["noisy"][j]:
            lines.append(f"{frames[j].path.name}: gürültü kuralıyla geriye alındı (düz bölgelerde σ = "
                         f"{ranking.num(frames[j].info['flat_noise'], 1)}).")
    for rank, j in enumerate(order[1:], start=2):
        lines.append(f"{frames[j].path.name}: " +
                     ranking.contrast_text(contrib, w, j, loser_label=f"{rank}. kare"))
    for k, f in enumerate(frames):
        notes = []
        m = f.info["motion"]
        if m["source"] not in ("yok",):
            notes.append(f"hareket bulanıklığı: {m['source']} (yön ≈ {m['dir_subject']:.0f}°)")
        if f.info["gamma"] != 1.0:
            notes.append(f"karanlık kare gama {ranking.num(f.info['gamma'])} ile değerlendirildi")
        for face in f.info["faces"]:
            notes.append(f"yüz: göz {face.state} ({face.reason}), bakış {face.gaze_label}")
        f.info["notes"] = notes
    return lines


MOUTH_TEXT = {"yamuk": "ağız yamuk", "konuşurken": "konuşurken yakalanmış (ağız yarı açık)"}


def _rel_open(members):
    """Kişi numaralarından kare başına göreli göz açıklığı (bkz. kisiler.relative_openness)."""
    from . import kisiler
    fls = [f.info["faces"] for f in members]
    if not any(fls) or not any(x.details.get("kisi") for fl in fls for x in fl):
        return None
    ids = [[x.details.get("kisi") or -(1000 * i + k + 1) for k, x in enumerate(fl)] for i, fl in enumerate(fls)]
    return kisiler.relative_openness(fls, ids)


def eliminations(members, min_face_share=0.5):
    """Kesin eleme: (1) sahnede ağzı düzgün ölçülen en az bir kare varsa, bir yüzünde ağız yamuk ya da
    konuşurken yarı açık olan kare; (2) karelerin en az yarısında yüz varken, yeniden aramaya rağmen
    yüz bulunamayan kare. Dönüş: {kare: neden}."""
    from .faces import mouth_status
    status = []
    for f in members:
        st = [mouth_status(x) for x in f.info["faces"]]
        f.info["mouth"] = st
        status.append(st)
    ok = [bool(st) and all(s == "düzgün" for s, _ in st) for st in status]
    out = {}
    if any(ok):
        for i, st in enumerate(status):
            bad = [s for s, _ in st if s in MOUTH_TEXT]
            if bad:
                out[i] = MOUTH_TEXT[bad[0]]
    with_face = [bool(f.info["faces"]) for f in members]
    first_pass = [any(not x.details.get("retry") for x in f.info["faces"]) for f in members]
    if sum(first_pass) >= min_face_share * len(members) and any(first_pass):
        for i, has in enumerate(with_face):
            if not has and i not in out:
                out[i] = "yüz bulunamadı"
    if len(out) == len(members):   # herkes elendiyse kural uygulanmaz
        return {}
    return out


def process_images(paths, images=None, model=None, cluster=True, use_faces=True,
                   threshold=None, progress=None):
    """threshold=None: kümeleme eşiği kare sayısına göre uyarlanır (config.CLUSTER_ADAPTIVE)."""
    model = model or ranking.load_model()
    paths = [Path(p) for p in paths]
    if images is None:   # tam kareler gerektiğinde diskten okunur; bellekte çalışma kopyaları kalır
        images = LazyImages(paths)
    # Tanımlayıcı kendi çalışma boyutlarına (256 px renk/yapı, 480 px SIFT) kendisi küçültür;
    # değerlendirme betiğiyle aynı girdi boyutu kullanılır.
    if isinstance(images, LazyImages):
        work = [images.work(i) for i in range(len(images))]
    else:
        work = [resize_long(im, config.WORK_LONG_SIDE) for im in images]
    labels = cluster_images(work, threshold) if cluster else np.zeros(len(paths), int)
    results = []
    done = [0]

    def tick(*_):
        done[0] += 1
        if progress:
            progress(done[0], len(paths))

    for lab in sorted(set(labels)):
        idx = np.where(labels == lab)[0]
        sub = images.subset(idx) if isinstance(images, LazyImages) else [images[i] for i in idx]
        measured = compute_series(sub, use_faces=use_faces, progress=tick)
        members = [Frame(paths[i], f, inf) for i, (f, inf) in zip(idx, measured)]
        X = ranking.matrix([f.feats for f in members], ranking.ALL_NAMES)
        # Eğitilmiş model, doğrulamada seçilmiş çekimser eşiği kendisi taşır.
        thr = model.get("abstain_prob", config.ABSTAIN_PROB)
        openness = [ranking.frame_eye_openness(f.info["faces"]) for f in members]
        clear = [ranking.frame_all_clear(f.info["faces"]) for f in members]
        n_faces = [len(f.info["faces"]) for f in members]
        missing = [len(f.info.get("missing_people", [])) for f in members]
        rel_open = _rel_open(members)
        tiers = (ranking.face_tiers(X, openness, clear, n_faces, missing=missing, rel_open=rel_open)
                 if config.PORTRAIT_RULE else None)
        elim = eliminations(members) if (use_faces and config.PORTRAIT_RULE) else {}
        sel = ranking.select(X, model, abstain_prob=thr, tiers=tiers,
                             excluded=[i in elim for i in range(len(members))],
                             defects=kusur.defects(members[0].info["kusur"]))
        sel["threshold"] = thr
        for f, s, c in zip(members, sel["scores"], sel["contrib"]):
            f.score, f.contrib = s, c
        res = SeriesResult(members, sel["best"], sel["prob"], sel["abstain"], sel["order"])
        res.explanation = explain_series(members, sel)
        res.rule = bool(sel.get("rule"))
        res.exposure_rule = bool(sel.get("exposure_rule"))
        res.noise_rule = bool(sel.get("noise_rule"))
        res.eliminated = elim
        squint = ([r == r and r < config.EYE_REL_OPEN for r in rel_open] if rel_open is not None else None)
        res.summary_head, res.summary, res.notes = aciklama.summarize(res, sel, openness, squint=squint)
        side = members[0].info.get("work_side")
        natives = [f.info.get("native_side", 0) for f in members]
        if side and len(members) > 1 and max(natives) > 1.05 * side and min(natives) < config.WORK_LONG_SIDE:
            res.summary.append(f"Bu sahnede fotoğrafların çözünürlüğü farklı ({min(natives)}–{max(natives)} piksel). "
                               f"Karşılaştırma adil olsun diye hepsi aynı boyutta ({side} piksel) incelendi.")
            res.explanation.append(f"ortak ölçüm boyutu: uzun kenar {side} px (karelerin özgün uzun kenarı "
                                   f"{min(natives)}–{max(natives)} px)")
        results.append(res)
    return results


def process_folder(folder, warnings=None, **kw):
    """warnings: verilirse atlanan dosyalar ve kapatılan ölçütler bu listeye eklenir."""
    warnings = [] if warnings is None else warnings
    if not Path(folder).is_dir():
        raise FileNotFoundError(f"Klasör bulunamadı: {folder}")
    allimg = LazyImages(list_images(folder))
    ok = []
    for i, p in enumerate(allimg.paths):
        try:
            allimg.load(i)      # bir kez okunur: boyut ve çalışma kopyası saklanır, tam kare bırakılır
            ok.append(i)
        except Exception as e:  # bozuk ya da desteklenmeyen dosya tüm çalışmayı durdurmaz
            warnings.append(f"atlandı: {e}")
    if not ok:
        raise FileNotFoundError(f"Klasörde okunabilen görüntü yok: {folder}")
    images = allimg.subset(ok)
    paths = images.paths
    shapes = [images.shape(i) for i in range(len(images))]
    small = [s for s in shapes if max(s) < config.MIN_LONG_SIDE_WARN]
    if small:
        h, w = small[0]
        warnings.append(f"{len(small)} karenin çözünürlüğü düşük (ör. {w}×{h} piksel). Bunlar özgün fotoğraf değil, "
                        f"paylaşım uygulamasının ürettiği önizleme olabilir. Bu boyutta yüz ve göz ölçütleri "
                        f"çalışmaz, kareler arasındaki farklar da küçülür. Telefondaki özgün fotoğrafları yükleyin.")
    if kw.get("use_faces", True):
        from .faces import mediapipe_available
        if not mediapipe_available():
            kw["use_faces"] = False
            warnings.append("MediaPipe kurulu değil ya da models/face_landmarker.task eksik: göz ve bakış "
                            "ölçütleri kapatıldı, kalan ölçütlerin ağırlıkları yeniden normalleştirildi.")
    return process_images(paths, images=images, **kw)
