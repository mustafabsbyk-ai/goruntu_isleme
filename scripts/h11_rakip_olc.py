"""SnapGrade ve bppicker, kendi puanlama kodları ve varsayılan ağırlıklarıyla doğrulama serilerinde çalıştırılır.

İnsan tercihi okunmaz; yalnızca kare başına puan ve bulunan yüz sayısı yazılır. Yazılımların kaynak kodu bu depoda
yer almaz; ayrı bir klasöre indirilmeli ve kendi bağımlılıkları ayrı bir sanal ortama kurulmalıdır.
  SnapGrade  commit c752351; yalnızca macOS'ta çalışan estetik ağı yoktur (yazılımın kendi varsayılanı 0,5 kullanılır)
  bppicker   sürüm 0.3.2; puana girmeyen ve ayrı lisans onayı isteyen modeller kapalıdır
bppicker'ın yüz modelleri lisans onayı ister. Onay kaydı yoksa yüz bulunamaz; h11_bppicker_yuzsuz.csv böyle üretilmiştir.

    python scripts/h11_rakip_olc.py snapgrade --kaynak <kaynak klasörü> --calisma <model ve geçici dosya klasörü> \
        --images <Photo Triage görüntüleri> --out <csv> [--parca 0 --parca-sayisi 5]
"""
import argparse
import csv
import os
import sys
from dataclasses import asdict
from pathlib import Path


def snapgrade():
    from snapgrade import decode
    from snapgrade.group import BurstConfig, _quality_score
    from snapgrade.metrics import exposure, face_expression, sharpness, subject

    def puan(p):  # pipeline._analyze_from_decoded ile aynı sıra
        rgb = decode.decode(p).rgb
        s = subject.detect_subjects(rgb)
        pr = subject.primary_subjects(s, rgb.shape)
        e = face_expression.measure(rgb, faces=pr)
        b = pr[0].bbox if pr else subject.primary_bbox(s)
        m = dict(sharpness=asdict(sharpness.measure(rgb)),
                 subject_sharpness=asdict(sharpness.measure(rgb, b)) if b else None,
                 exposure=asdict(exposure.measure(rgb)), eyes=asdict(e), aesthetic_score=None)
        return _quality_score(m, BurstConfig()), e.faces
    return puan


def bppicker():
    from bpp.config import DEFAULTS
    from bpp.scoring import aggregate as a
    ayar = a.process_one_settings(dict(DEFAULTS))
    ayar[2].update(model_scrfd=False, model_pets=False, model_nudity=False, model_clip=False, model_pose=False)

    def puan(p):
        r = a.analyze_single_image(str(p), ayar[0], ayar[1], ayar[2], config=ayar[3])
        a.normalize_blur_scores([r])
        a.compute_aggregate([r], dict(DEFAULTS))
        return r["aggregate_score"], r["face_count"]
    return puan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("yazilim", choices=["snapgrade", "bppicker"])
    ap.add_argument("--kaynak", required=True)
    ap.add_argument("--calisma", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parca", type=int, default=0)
    ap.add_argument("--parca-sayisi", type=int, default=1)
    a = ap.parse_args()
    if Path(a.out).exists():
        sys.exit(f"{a.out} zaten var; üzerine yazılmaz.")
    k = Path(a.calisma).resolve()
    os.environ.update(SNAPGRADE_MODELS_DIR=str(k / "sg_model"), BPP_MODELS_DIR=str(k / "bpp_model"),
                      BPP_CACHE_DIR=str(k / "bpp_cache"), BPP_ACCEPTANCE_LOG_PATH=str(k / "bpp_onay.jsonl"))
    sys.path.insert(0, str(Path(a.kaynak).resolve()))
    import cv2
    cv2.setNumThreads(1)
    puan = {"snapgrade": snapgrade, "bppicker": bppicker}[a.yazilim]()
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seri", "kare", "puan", "yuz"])
        for p in sorted(Path(a.images).glob("*.JPG"))[a.parca::a.parca_sayisi]:
            s, kare = p.stem.split("-")
            w.writerow([int(s), int(kare), *puan(p)])


if __name__ == "__main__":
    main()
