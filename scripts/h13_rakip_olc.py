"""SnapGrade ve bppicker, üç ve daha çok kareli sınama serilerinde (bkz. h11_rakip_olc.py; ayarlar aynıdır).

İnsan tercihi okunmaz; yalnızca kare başına puan ve bulunan yüz sayısı yazılır. --onay verilmezse bppicker'ın yüz
modelleri kapalı kalır.

    python scripts/h13_rakip_olc.py snapgrade --kaynak <kaynak klasörü> --calisma <model klasörü> --veri <Photo Triage klasörü> \
        --out <csv> [--onay <kayıt dosyası>] [--parca 0 --parca-sayisi 6]
"""
import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h11_rakip_olc as h11  # noqa: E402

SONUC = Path(__file__).resolve().parent.parent / "sonuclar"
LISTE = {"train_val_bagimsiz": "hafta7/h7_bagimsiz_seriler.txt", "train_val_ucuncu": "hafta9/h9_seriler.txt"}


def kareler(veri):
    """Üç ve daha çok kareli sınama serilerinin dosyaları."""
    out = []
    for klasor, liste in LISTE.items():
        S = defaultdict(list)
        for ad in (SONUC / liste).read_text(encoding="utf-8").split():
            S[ad.split("-")[0]].append(Path(veri) / klasor / ad)
        out += [p for s in sorted(S) if len(S[s]) > 2 for p in S[s]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("yazilim", choices=["snapgrade", "bppicker"])
    for ad in ("--kaynak", "--calisma", "--veri", "--out"):
        ap.add_argument(ad, required=True)
    ap.add_argument("--onay", default="")
    ap.add_argument("--parca", type=int, default=0)
    ap.add_argument("--parca-sayisi", type=int, default=1)
    a = ap.parse_args()
    k = Path(a.calisma).resolve()
    onay = Path(a.onay).resolve() if a.onay else k / "onay_yok.jsonl"
    os.environ.update(SNAPGRADE_MODELS_DIR=str(k / "sg_model"), BPP_MODELS_DIR=str(k / "bpp_model"),
                      BPP_CACHE_DIR=str(k / "bpp_cache_h13"), BPP_ACCEPTANCE_LOG_PATH=str(onay))
    sys.path.insert(0, str(Path(a.kaynak).resolve()))
    import cv2
    cv2.setNumThreads(1)
    puan = {"snapgrade": h11.snapgrade, "bppicker": h11.bppicker}[a.yazilim]()
    with open(a.out, "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seri", "kare", "puan", "yuz"])
        for p in kareler(a.veri)[a.parca::a.parca_sayisi]:
            s, kare = p.stem.split("-")
            w.writerow([int(s), int(kare), *puan(p)])


if __name__ == "__main__":
    main()
