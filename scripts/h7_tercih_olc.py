"""Tercih ölçütlerini (bestframe/tercih.py) Photo Triage serileri için önbelleğe yazar.

Ölçümler uygulamadaki kodla yapılır. Bu ölçütler Haar kaskadına bağlı olmadığından tarama hızlansın diye Haar
adımları atlanır; yüzler çalışma boyutunda MediaPipe ile bulunur (features.analyze'daki roi_faces).

    python scripts/h7_tercih_olc.py --images ../veri/phototriage/train_val_sinama2 --out cache/tercih_dogrulama.csv
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bestframe import config, datasets, faces, features, quality, tercih  # noqa: E402
from bestframe.imageio import read_image  # noqa: E402


def run(sid, frames):
    cv2.setNumThreads(1)
    config.FACE_HIRES = False
    faces.haar_faces = lambda img: ([], [])
    ks = sorted(frames)
    images = [read_image(frames[k]) for k in ks]
    side = features.common_side(images)
    sts = [features.analyze(i, long_side=side) for i in images]
    near = tercih.closeness(sts)
    out = []
    for k, st, (roi, _), z in zip(ks, sts, features.series_roi(sts), near):
        out.append({"series": sid, "idx": k, **tercih.measure_frame(st, roi, quality.noise_sigma_immerkaer(st["gray"])),
                    "closeness": z})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    if Path(a.out).exists():
        sys.exit(f"{a.out} zaten var")
    S = datasets.triage_series(a.images)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(run, s, v) for s, v in S.items()]):
            rows += f.result()
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["series", "idx"] + tercih.NAMES)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["series"], r["idx"])))
    print(len(S), "seri", len(rows), "kare")
