"""Ağız/ifade ölçümlerinin dağılımı ve eleme eşiklerinin gerekçesi.

Eşikler tek tek fotoğraflara göre değil, "normal" ağızların dağılımına göre seçilir:
  (1) kontrollü çekim: 6 kişi, 7 poz (baş dönük poz dahil); ağız talimatla düz/kapalı
  (2) CEW: 2.423 yüz (internetten toplanmış portreler; gülümseyen, konuşan yüzler de var)
Poz düzeltmesinin etkisi, başı dönük pozda (P6) 2B ve 3B (yüz ekseninde) dikey farkla gösterilir.
Ölçümler önbelleğe yazılır (cache/agiz_*.csv; varsa yeniden hesaplanmaz).

    python scripts/eval_agiz.py --cekim cekim --labels ..\\etiketler_v2.csv --cew <CEW> --klasor <yükleme>...
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bestframe import datasets, faces  # noqa: E402
from bestframe.features import analyze  # noqa: E402
from bestframe.imageio import list_images, read_image, resize_long  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
KEYS = ["tilt", "shift", "open", "tilt_2d", "smile", "jaw_open", "smile_asym", "side_pull"]


def main_face(fl):
    return max(fl, key=lambda f: f.box[2] * f.box[3]) if fl else None


def rows_cached(path, compute):
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return [{k: (float(v) if k in KEYS + ["yaw"] else v) for k, v in r.items()} for r in csv.DictReader(f)]
    rows = compute()
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def measure_full(img):
    f = main_face(analyze(img)["faces"])
    if f is None or "mouth" not in f.details:
        return None
    return {"yaw": f.yaw, **{k: f.details["mouth"][k] for k in KEYS}}


def measure_cew(img):
    p = img.shape[0] // 3
    img = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REPLICATE)
    img = cv2.resize(img, (480, 480), interpolation=cv2.INTER_CUBIC)
    f = main_face(faces.analyze_faces(resize_long(img))[0])
    if f is None:
        return None
    return {"yaw": f.yaw, **{k: f.details["mouth"][k] for k in KEYS}}


def pct(v, qs=(50, 90, 95, 99, 99.5)):
    v = np.asarray(v, float)
    return " ".join(f"p{q:g}={np.percentile(v, q):.3f}" for q in qs) + f" max={v.max():.3f} (n={len(v)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cekim", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--cew", required=True)
    ap.add_argument("--klasor", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} zaten var")

    def comp_cekim():
        rows = []
        for it in datasets.controlled_shoot(a.cekim, a.labels)[0]:
            m = measure_full(read_image(it["path"]))
            if m:
                rows.append({"dosya": Path(it["path"]).name, "poz": it["poz"], **m})
        return rows

    def comp_cew():
        rows = []
        for p, lab in datasets.cew_faces(a.cew):
            m = measure_cew(read_image(p))
            if m:
                rows.append({"dosya": p.name, "poz": lab, **m})
        return rows

    cek = rows_cached(ROOT / "cache" / "agiz_cekim.csv", comp_cekim)
    cew = rows_cached(ROOT / "cache" / "agiz_cew.csv", comp_cew)
    L = ["Ağız ölçümleri (gözler arası uzaklığa bölünmüş; tilt/shift mutlak değer)"]
    for name, rows in (("kontrollü çekim (ağız düz)", cek), ("CEW (genel portreler)", cew)):
        L.append(f"\n{name}:")
        for k in ("tilt", "shift", "open", "tilt_2d"):
            v = [abs(r[k]) if k != "open" else r[k] for r in rows]
            L.append(f"  |{k}|".ljust(12) + pct(v))
    L.append("\nPoz düzeltmesi (kontrollü çekim, poza göre ortanca |dikey fark|; 2B düzeltmesiz / 3B yüz ekseni):")
    poses = sorted(set(r["poz"] for r in cek))
    for p in poses:
        rs = [r for r in cek if r["poz"] == p]
        L.append(f"  {p}: yaw ortanca {np.median([abs(r['yaw']) for r in rs]):5.1f}°  "
                 f"2B {np.median([abs(r['tilt_2d']) for r in rs]):.3f} / 3B {np.median([abs(r['tilt']) for r in rs]):.3f}  "
                 f"|shift| {np.median([abs(r['shift']) for r in rs]):.3f}")
    for folder in a.klasor:
        L.append(f"\n{folder}:")
        for p in list_images(folder):
            m = measure_full(read_image(p))
            L.append(f"  {p.name:45s} " + ("yüz bulunamadı" if m is None else
                     f"yaw {m['yaw']:6.1f}°  tilt {m['tilt']:+.3f}  shift {m['shift']:+.3f}  open {m['open']:.3f}  "
                     f"(2B tilt {m['tilt_2d']:+.3f}; gülümseme {m['smile']:.2f}, yana çekme {m['side_pull']:.2f})"))
    txt = "\n".join(L)
    print(txt)
    out.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
