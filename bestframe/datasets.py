"""Veri kümesi yükleyicileri.

Klasör düzenleri kendi indirdiğiniz kopyaya göre farklıysa betik parametreleriyle değiştirin.
Her yükleyici, beklenen düzeni ilk kullanımda ekrana yazar ve eşleşmeyen durumda açık hata verir.
"""
import csv
import re
from collections import defaultdict
from pathlib import Path

from .imageio import IMAGE_EXTS


# ------------------------------------------------------------- Photo Triage
TRIAGE_NAME = re.compile(r"^(\d+)-(\d+)\.(jpe?g|png)$", re.I)


def triage_series(img_dir):
    """{seri_no: {kare_no: yol}} — dosya adları '000123-02.JPG' biçiminde varsayılır."""
    series = defaultdict(dict)
    for p in Path(img_dir).rglob("*"):
        m = TRIAGE_NAME.match(p.name)
        if m:
            series[int(m.group(1))][int(m.group(2))] = p
    if not series:
        raise FileNotFoundError(f"{img_dir} içinde 'SSSSSS-KK.JPG' biçiminde görüntü bulunamadı.")
    return dict(series)


def triage_pairs(pairlist, col_series=0, col_a=1, col_b=2, col_pref=3, pref_of="a",
                 col_rank_a=4, col_rank_b=5):
    """Çift listesi satırı: seri kareA kareB oran [sıraA sıraB].

    oran: kareA'yı tercih edenlerin oranı (pref_of='a') ya da kareB'yi (pref_of='b').
    Dönüş: (seri, a, b, p_a, sıraA, sıraB) listesi.
    """
    out = []
    with open(pairlist, encoding="utf-8", errors="ignore") as f:
        for line in f:
            t = line.replace(",", " ").split()
            if len(t) <= max(col_series, col_a, col_b, col_pref):
                continue
            try:
                s, a, b, p = int(t[col_series]), int(t[col_a]), int(t[col_b]), float(t[col_pref])
            except ValueError:
                continue
            if p > 1.0:          # yüzde verilmişse
                p /= 100.0
            if pref_of == "b":
                p = 1.0 - p
            ra = float(t[col_rank_a]) if len(t) > col_rank_a else float("nan")
            rb = float(t[col_rank_b]) if len(t) > col_rank_b else float("nan")
            out.append((s, a, b, p, ra, rb))
    if not out:
        raise ValueError(f"{pairlist} içinden çift okunamadı; sütun parametrelerini kontrol edin.")
    return out


# ------------------------------------------------------------------- CERTH
def certh_training(root):
    """CERTH TrainingSet: Undistorted (net=0) / Artificially-Blurred, Naturally-Blurred (bulanık=1)."""
    root = Path(root)
    items = []
    for sub, lab in (("Undistorted", 0), ("Artificially-Blurred", 1), ("Naturally-Blurred", 1)):
        d = next((p for p in root.rglob(sub) if p.is_dir()), None)
        if d is None:
            continue
        items += [(p, lab, sub) for p in sorted(d.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
    return items


def certh_evaluation(root):
    """CERTH EvaluationSet: DigitalBlurSet / NaturalBlurSet + aynı adlı .xlsx (veya .csv) etiketler.

    Etiket dosyasında ilk sütun görüntü adı, ikinci sütun 1 (bulanık) / -1 (net) varsayılır.
    """
    root = Path(root)
    items = []
    for sub in ("DigitalBlurSet", "NaturalBlurSet"):
        d = next((p for p in root.rglob(sub) if p.is_dir()), None)
        lab_file = next((p for ext in (".xlsx", ".csv") for p in root.rglob(sub + ext)), None)
        if d is None or lab_file is None:
            continue
        import pandas as pd
        df = pd.read_excel(lab_file) if lab_file.suffix == ".xlsx" else pd.read_csv(lab_file)
        files = {p.stem.lower(): p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS}
        for name, lab in zip(df.iloc[:, 0].astype(str), df.iloc[:, 1]):
            p = files.get(Path(name.strip()).stem.lower())
            if p is not None:
                items.append((p, 1 if float(lab) > 0 else 0, sub))
    return items


# -------------------------------------------------------------------- CUHK
def cuhk_pairs(root, prefix="out_of_focus"):
    """CUHK Blur Detection: image/<ad>.jpg ve gt/<ad>.png eşleşmeleri (yalnızca odak bulanıklığı)."""
    root = Path(root)
    img_dir = next((p for p in root.rglob("image") if p.is_dir()), None)
    gt_dir = next((p for p in root.rglob("gt") if p.is_dir()), None)
    if img_dir is None or gt_dir is None:
        raise FileNotFoundError(f"{root} altında 'image' ve 'gt' klasörleri bulunamadı.")
    gts = {p.stem: p for p in gt_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
    return [(p, gts[p.stem]) for p in sorted(img_dir.iterdir())
            if p.stem.startswith(prefix) and p.stem in gts]


# --------------------------------------------------------------------- CEW
def cew_faces(root):
    """CEW yüz görüntüleri: ClosedFace (kapalı) ve OpenFace (açık) klasörleri."""
    root = Path(root)
    items = []
    for sub, lab in (("ClosedFace", "kapalı"), ("OpenFace", "açık")):
        d = next((p for p in root.rglob(sub) if p.is_dir()), None)
        if d is not None:
            items += [(p, lab) for p in sorted(d.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
    if not items:
        raise FileNotFoundError(f"{root} altında ClosedFace/OpenFace klasörleri bulunamadı.")
    return items


# --------------------------------------------------------- kontrollü çekim
POSE_EXPECTED = {
    "acik": "açık", "acik_asagi": "açık", "acik_sag": "açık", "acik_sol": "açık",
    "kapali": "kapalı", "belirsiz_bas_donuk": "belirsiz", "belirsiz_yari_kapali": "belirsiz",
}


def controlled_shoot(img_dir, labels_csv):
    """etiketler.csv (noktalı virgül ayrılmış, UTF-8 BOM'lu olabilir) + fotoğraf klasörü."""
    img_dir = Path(img_dir)
    items, missing = [], []
    with open(labels_csv, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter=";"):
            p = img_dir / row["dosya"]
            if not p.exists():
                missing.append(row["dosya"])
                continue
            items.append({**row, "path": p,
                          "expected": POSE_EXPECTED.get(row["beklenen_etiket"], row["beklenen_etiket"])})
    return items, missing
