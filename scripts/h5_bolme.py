"""H5: Photo Triage etiketli serilerinin eğitim / doğrulama / sınama bölmesini sabitler.

Bölme klasörlerden belirlenir, rastgelelik içermez:
  eğitim     train_val_imgs (995 seri; H3 tek ölçüt analizinde kullanıldı, bu yüzden sınama olamaz)
  doğrulama  train_val_sinama2 (800 seri; L2 cezası ve çekimser karar eşiği burada seçilir)
  sınama     train_val_sinama3 (800 seri; yalnızca bir kez, en sonda raporlanır)
Sınama-2 ve sınama-3 daha önce yalnızca H2 kümeleme sınamasında kullanıldı; tercih verisine bakılmadı.

Betik bölümlerin ayrık olduğunu, her serinin çift listesinde yer aldığını ve (verilirse) ölçüt
önbelleklerinin bölümleri eksiksiz kapsadığını denetler. Çıktı dosyası varsa üzerine yazmaz.

    python scripts/h5_bolme.py --root ../veri/phototriage --out sonuclar/hafta4/h5_bolme.csv \
           --caches cache/pt_kume1_995.csv cache/pt_sinama2_800.csv cache/pt_sinama3_800.csv
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bestframe import datasets  # noqa: E402

PARTS = [("egitim", "train_val/train_val_imgs"),
         ("dogrulama", "train_val_sinama2"),
         ("sinama", "train_val_sinama3")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="phototriage klasörü")
    ap.add_argument("--out", required=True)
    ap.add_argument("--caches", nargs="*", default=[], help="denetlenecek ölçüt önbellekleri")
    ap.add_argument("--agree", type=float, default=0.7)
    a = ap.parse_args()

    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} zaten var; üzerine yazılmadı.")
    root = Path(a.root)

    pairs = defaultdict(list)
    for name in ("train_pairlist.txt", "val_pairlist.txt"):
        for s, i, j, p, *_ in datasets.triage_pairs(root / "train_val" / name):
            pairs[s].append((i, j, p, name.split("_")[0]))

    part_of, frames = {}, {}
    for part, sub in PARTS:
        for sid, fr in datasets.triage_series(root / sub).items():
            if sid in part_of:
                sys.exit(f"HATA: seri {sid} hem {part_of[sid]} hem {part} bölümünde.")
            part_of[sid], frames[sid] = part, set(fr)

    missing = [s for s in part_of if s not in pairs]
    if missing:
        sys.exit(f"HATA: {len(missing)} serinin tercih çifti yok (ör. {missing[:5]}).")
    bad = [(s, i, j) for s in part_of for i, j, *_ in pairs[s] if i not in frames[s] or j not in frames[s]]
    if bad:
        sys.exit(f"HATA: {len(bad)} çiftin karesi klasörde yok (ör. {bad[:3]}).")

    cached = defaultdict(set)
    for c in a.caches:
        with open(c, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cached[int(r["series"])].add(int(r["idx"]))

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seri", "bolum", "kare_sayisi", "cift_sayisi", f"cift_uyum{int(a.agree * 100)}",
                    "resmi_liste"])
        for sid in sorted(part_of):
            ps = pairs[sid]
            n70 = sum(1 for *_, p, _ in ps if max(p, 1 - p) >= a.agree and abs(p - 0.5) > 1e-9)
            w.writerow([sid, part_of[sid], len(frames[sid]), len(ps), n70, ps[0][3]])

    print(f"Bölme yazıldı: {out}\n")
    print(f"{'bölüm':<11}{'seri':>6}{'kare':>7}{'çift':>7}{'uyum≥%' + str(int(a.agree * 100)):>11}"
          + ("{:>18}".format("önbellek kapsamı") if a.caches else ""))
    tot = [0, 0, 0, 0]
    for part, _ in PARTS:
        sids = [s for s in part_of if part_of[s] == part]
        nf = sum(len(frames[s]) for s in sids)
        npair = sum(len(pairs[s]) for s in sids)
        n70 = sum(1 for s in sids for *_, p, _ in pairs[s] if max(p, 1 - p) >= a.agree and abs(p - 0.5) > 1e-9)
        line = f"{part:<11}{len(sids):>6}{nf:>7}{npair:>7}{n70:>11}"
        if a.caches:
            ok = sum(1 for s in sids if cached.get(s) == frames[s])
            line += f"{ok:>11}/{len(sids)} seri"
        print(line)
        for k, v in enumerate((len(sids), nf, npair, n70)):
            tot[k] += v
    print(f"{'toplam':<11}{tot[0]:>6}{tot[1]:>7}{tot[2]:>7}{tot[3]:>11}")
    print("\nDenetimler: bölümler ayrık; her serinin tercih çifti var; çiftlerin tüm kareleri klasörde.")
    extra = [s for s in cached if s not in part_of]
    if a.caches and extra:
        print(f"UYARI: önbellekte bölmede olmayan {len(extra)} seri var.")


if __name__ == "__main__":
    main()
