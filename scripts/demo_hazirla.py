"""Gösterim için örnek klasör hazırlar. Çıktı klasörü önceden var olmamalıdır (hiçbir şeyin üzerine yazılmaz).

    python scripts/demo_hazirla.py ornek_demo
        -> iki sentetik sahne (net, Gauss bulanık, hareket bulanık, aşırı pozlu, karanlık gürültülü,
           gürültülü bulanık); sistemin hangi kareyi neden seçtiği açıkça görülür.
    python scripts/demo_hazirla.py ornek_demo --phototriage ..\\veri\\phototriage\\test\\test_imgs --seri 4
        -> ayrıca Photo Triage test bölümünden 4 gerçek seri kopyalanır (yalnızca kendi bilgisayarınızda;
           veri kümesi lisansı gereği depoya eklenmez).

Kişi fotoğrafı içermez. Kontrollü çekim fotoğrafları KVKK gereği gösterimde kullanılmamalıdır.
"""
import argparse
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_synthetic import scene, variants  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--phototriage", default=None, help="Photo Triage görüntü klasörü (ör. test_imgs)")
    ap.add_argument("--seri", type=int, default=4)
    ap.add_argument("--sentetik", type=int, default=2, help="sentetik sahne sayısı")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} zaten var; başka bir ad verin (hiçbir şeyin üzerine yazılmaz).")
    out.mkdir(parents=True)
    n = 0
    for s in range(a.sentetik):
        for name, im in variants(scene(s), s).items():
            ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (out / f"sahne{s + 1}_{name}.jpg").write_bytes(buf.tobytes())
            n += 1
    if a.phototriage:
        groups = defaultdict(list)
        for p in sorted(Path(a.phototriage).iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg") and "-" in p.stem:
                groups[p.stem.split("-")[0]].append(p)
        chosen = [g for g in groups.values() if 3 <= len(g) <= 6][: a.seri]
        for g in chosen:
            for p in g:
                shutil.copy2(p, out / p.name)
                n += 1
        print(f"Photo Triage: {len(chosen)} seri")
    print(f"{n} kare yazıldı: {out.resolve()}")


if __name__ == "__main__":
    main()
