"""Uçtan uca işlem süresi: okuma, sahnelere ayırma (SIFT/RANSAC dahil), ölçütler, yüz bulma ve seçim.

Photo Triage doğrulama serilerinden rastgele seçilen bütün seriler, hedeflenen kare sayısına ulaşana kadar eklenir; her boyut
farklı serilerle üç kez ölçülür. --telefon verilirse o klasördeki tam çözünürlüklü fotoğraflar da bir kez ölçülür.
MediaPipe ve OpenCV'nin ilk yükleme süresi, ölçümden önceki deneme çalıştırmasıyla dışarıda bırakılır. İnsan tercihi okunmaz.

    python scripts/h10_sure.py --telefon cekim --out sonuclar/hafta10/h10_sure.txt
"""
import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bestframe import datasets, pipeline  # noqa: E402
from bestframe.imageio import LazyImages, list_images  # noqa: E402

PT = Path(__file__).resolve().parent.parent.parent / "veri" / "phototriage" / "train_val_sinama2"


def olc(paths):
    t, asil = {}, pipeline.cluster_images

    def sar(*a, **k):
        b = time.perf_counter()
        r = asil(*a, **k)
        t["kume"] = time.perf_counter() - b
        return r
    pipeline.cluster_images = sar
    try:
        b = time.perf_counter()
        im = LazyImages(paths)
        for i in range(len(im)):
            im.load(i)
        t["okuma"] = time.perf_counter() - b
        r = pipeline.process_images(paths, images=im)
        t["toplam"] = time.perf_counter() - b
    finally:
        pipeline.cluster_images = asil
    t["sahne"] = len(r)
    t["yuzlu"] = sum(bool(f.info["faces"]) for x in r for f in x.frames)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--telefon", default="")
    ap.add_argument("--boyut", type=int, nargs="+", default=[25, 50, 100, 200])
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} zaten var")
    S = datasets.triage_series(PT)
    rng = np.random.default_rng(0)
    L = [f"{platform.processor()}; grafik işlemci yok; tek süreç", "kare  sahne  yüzlü kare  toplam s  kare başına s  okuma s  kümeleme s  (kümeleme payı)"]

    def satir(ad, paths):
        t = olc(paths)
        n = len(paths)
        L.append(f"{ad:<9}{n:>4}{t['sahne']:>6}{t['yuzlu']:>6}{t['toplam']:>9.1f}{t['toplam'] / n:>8.2f}{t['okuma']:>8.1f}{t['kume']:>8.1f}  ({t['kume'] / t['toplam']:.1%})")
        print(L[-1], flush=True)
        return t["toplam"], t["kume"], n
    olc([p for s in sorted(S)[:3] for p in S[s].values()])
    for b in a.boyut:
        T = []
        for _ in range(3):
            paths = []
            for s in rng.permutation(sorted(S)):
                if len(paths) >= b:
                    break
                paths += [S[s][k] for k in sorted(S[s])]
            T.append(satir("PT", paths))
        x = np.array(T)
        L.append(f"  ~{b} kare, ortanca: toplam {np.median(x[:, 0]):.1f} s, kare başına {np.median(x[:, 0] / x[:, 2]):.2f} s, kümeleme {np.median(x[:, 1]):.1f} s")
        print(L[-1], flush=True)
    if a.telefon:
        satir("telefon", list_images(a.telefon))
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
