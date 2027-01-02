"""Hazır (önceden eğitilmiş) derin kalite ve estetik modelleri, üç ve daha çok kareli 832 sınama serisinde.

Hiçbir model eğitilmez ya da ayarlanmaz. Plan: sonuclar/hafta16/h17_plan_b.txt. Puanlama ayrı bir Python 3.12 ortamında
(pyiqa), değerlendirme projenin kendi ortamında yapılır. Puanlama adımları insan tercihini okumaz.

    python scripts/h17_derin_kiyas.py sure --veri <Photo Triage klasörü>             (doğrulama kareleri; süre ve yön denetimi)
    python scripts/h17_derin_kiyas.py puan --veri <Photo Triage klasörü> --model musiq
    python scripts/h17_derin_kiyas.py olc --out sonuclar/hafta16/h17_derin_kiyas.txt
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
CIKTI = Path(__file__).resolve().parent.parent / "sonuclar" / "hafta16"
MODEL = {"topiq_nr": "TOPIQ", "musiq": "MUSIQ", "clipiqa+": "CLIP-IQA+", "nima": "NIMA"}


def dosya(ad):
    return CIKTI / f"h17_{ad.replace('+', '_arti')}.csv"


def ac(yol):
    """Yönü EXIF'e göre düzeltilmiş, uzun kenarı en çok 1.024 piksel olan RGB görüntü (sistemin ölçüm boyutu)."""
    import cv2
    import torch
    from PIL import Image, ImageOps
    with Image.open(yol) as im:
        x = np.array(ImageOps.exif_transpose(im).convert("RGB"))
    o = 1024 / max(x.shape[:2])
    if o < 1:
        x = cv2.resize(x, (round(x.shape[1] * o), round(x.shape[0] * o)), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(x).permute(2, 0, 1)[None].float() / 255


def olcer(ad, cihaz):
    import pyiqa
    assert ad in pyiqa.list_models(), ad
    return pyiqa.create_metric(ad, device=cihaz)


def puanla(m, yol, cihaz):
    import torch
    with torch.no_grad():
        return float(m(ac(yol).to(cihaz)))


def sure(a):
    import torch
    from torchvision.transforms.functional import gaussian_blur
    K = sorted((Path(a.veri) / "train_val_sinama2").glob("*.JPG"))
    K = [K[i] for i in np.random.default_rng(0).choice(len(K), 100, replace=False)]
    for ad in MODEL:
        for cihaz, n in (("cuda", 100), ("cpu", 10)):
            m = olcer(ad, cihaz)
            puanla(m, K[0], cihaz)
            t = time.perf_counter()
            for p in K[:n]:
                puanla(m, p, cihaz)
            s = (time.perf_counter() - t) / n
            yon = ""
            if cihaz == "cuda":  # yön: belirgin bulanıklaştırılan kare daha kötü puan almalı
                with torch.no_grad():
                    d = [float(m(ac(p).to(cihaz))) - float(m(gaussian_blur(ac(p), 31, 6.).clamp(0, 1).to(cihaz))) for p in K[:20]]
                yon = f"  düşük iyi: {m.lower_better}  bulanıktan iyi: {sum((x < 0) == m.lower_better for x in d)}/20"
            print(f"{ad:<10}{cihaz:<6}{s:.3f} sn/kare{yon}", flush=True)


def puan(a):
    from h13_rakip_olc import kareler
    m, K = olcer(a.model, "cuda"), kareler(a.veri)
    isaret, t, hepsi = -1 if m.lower_better else 1, time.perf_counter(), []
    for p in K:
        s, k = map(int, p.stem.split("-"))
        hepsi.append([s, k, isaret * puanla(m, p, "cuda")])
    sn = time.perf_counter() - t
    with open(dosya(a.model), "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seri", "kare", "puan"])
        w.writerows(hepsi)
    print(f"{a.model}: {len(K)} kare, {sn:.0f} sn, {sn / len(K):.3f} sn/kare")


def olc(a):
    import hashlib

    import h13_seri_sinama as h13
    from bestframe import datasets
    out = Path(a.out)
    if not a.out or out.exists() or not (CIKTI / "h17_plan_b.txt").exists():
        sys.exit("çıktı dosyası zaten var, verilmedi ya da plan yok")
    if hashlib.sha256(h13.AGIRLIK.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != h13.OZ:
        sys.exit("ağırlık dosyası plandakiyle aynı değil")
    model = json.loads(h13.AGIRLIK.read_text(encoding="utf-8"))
    P = {s: h13.puanlar(v, model, model) for s, v in h13.oku(h13.CACHE).items()}
    for v in P.values():
        del v[h13.GUC]
    h13.rakip_ekle(P, {ad: dosya(m) for m, ad in MODEL.items()})
    H = {s: h[0] for s, h in h13.birinciler(P).items()}
    ikinci = set(datasets.triage_series(h13.VERI["ikinci"]))
    L = ["Hazır derin modeller; farklar yüzde puan; %95 GA seri düzeyinde önyükleme (5.000 yineleme)"]
    for baslik, Q in (("BİRLEŞİK (birincil)", sorted(H)), ("ikinci sınama", [s for s in sorted(H) if s in ikinci]),
                      ("üçüncü sınama", [s for s in sorted(H) if s not in ikinci])):
        T = {ad: {k: np.array([h13.isabet(P[s][ad], H[s], k) for s in Q], float) for k in (1, 2)} for ad in P[Q[0]]}
        L += ["", f"{baslik}: {len(Q)} seri"]
        for ad, t in T.items():
            lo, hi = h13.ga(t[1])
            L.append(f"  {ad:<24}Top-1 {100 * t[1].mean():.1f} [{lo:.1f}, {hi:.1f}]   Top-2 {100 * t[2].mean():.1f}")
        for b in (h13.GEN, h13.PRO, h13.NET):
            for ad in MODEL.values():
                f = []
                for k in (1, 2):
                    x = T[b][k] - T[ad][k]
                    lo, hi = h13.ga(x)
                    f.append(f"Top-{k} {100 * x.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]")
                L.append(f"  fark {b} − {ad}: " + "; ".join(f))
    out.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sure", "puan", "olc"])
    ap.add_argument("--veri", default="")
    ap.add_argument("--model", choices=list(MODEL))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    {"sure": sure, "puan": puan, "olc": olc}[a.cmd](a)
