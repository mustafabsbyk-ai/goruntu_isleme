"""Photo Triage'da öğrenilen ağırlıkların güncel telefon fotoğraflarında denetimi (dağılım kayması).

Kontrollü çekimin (7 seri, poz başına 3 kare) fotoğrafları kullanılır; yalnızca sayılar yazılır.
  (a) bozulma: gözleri açık ve kameraya bakan her karenin (P1) 1600 piksellik kopyası, bilinen bir kusur
      eklenmiş sürümüyle iki karelik seri olarak verilir. Doğru yanıt kusursuz karedir.
  (b) paylaşım: 21 karelik serilerin özgün hâli ve mesajlaşma uygulamasına benzer sürümü (1600 piksel,
      JPEG 70) tam hatla sıralanır; P1 birinci mi, P1 kusurlu pozların önünde mi?
  (c) ölçek: seri içi sapmaların sağlam ölçeği (MAD) Photo Triage'dakinin kaç katı?

    python scripts/h6_telefon.py --images cekim --labels ../etiketler_v2.csv --out sonuclar/hafta6/h6_telefon.txt
"""
import argparse
import csv
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bestframe import config, pipeline, ranking  # noqa: E402
from bestframe.imageio import add_gaussian_noise, gamma, read_image, resize_long  # noqa: E402


def jpeg(im, q):
    return cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


def motion(im, n):
    k = np.zeros((n, n), np.float32)
    k[n // 2] = 1 / n
    return cv2.filter2D(im, -1, k)


KUSUR = {"odak bulanıklığı (σ = 1,5)": lambda im: cv2.GaussianBlur(im, (0, 0), 1.5),
         "odak bulanıklığı (σ = 3)": lambda im: cv2.GaussianBlur(im, (0, 0), 3),
         "hareket bulanıklığı (9 piksel)": lambda im: motion(im, 9),
         "hareket bulanıklığı (15 piksel)": lambda im: motion(im, 15),
         "gürültü (σ = 10)": lambda im: add_gaussian_noise(im, 10.0, 0),
         "gürültü (σ = 20)": lambda im: add_gaussian_noise(im, 20.0, 0),
         "az pozlama (γ = 2)": lambda im: gamma(im, 2.0),
         "aşırı pozlama (×1,6)": lambda im: cv2.convertScaleAbs(im, alpha=1.6),
         "JPEG (kalite 30)": lambda im: jpeg(im, 30)}


def yes(o):   # 0 doğru, 1 çekimser, 2 yanlış
    return 1 if o["abstain"] else (0 if o["order"][0] == 0 else 2)


def bozulma(job):
    path, ad = job
    cv2.setNumThreads(1)
    im = resize_long(read_image(path), 1600)
    model = ranking.load_model()
    r = pipeline.process_images([path, path], images=[im, KUSUR[ad](im)], model=model, cluster=False)[0]
    X = ranking.matrix([f.feats for f in r.frames], ranking.ALL_NAMES)
    kural, config.CLIP_RULE = config.CLIP_RULE, None   # yalnız BT: kural katmanı kapalı
    bt = ranking.select(X, model, abstain_prob=model["abstain_prob"])
    config.CLIP_RULE = kural
    k = ranking.NAMES.index("sharp_lapvar")
    raw = [f.info["lapvar_raw"] for f in r.frames]
    return ad, yes({"abstain": r.abstain, "order": r.order}), yes(bt), 0 if X[0, k] > X[1, k] else 2, 0 if raw[0] > raw[1] else 2


def paylasim(job):
    key, fl, surum = job
    cv2.setNumThreads(1)
    paths = [p for p, _ in fl]
    imgs = [read_image(p) for p in paths]
    if surum == "mesajlaşma":
        imgs = [jpeg(resize_long(i, 1600), 70) for i in imgs]
    r = pipeline.process_images(paths, images=imgs, cluster=False)[0]
    pos = {i: n for n, i in enumerate(r.order)}
    poz = [p for _, p in fl]
    prs = [pos[i] < pos[j] for i in range(len(fl)) if poz[i] == "P1" for j in range(len(fl)) if poz[j] != "P1"]
    return surum, key, poz[r.order[0]], prs, ranking.matrix([f.feats for f in r.frames])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} zaten var")
    series = defaultdict(list)
    with open(a.labels, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter=";"):
            series[f"{r['katilimci']}-{r['gozluk']}"].append((Path(a.images) / r["dosya"], r["poz"]))
    p1 = [p for fl in series.values() for p, z in fl if z == "P1"]
    L = [f"Telefon fotoğrafları: {len(series)} seri, {sum(map(len, series.values()))} kare; ağırlıklar Photo Triage'da öğrenildi", ""]
    with ProcessPoolExecutor(a.workers) as ex:
        res = defaultdict(list)
        for ad, *v in ex.map(bozulma, [(p, ad) for ad in KUSUR for p in p1]):
            res[ad].append(v)
        L.append(f"(a) kusursuz kare ile kusurlu kopyası, {len(p1)} kare; doğru / çekimser / yanlış")
        L.append(f"{'kusur':<34}{'tam hat':>18}{'yalnız BT':>18}{'düzeltilmiş netlik':>20}{'ham Laplace':>14}")
        for ad in list(KUSUR) + ["toplam"]:
            V = np.array(res[ad] if ad != "toplam" else sum(res.values(), []))
            c = [" / ".join(str(int((V[:, k] == x).sum())) for x in (0, 1, 2)) for k in range(4)]
            L.append(f"{ad:<34}{c[0]:>18}{c[1]:>18}{c[2]:>20}{c[3]:>14}")
        L.append("\n(b) 21 karelik seriler, tam hat")
        Xs = defaultdict(dict)
        for sur, key, first, prs, X in ex.map(paylasim, [(k, fl, s) for s in ("özgün", "mesajlaşma") for k, fl in series.items()]):
            Xs[sur][key] = (first, prs, X)
        for sur, d in Xs.items():
            al = sum((v[1] for v in d.values()), [])
            L.append(f"  {sur:<12} P1 birinci: {sum(v[0] == 'P1' for v in d.values())}/{len(d)}; P1, kusurlu pozun önünde: "
                     f"{sum(al)}/{len(al)} ({np.mean(al):.1%}); birinci pozlar: {' '.join(v[0] for v in d.values())}")
    ref = ranking.load_model()["scales"]
    sc = ranking.robust_scales({k: v[2] for k, v in Xs["özgün"].items()})
    L.append("\n(c) seri içi sapma ölçeği: telefon / Photo Triage")
    for n, s, r in zip(ranking.NAMES, sc, ref):
        L.append(f"  {config.FEATURES[n][0]:<28}{s:>10.4f}{r:>10.4f}{s / r:>8.2f} kat")
    txt = "\n".join(L)
    print(txt)
    out.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
