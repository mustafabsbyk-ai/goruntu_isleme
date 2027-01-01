"""WhatsApp'tan geçmiş fotoğraflarda prototipin başarımı. Plan: sonuclar/hafta15/h15_plan.txt

Sıkıştırma ayarları, WhatsApp'tan alınmış gerçek dosyaların boyut ve niceleme tablolarından okunmuştur:
"küçük" (uzun kenar 1024) ve "yüksek" (uzun kenar en çok 5120), JPEG kalitesi yaklaşık 91, 4:2:0.

    python scripts/h15_whatsapp.py --images cekim --labels ../etiketler_v2.csv --out sonuclar/hafta15/h15_whatsapp.txt
    python scripts/h15_whatsapp.py --deneme --out <txt>      # yalnızca 12 eğitim serisi, betik denetimi
"""
import argparse
import csv
import sys
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h7_tercih_modeli as tm  # noqa: E402
from bestframe import datasets, pipeline  # noqa: E402
from bestframe.imageio import read_image, resize_long  # noqa: E402

KALITE, BOY = 91, {"küçük": 1024, "yüksek": 5120}
TELEFON = ["özgün", "yüksek", "küçük", "karışık"]


def whatsapp(im, tur):
    if max(im.shape[:2]) > BOY[tur]:
        im = resize_long(im, BOY[tur])
    return cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, KALITE])[1], cv2.IMREAD_COLOR)


def goz(f):
    """Karedeki en büyük yüzün göz kararı."""
    y = f.info["faces"]
    return max(y, key=lambda x: x.box[2] * x.box[3]).state if y else "yüz yok"


def run(job):
    key, paths, kosul, model = job
    cv2.setNumThreads(1)
    imgs = [read_image(p) for p in paths]
    sec = np.ones(len(imgs), bool)
    if kosul == "karışık":   # karelerin yarısı WhatsApp'tan, yarısı özgün
        sec[np.random.default_rng(zlib.crc32(str(key).encode())).permutation(len(imgs))[len(imgs) // 2:]] = False
    if kosul != "özgün":
        imgs = [whatsapp(im, "küçük" if kosul == "karışık" else kosul) if s else im for im, s in zip(imgs, sec)]
    r = pipeline.process_images(paths, images=imgs, model=model, cluster=False)[0]
    return key, kosul, list(map(int, r.order)), bool(r.abstain), [goz(f) for f in r.frames]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images")
    ap.add_argument("--labels")
    ap.add_argument("--deneme", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        sys.exit("çıktı dosyası zaten var; ölçüm yinelenmez")
    L = []
    tr, ptr = tm.load("egitim")
    w, sc = tm.fit(tr, ptr, 100)
    model = tm.model_dict(w, sc, abstain_prob=0.52)
    va, pva = tm.load("egitim" if a.deneme else "dogrulama")
    yol = datasets.triage_series(tm.h.PT if a.deneme and (tm.h.PT).is_dir() and any(tm.h.PT.glob("*.JPG"))
                                 else tm.h.PT.parent / ("train_val" if a.deneme else "train_val_sinama2"))
    S = [s for s in sorted(va) if s in yol]
    S = S[:12] if a.deneme else S
    isler = [(s, [yol[s][int(k)] for k in va[s]["idx"]], k, model) for s in S for k in ("özgün", "küçük")]
    R = defaultdict(dict)
    with ProcessPoolExecutor(a.workers) as ex:
        for n, (s, k, sira, cek, _) in enumerate(ex.map(run, isler, chunksize=4), 1):
            R[k][s] = ({i: -r for r, i in enumerate(sira)}, cek)
            if n % 400 == 0:
                print(n, "/", len(isler), flush=True)
    P = [p for p in pva if p[0] in R["özgün"]]
    y, sid = np.array([p[3] for p in P]), np.array([p[0] for p in P])
    M = {k: np.array([R[k][s][0][i] - R[k][s][0][j] for s, i, j, *_ in P], float) for k in R}
    L.append(f"(a) Photo Triage {'EĞİTİM (deneme)' if a.deneme else 'doğrulama'}: {len(S)} seri; küçük WhatsApp sürümü ile özgün, prototip")
    for ad, ag in (("BİRİNCİL uyum ≥ %70", .7), ("bütün çiftler", 0.)):
        x, b, t, n = tm.compare(M["küçük"], M["özgün"], y, sid, ag)
        L.append(f"  {ad:<22}{n:>5} çift   özgün %{100 * b:.1f}   WhatsApp %{100 * x:.1f}   fark {t}")
    ust = lambda d: max(d, key=d.get)  # noqa: E731
    d = np.array([ust(R["özgün"][s][0]) != ust(R["küçük"][s][0]) for s in S], float)
    g = d[np.random.default_rng(0).integers(len(d), size=(5000, len(d)))].mean(1) * 100
    L.append(f"  birinci önerinin değiştiği seriler %{100 * d.mean():.1f} [{np.percentile(g, 2.5):.1f}, {np.percentile(g, 97.5):.1f}]")
    L.append("  iki kare önerilen seriler: " + ", ".join(f"{k} %{100 * np.mean([R[k][s][1] for s in S]):.1f}" for k in R))
    if a.images:
        T = defaultdict(list)
        with open(a.labels, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f, delimiter=";"):
                T[f"{r['katilimci']}-{r['gozluk']}"].append((Path(a.images) / r["dosya"], r["poz"]))
        with ProcessPoolExecutor(min(3, a.workers)) as ex:   # tam boy kareler çok bellek kullanır
            C = {(k, s): v for s, k, *v in ex.map(run, [(s, [p for p, _ in v], k, None) for k in TELEFON for s, v in T.items()])}
        L += ["", f"(b) telefon: {len(T)} seri, {sum(map(len, T.values()))} kare; teslim edilen ağırlıklar"]
        for k in TELEFON:
            on, top, bir, gz = 0, 0, 0, defaultdict(int)
            for s, v in T.items():
                sira, _, g_ = C[k, s]
                poz, yer = [z for _, z in v], {i: n for n, i in enumerate(sira)}
                bir += poz[sira[0]] == "P1"
                q = [yer[i] < yer[j] for i in yer if poz[i] == "P1" for j in yer if poz[j] != "P1"]
                on, top = on + sum(q), top + len(q)
                for n, z in enumerate(poz):
                    gz["ayni"] += g_[n] == C["özgün", s][2][n]
                    gz["n"] += 1
                    if z in ("P1", "P2"):
                        gz[z] += g_[n] == ("açık" if z == "P1" else "kapalı")
                        gz[z + "n"] += 1
            L.append(f"  {k:<9} birinci öneri kusursuz poz {bir}/{len(T)}; kusursuz poz önde {on}/{top} (%{100 * on / top:.1f}); "
                     f"göz kararı özgünle aynı {gz['ayni']}/{gz['n']}; açık göz {gz['P1']}/{gz['P1n']}, kapalı göz {gz['P2']}/{gz['P2n']}")
    yazi = "\n".join(L) + "\n"
    with open(a.out, "x", encoding="utf-8", newline="\n") as f:
        f.write(yazi)
    print(yazi)


if __name__ == "__main__":
    main()
