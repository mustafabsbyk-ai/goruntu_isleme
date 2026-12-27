"""H4: Göz durumu değerlendirmesi — kontrollü çekim (7 poz) ve CEW.

Örnekler:
    python scripts/eval_eyes.py controlled --images D:/cekim --labels ../etiketler.csv
    python scripts/eval_eyes.py controlled --images D:/cekim --labels ../etiketler.csv --face-crop  # boydan çekim
    python scripts/eval_eyes.py cew --root D:/veri/CEW
    python scripts/eval_eyes.py cew --root D:/veri/CEW --calibrate   # eşik taraması

Rapor edilenler:
  * poz bazında MediaPipe (üç durumlu) ve Haar kararlarının dağılımı ve doğruluğu
  * açık/kapalı ayrımında doğruluk (belirsiz kalanlar hariç) ve belirsiz oranı
"""
import argparse
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from bestframe import config, datasets, faces  # noqa: E402
from bestframe.imageio import read_image, resize_long  # noqa: E402

STATES = ["açık", "kapalı", "belirsiz"]


_CASCADES = {}


def _cascade(name):
    if name not in _CASCADES:
        _CASCADES[name] = cv2.CascadeClassifier(str(Path(__file__).resolve().parent.parent / "models" / name))
    return _CASCADES[name]


def face_crop(img, scale=3.0, det_side=1024):
    """Boydan çekimde yüz, çalışma boyutunda (1024 px) MediaPipe'ın bulamayacağı kadar küçülür.
    Yüzü tam çözünürlükte Haar ile (önden; bulunmazsa profil, iki yön) bulur ve yüz genişliğinin
    `scale` katı kare bölgeyi kırpar: yüz kadrajın ~1/scale'i olur (çekim yönergesindeki oran).
    Döndürür: (kırpılmış görüntü, yöntem)."""
    h, w = img.shape[:2]
    s = min(1.0, det_side / max(h, w))
    g = cv2.equalizeHist(cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                                      cv2.COLOR_BGR2GRAY))
    gw = g.shape[1]
    found, method = [], None
    for name, flip in (("haarcascade_frontalface_default.xml", False),
                       ("haarcascade_profileface.xml", False), ("haarcascade_profileface.xml", True)):
        src = cv2.flip(g, 1) if flip else g
        boxes = _cascade(name).detectMultiScale(src, 1.1, 5, minSize=(40, 40))
        if len(boxes):
            found = [(gw - x - bw if flip else x, y, bw, bh) for x, y, bw, bh in boxes]
            method = "haar_profil" if "profile" in name else "haar_onden"
            break
    if found:
        x, y, bw, bh = (v / s for v in max(found, key=lambda b: b[2] * b[3]))
        cx, cy, side = x + bw / 2, y + bh / 2, bw * scale
    else:  # yedek: boydan çekimde yüzün bulunduğu üst-orta bölge
        cx, cy, side, method = w / 2, h * 0.36, w * 0.45, "sabit_bolge"
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    return img[y0:y1, x0:x1], method


def analyze(path, small_crop=False, crop_face=False):
    img = read_image(path)
    crop_method = None
    if small_crop:  # CEW: sıkı kırpılmış 100x100 yüz -> kenar payı + büyütme
        p = img.shape[0] // 3
        img = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REPLICATE)
        img = cv2.resize(img, (480, 480), interpolation=cv2.INTER_CUBIC)
    if crop_face:
        img, crop_method = face_crop(img)
    img = resize_long(img)
    fs, _, _ = faces.analyze_faces(img)
    if not fs:
        return {"mp": "belirsiz", "haar": "belirsiz", "reason": "yüz bulunamadı", "raw": None,
                "crop": crop_method}
    f = max(fs, key=lambda x: x.box[2] * x.box[3])
    d = f.details
    raw = {"ear_r": d["ear_r"], "ear_l": d["ear_l"], "blink": f.blink, "look": d["look_down_bs"],
           "down": d["iris_down"], "evaluable": f.evaluable,
           "blink_r": d["blink_r"], "blink_l": d["blink_l"], "look_r": d["look_r"], "look_l": d["look_l"],
           "down_r": d["down_r"], "down_l": d["down_l"]}
    return {"mp": f.state, "haar": f.haar_state, "reason": f.reason, "raw": raw, "crop": crop_method}


def summarize(rows, key_group):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key_group]].append(r)
    print(f"\n{'grup':<24}{'n':>4}  {'MediaPipe açık/kapalı/belirsiz':<32}{'MP doğr.':>9}  "
          f"{'Haar açık/kapalı/belirsiz':<27}{'Haar doğr.':>10}")
    for g in sorted(groups):
        rs = groups[g]
        cm, ch = Counter(r["mp"] for r in rs), Counter(r["haar"] for r in rs)
        am = sum(r["mp"] == r["expected"] for r in rs) / len(rs)
        ah = sum(r["haar"] == r["expected"] for r in rs) / len(rs)
        fm = "/".join(str(cm[s]) for s in STATES)
        fh = "/".join(str(ch[s]) for s in STATES)
        print(f"{g:<24}{len(rs):>4}  {fm:<32}{am:>9.1%}  {fh:<27}{ah:>10.1%}")
    binary = [r for r in rows if r["expected"] in ("açık", "kapalı")]
    for who in ("mp", "haar"):
        dec = [r for r in binary if r[who] != "belirsiz"]
        acc = sum(r[who] == r["expected"] for r in dec) / len(dec) if dec else float("nan")
        unc = 1 - len(dec) / len(binary) if binary else float("nan")
        name = "MediaPipe" if who == "mp" else "Haar"
        print(f"{name:<10} açık/kapalı ayrımı: doğruluk {acc:.1%} (karar verilen {len(dec)}/{len(binary)}), "
              f"belirsiz oranı {unc:.1%}")
    allacc = sum(r["mp"] == r["expected"] for r in rows) / len(rows)
    print(f"MediaPipe üç durumlu genel doğruluk: {allacc:.1%}  (n={len(rows)})")


def redecide(raw):
    """Ham ölçümlerden, faces.analyze_faces ile aynı kuralla (göz başına girdiler) üç durumlu karar."""
    a = faces.eye_decision(raw["ear_r"], raw["blink_r"], raw["look_r"], raw["down_r"])[0]
    b = faces.eye_decision(raw["ear_l"], raw["blink_l"], raw["look_l"], raw["down_l"])[0]
    return faces.combine_eyes(a, b) if raw["evaluable"] else "belirsiz"


def calibrate(rows):
    """EAR/kırpma eşiklerini açık/kapalı doğruluğu ve belirsiz oranına göre tarar."""
    rows = [r for r in rows if r["raw"] and r["expected"] in ("açık", "kapalı")]
    # sağlama: geçerli eşiklerle yeniden karar, analizdeki kararla birebir aynı olmalı
    mismatch = sum(redecide(r["raw"]) != r["mp"] for r in rows)
    if mismatch:
        raise RuntimeError(f"Yeniden karar {mismatch} satırda analizden farklı; tarama güvenilmez.")
    saved = (config.EAR_CLOSED, config.EAR_OPEN, config.BLINK_CLOSED, config.BLINK_OPEN)
    best = None
    for ec, eo, bc, bo in itertools.product([0.12, 0.14, 0.16, 0.18, 0.20],
                                            [0.20, 0.22, 0.24, 0.26],
                                            [0.45, 0.55, 0.65], [0.25, 0.35, 0.45]):
        if eo <= ec or bo >= bc:
            continue
        config.EAR_CLOSED, config.EAR_OPEN, config.BLINK_CLOSED, config.BLINK_OPEN = ec, eo, bc, bo
        correct = dec = 0
        for r in rows:
            s = redecide(r["raw"])
            if s != "belirsiz":
                dec += 1
                correct += s == r["expected"]
        acc, cov = correct / max(dec, 1), dec / len(rows)
        obj = acc * 0.8 + cov * 0.2
        if best is None or obj > best[0]:
            best = (obj, acc, cov, (ec, eo, bc, bo))
    config.EAR_CLOSED, config.EAR_OPEN, config.BLINK_CLOSED, config.BLINK_OPEN = saved
    _, acc, cov, (ec, eo, bc, bo) = best
    print(f"\nEn iyi eşikler: EAR_CLOSED={ec} EAR_OPEN={eo} BLINK_CLOSED={bc} BLINK_OPEN={bo} "
          f"-> doğruluk {acc:.1%}, kapsam {cov:.1%}  (config.py'ye elle işleyin)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["controlled", "cew"])
    ap.add_argument("--images")
    ap.add_argument("--labels")
    ap.add_argument("--root")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--face-crop", action="store_true",
                    help="analizden önce yüzü tam çözünürlükte bulup kırp (boydan çekimler için)")
    ap.add_argument("--out", help="satır bazında sonuçların JSON dökümü")
    a = ap.parse_args()

    rows = []
    if a.mode == "controlled":
        items, missing = datasets.controlled_shoot(a.images, a.labels)
        if missing:
            print(f"Uyarı: etiketlerde olup klasörde bulunmayan {len(missing)} dosya atlandı.")
        for it in items[: a.limit or None]:
            r = analyze(it["path"], crop_face=a.face_crop)
            rows.append({**r, "file": it["dosya"], "expected": it["expected"],
                         "pose": f"{it['poz']} {it['beklenen_etiket']}", "glasses": it["gozluk"]})
        if a.face_crop:
            print("Yüz kırpma yöntemi:", dict(Counter(r["crop"] for r in rows)))
        summarize(rows, "pose")
        print("\nGözlük durumuna göre:")
        summarize(rows, "glasses")
    else:
        items = datasets.cew_faces(a.root)
        if a.limit:
            items = items[: a.limit // 2] + items[-a.limit // 2:]
        for p, lab in items:
            r = analyze(p, small_crop=True)
            rows.append({**r, "file": p.name, "expected": lab, "pose": lab})
        summarize(rows, "pose")
    if a.calibrate:
        calibrate(rows)
    if a.out:
        Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
