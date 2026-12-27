"""Kişili serilerde seçim: kontrollü çekimde sistem gözü açık ve kameraya bakan kareyi (P1) seçiyor mu?

Her katılımcı (ve gözlüklü/gözlüksüz koşul) bir seridir: 7 poz × 3 tekrar.
  (a) İkili: her P1 karesi, kusurlu bir pozun (P2–P7) her karesiyle iki karelik seri olarak verilir;
      P1'in tek başına seçilme, çekimser kalınma ve yanlış seçim oranları (şans: %50).
  (b) Tüm seri (21 kare): birinci sıraya P1 karesi geliyor mu (şans: 3/21 = %14,3)?
Üç düzen ölçülür: eski yüz arama; tam çözünürlükte yüz arama; buna ek olarak kişili seri kuralı.
Fotoğraflar raporlanmaz; yalnızca sayılar yazılır.

    python scripts/eval_kisi_secimi.py --images cekim --labels ..\\etiketler_v2.csv
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bestframe import config, ranking  # noqa: E402
from bestframe.features import analyze, measure, series_roi  # noqa: E402
from bestframe.imageio import read_image  # noqa: E402

CACHE = {}
POSE = {"P2": "göz kapalı", "P3": "aşağı bakış", "P4": "sağa bakış", "P5": "sola bakış",
        "P6": "baş dönük", "P7": "yarı kapalı göz"}


def pick(feats, model, thr, rule):
    X = ranking.matrix([x for x, _ in feats])
    tiers = None
    if rule == "kural":
        tiers = ranking.face_tiers(X)
    elif rule in ("kural+kısık", "kural+kısık+ağız"):
        tiers = ranking.face_tiers(X, [ranking.frame_eye_openness(inf["faces"]) for _, inf in feats],
                                   [ranking.frame_all_clear(inf["faces"]) for _, inf in feats],
                                   [len(inf["faces"]) for _, inf in feats])
    excluded = None
    if rule == "kural+kısık+ağız":
        from types import SimpleNamespace
        from bestframe.pipeline import eliminations
        elim = eliminations([SimpleNamespace(info=inf) for _, inf in feats])
        excluded = [i in elim for i in range(len(feats))]
    return ranking.select(X, model, abstain_prob=thr, tiers=tiers, excluded=excluded)


def run(series, model, imgs, hires, rule):
    config.FACE_HIRES = hires
    key_states = (hires,)
    if key_states not in CACHE:
        CACHE[key_states] = {f: analyze(imgs[f]) for fl in series.values() for f, _ in fl}
    states = CACHE[key_states]
    thr = model.get("abstain_prob", config.ABSTAIN_PROB)
    pair = defaultdict(lambda: [0, 0, 0])      # poz -> [doğru, çekimser, yanlış]
    full = []
    for key, fl in series.items():
        good = [f for f, p in fl if p == "P1"]
        for f1 in good:
            for f2, p in fl:
                if p == "P1":
                    continue
                st = [states[f1], states[f2]]
                feats = [measure(s, r, k) for s, (r, k) in zip(st, series_roi(st))]
                sel = pick(feats, model, thr, rule)
                pair[p][1 if sel["abstain"] else (0 if sel["order"][0] == 0 else 2)] += 1
        st = [states[f] for f, _ in fl]
        feats = [measure(s, r, k) for s, (r, k) in zip(st, series_roi(st))]
        sel = pick(feats, model, thr, rule)
        full.append((key, fl[sel["order"][0]][1]))
    return pair, full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} zaten var")
    series = defaultdict(list)
    with open(a.labels, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter=";"):
            series[f"{row['katilimci']}-{row['gozluk']}"].append((row["dosya"], row["poz"]))
    imgs = {f: read_image(Path(a.images) / f) for fl in series.values() for f, _ in fl}
    model = ranking.load_model(config.WEIGHTS_FILE_BASE)   # raporlanan ölçüm ilk modelle yapıldı
    lines = [f"Kontrollü çekim: {len(series)} seri, {len(imgs)} kare; ağırlıklar: "
             f"{'eğitilmiş' if model.get('trained') else 'varsayılan'}"]
    for hires, rule, name in ((False, None, "eski: yüz yalnızca çalışma boyutunda (1024 px)"),
                              (True, None, "yeni yüz arama: küçük yüzler tam çözünürlükte aranır"),
                              (True, "kural", "yeni yüz arama + kişili seri kuralı (gözü açık/kameraya bakan kare önce)"),
                              (True, "kural+kısık", "+ göreli göz açıklığı (serinin en açık gözünün %80'inin altı: kısık)"),
                              (True, "kural+kısık+ağız", "+ ağız/ifade kesin elemesi (yamuk ya da konuşurken açık ağız)")):
        pair, full = run(series, model, imgs, hires, rule)
        lines.append(f"\n{name}")
        lines.append("  (a) P1 (göz açık, kameraya bakış) ile kusurlu poz, iki karelik seri:")
        lines.append(f"      {'kusurlu poz':18s} {'P1 seçildi':>11s} {'çekimser':>9s} {'yanlış':>7s}   n")
        tot = np.zeros(3)
        for p in sorted(pair):
            c = np.array(pair[p], float)
            tot += c
            n = c.sum()
            lines.append(f"      {POSE[p]:18s} {c[0] / n:11.1%} {c[1] / n:9.1%} {c[2] / n:7.1%}  {int(n)}")
        n = tot.sum()
        lines.append(f"      {'toplam':18s} {tot[0] / n:11.1%} {tot[1] / n:9.1%} {tot[2] / n:7.1%}  {int(n)}"
                     f"   (karar verilenlerde doğruluk {tot[0] / (tot[0] + tot[2]):.1%})")
        hit = sum(p == "P1" for _, p in full)
        lines.append(f"  (b) tüm seri: birinci sıradaki kare P1 olan seri {hit}/{len(full)} (şans %14,3); "
                     + ", ".join(f"{k}→{POSE.get(p, 'P1')}" for k, p in full))
    txt = "\n".join(lines)
    print(txt)
    out.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
