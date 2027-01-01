"""Sistemin gerekçesi ile insanların yazdığı gerekçeler örtüşüyor mu?

Model yalnızca eğitim serilerinde öğrenilir (L2 = 100), ölçüm 800 doğrulama serisinin ham katılımcı yorumlarında bir kez
yapılır. Sözlük (h14_sozluk.py) yalnızca eğitim yorumlarından kurulup dondurulmuştur. Plan: sonuclar/hafta14/h14_plan.txt
Yorumlar depoda yoktur; Photo Triage'ın Kaggle kopyasındaki train_val/reviews_trainval klasöründen alınır.

    python scripts/h14_gerekce.py --egitim <eğitim yorumları> --yorum <doğrulama yorumları> --out sonuclar/hafta14/h14_gerekce.txt
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h7_tercih_modeli as tm  # noqa: E402
from bestframe import ranking  # noqa: E402
from h14_sozluk import gruplar  # noqa: E402

GRUP = {"netlik": ["sharp_lapvar", "sharp_tenengrad", "tenengrad_center", "laplace_half", "reblur", "motion_aniso"],
        "ışık/ton": ["entropy", "clip_high", "crushed_dark", "exposure_dev", "noise_sigma"],
        "renk": ["colorfulness"],
        "kadraj": ["composition", "subject_low", "closeness", "line_clutter"],
        "yüz": ["eyes_open", "gaze_center", "smile", "blink", "face_count"]}
AD = list(GRUP)
assert sorted(sum(GRUP.values(), [])) == sorted(ranking.ALL_NAMES)


def yorumlar(klasor):
    """{(seri, küçük kare, büyük kare): [(seçilen kare, andığı gruplar), ...]}"""
    Y = defaultdict(list)
    for f in sorted(Path(klasor).glob("*.json")):
        for r in json.loads(f.read_text(encoding="utf-8"))["reviews"]:
            a, b = (int(r[k].split("-")[1].split(".")[0]) for k in ("compareFile1", "compareFile2"))
            sec = a if r["userChoice"] == "LEFT" else b
            Y[int(f.stem), min(a, b), max(a, b)].append((sec, gruplar(" . ".join(r["reason"]))))
    return Y


def main():
    ap = argparse.ArgumentParser()
    for ad in ("--egitim", "--yorum", "--out"):
        ap.add_argument(ad, required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        sys.exit("çıktı dosyası zaten var; ölçüm yinelenmez")
    say = Counter(g for v in yorumlar(a.egitim).values() for _, s in v for g in s)
    sik = max(AD, key=lambda g: say[g])
    tr, ptr = tm.load("egitim")
    va, pva = tm.load("dogrulama")
    w, sc = tm.fit(tr, ptr, 100)
    D, y = tm.design(va, pva, sc)
    yon = np.array([1 if p[3] > .5 else -1 for p in pva])
    assert len(D) == len(pva)
    uyum = np.array([max(p[3], 1 - p[3]) for p in pva])
    K = np.stack([D[:, [ranking.ALL_NAMES.index(n) for n in GRUP[g]]] @ np.asarray(w)[[ranking.ALL_NAMES.index(n) for n in GRUP[g]]]
                  for g in AD], 1)
    skor = K.sum(1)
    Y = yorumlar(a.yorum)
    an = lambda V: np.array([[g in s for g in AD] for _, s in V], float).reshape(-1, len(AD))  # noqa: E731
    sec = []
    for n, (s, i, j, *_) in enumerate(pva):
        ki, kj = va[s]["idx"][i], va[s]["idx"][j]
        V = Y.get((s, min(ki, kj), max(ki, kj)), [])
        taraf = ki if skor[n] > 0 else kj
        sec.append((s, V, [v for v in V if v[0] == taraf]))
    L = [f"Eğitimde en sık anılan grup: {sik}  " + str({g: say[g] for g in AD})]

    def olc(ad, maske, secenler=False):
        Q = [n for n in np.flatnonzero(maske) if sec[n][2 if secenler else 1]]
        M = [an(sec[n][2 if secenler else 1]) for n in Q]
        ust = (K[Q] * np.sign(skor[Q])[:, None]).argmax(1)   # modelin seçtiği kare lehine en büyük katkı
        T, N = np.array([m.sum(0) for m in M]), np.array([len(m) for m in M])
        pay = lambda u, t=T, m=N: t[np.arange(len(u)), u].sum() / m.sum()  # noqa: E731
        g = np.random.default_rng(0)
        kar = np.empty(1000)
        for r in range(1000):
            p = g.permutation(len(Q))
            kar[r] = T[p][np.arange(len(Q)), ust].sum() / N.sum()
        sid, ters = np.unique([sec[n][0] for n in Q], return_inverse=True)
        top = lambda x: np.bincount(ters, x, len(sid))  # noqa: E731
        bek = T.sum(0) / N.sum()   # karıştırılmış yorumların beklenen payı, çiftin yorum sayısıyla ağırlıklı
        h, b2, n_ = top(T[np.arange(len(Q)), ust]), top(T[:, AD.index(sik)]), top(N)
        B = g.integers(len(sid), size=(5000, len(sid)))
        ust1 = np.eye(len(AD))[ust] * N[:, None]
        U, TT = np.stack([top(ust1[:, k]) for k in range(len(AD))], 1), np.stack([top(T[:, k]) for k in range(len(AD))], 1)
        nb = n_[B].sum(1)
        d1 = h[B].sum(1) / nb - ((U[B].sum(1) / nb[:, None]) * (TT[B].sum(1) / nb[:, None])).sum(1)
        d2 = (h[B].sum(1) - b2[B].sum(1)) / nb
        q = lambda d: "[%+.1f, %+.1f]" % tuple(100 * np.percentile(d, [2.5, 97.5]))  # noqa: E731
        k1, k2 = (U.sum(0) / N.sum()) @ bek, pay(np.full(len(Q), AD.index(sik)))
        L.extend(["", f"{ad}: {len(Q)} çift, {len(sid)} seri, {N.sum()} yorum",
                  f"  modelin en çok katkı veren grubunu anan yorumlar  %{100 * pay(ust):.1f}",
                  f"  taban 1, karıştırılmış yorumlar (1.000)          %{100 * kar.mean():.1f} "
                  f"(en yüksek %{100 * kar.max():.1f}); p = {(1 + (kar >= pay(ust)).sum()) / 1001:.3f}",
                  f"    fark {100 * (pay(ust) - k1):+.1f} {q(d1)}",
                  f"  taban 2, her zaman '{sik}'                        %{100 * k2:.1f}",
                  f"    fark {100 * (pay(ust) - k2):+.1f} {q(d2)}",
                  f"  hiçbir gruba girmeyen yorumlar %{100 * np.mean(np.concatenate(M).sum(1) == 0):.1f}",
                  f"  {'grup':<10}{'modelde en çok katkı':>22}{'yorumlarda anılma':>20}{'model bu grubu seçince anılma':>32}"])
        for k, gr in enumerate(AD):
            m = ust == k
            L.append(f"  {gr:<10}{100 * m.mean():>21.1f}%{100 * bek[k]:>19.1f}%"
                     + (f"{100 * T[m, k].sum() / N[m].sum():>31.1f}%" if m.any() else f"{'–':>32}"))
    dogru = np.sign(skor) == yon
    olc("BİRİNCİL: uyum ≥ %70, model doğru", (uyum >= .7) & dogru)
    olc("ikincil: aynı çiftler, yalnızca modelle aynı kareyi seçenlerin yorumları", (uyum >= .7) & dogru, True)
    olc("ikincil: uyum ≥ %70, model yanlış", (uyum >= .7) & ~dogru)
    olc("ikincil: oyları eşit olmayan bütün çiftler", uyum > .5)
    yazi = "\n".join(L) + "\n"
    with open(a.out, "x", encoding="utf-8", newline="\n") as f:
        f.write(yazi)
    print(yazi)


if __name__ == "__main__":
    main()
