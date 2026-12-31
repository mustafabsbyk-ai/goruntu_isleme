"""Genişletilmiş modelin grup ablasyonu: eğitimde öğrenilir, yalnızca doğrulama serilerinde ölçülür.

Sınama serileri okunmaz. Grup çıkarıldığında model kalan ölçütlerle yeniden eğitilir (L2 = 100).

    python scripts/h7_ablasyon.py --out sonuclar/hafta7/h7_ablasyon.txt
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h7_tercih_modeli as t  # noqa: E402

GRUP = {
    "netlik": ["sharp_lapvar", "sharp_tenengrad", "tenengrad_center", "laplace_half", "reblur"],
    "hareket bulanıklığı": ["motion_aniso"],
    "gürültü ve pozlama": ["noise_sigma", "clip_high", "crushed_dark", "exposure_dev"],
    "ton ve renk": ["entropy", "colorfulness"],
    "kompozisyon ve kadraj": ["composition", "subject_low", "closeness", "line_clutter"],
    "yüz, göz ve ifade": ["eyes_open", "gaze_center", "face_count", "smile", "blink"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    if out.exists():
        sys.exit(f"{out} zaten var")
    assert sorted(sum(GRUP.values(), [])) == sorted(t.ALL)
    tr, ptr = t.load("egitim")
    va, pva = t.load("dogrulama")
    sc = t.ranking.robust_scales({s: v["X"] for s, v in tr.items()})
    D, y = t.design(tr, ptr, sc)
    V, yv = t.design(va, pva, sc)
    sid = np.array([p[0] for p in pva])

    def skor(ix):
        w = np.zeros(len(t.ALL))
        w[ix] = t.ranking.fit_signed(D[:, ix], y, [t.SIGNS[i] for i in ix], 100.0)
        return V @ w

    hepsi = list(range(len(t.ALL)))
    tam = skor(hepsi)
    L = [f"eğitim {len(tr)} seri -> doğrulama {len(va)} seri; L2 = 100; fark = grup çıkarılmış - tam model (puan, %95 GA)"]
    for ad, ag in (("uyum >= %70", 0.7), ("tüm çiftler", 0.0)):
        L.append(f"\n{ad}: tam model {100 * t.compare(tam, tam, yv, sid, ag)[0]:.1f}, {t.compare(tam, tam, yv, sid, ag)[3]} çift")
        for g, ns in GRUP.items():
            ic = [t.ALL.index(n) for n in ns]
            a, _, f, _ = t.compare(skor([i for i in hepsi if i not in ic]), tam, yv, sid, ag)
            b = t.compare(skor(ic), tam, yv, sid, ag)[0]
            L.append(f"  {g:<24} çıkarılınca {100 * a:.1f}  fark {f}  yalnız bu grup {100 * b:.1f}")
    print("\n".join(L))
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
