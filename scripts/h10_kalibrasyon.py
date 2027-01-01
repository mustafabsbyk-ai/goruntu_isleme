"""Tercih olasılığı P(i ≻ j) bir doğruluk olasılığı gibi okunabilir mi? Yalnızca doğrulama serileri; model eğitimde öğrenildi.

Her çiftte öndeki karenin olasılığı (≥ 0,5), o karenin insan çoğunluğunca yeğlenme oranıyla ve ortalama oy payıyla karşılaştırılır.

    python scripts/h10_kalibrasyon.py --out sonuclar/hafta10/h10_kalibrasyon.txt
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h7_tercih_modeli as tm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    if out.exists():
        sys.exit(f"{out} zaten var")
    tr, ptr = tm.load("egitim")
    va, pva = tm.load("dogrulama")
    w, sc = tm.fit(tr, ptr, 100)
    D, y = tm.design(va, pva, sc)
    q = np.abs(y - .5) > 1e-9
    m, y = (D @ w)[q], y[q]
    p, oy = tm.ranking.sigmoid(np.abs(m)), np.where(m > 0, y, 1 - y)
    dogru = tm.hits(m, y)
    s = np.array_split(np.argsort(p), 5)
    L = [f"{len(p)} çift, olasılığa göre beş eşit grup", "P aralığı      ort. P   ort. oy payı   çoğunlukla uyum"]
    L += [f"{p[i].min():.3f}-{p[i].max():.3f}   {p[i].mean():.3f}   {oy[i].mean():.3f}          {dogru[i].mean():.1%}" for i in s]
    L += [f"beklenen kalibrasyon hatası: oy payına göre {sum(len(i) * abs(p[i].mean() - oy[i].mean()) for i in s) / len(p):.3f}, "
          f"çoğunlukla uyuma göre {sum(len(i) * abs(p[i].mean() - dogru[i].mean()) for i in s) / len(p):.3f}"]
    print("\n".join(L))
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
