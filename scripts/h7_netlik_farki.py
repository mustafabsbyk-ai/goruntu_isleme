"""Ham ve gürültü düzeltmeli Laplace netliğinin insan tercihiyle uyumu (doğrulama, uyum >= %70; sınama okunmaz).

Rapordaki Tablo 19 (ham) ile Tablo 20 (düzeltilmiş, güncel kodla yeniden hesaplanmış) arasındaki farkı açıklar.

    python scripts/h7_netlik_farki.py --out sonuclar/hafta7/h7_netlik_farki.txt
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h7_tercih_modeli as t  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    if out.exists():
        sys.exit(f"{out} zaten var")
    va, p = t.load("dogrulama")
    y = np.array([q[3] for q in p])
    q = (np.abs(y - .5) > 1e-9) & (np.maximum(y, 1 - y) >= .7)
    with open(t.h.ROOT / "cache" / "h7_tam_sistem3.csv", encoding="utf-8") as f:
        yeni = {(int(r["seri"]), int(r["kare"])): float(r["sharp_lapvar"]) for r in csv.DictReader(f) if r["kosul"] == "temiz"}
    k = t.ALL.index("sharp_lapvar")
    ham = t.raw_margin(va, p)
    duz = np.array([va[s]["X"][i, k] - va[s]["X"][j, k] for s, i, j, *_ in p])
    gun = np.array([yeni[s, va[s]["idx"][i]] - yeni[s, va[s]["idx"][j]] for s, i, j, *_ in p])
    L = [f"doğrulama, uyum >= %70: {int(q.sum())} çift"]
    for ad, m in (("ham Laplace, ilk ölçüm (Tablo 19)", ham), ("düzeltilmiş Laplace, ilk ölçüm", duz),
                  ("düzeltilmiş Laplace, güncel kod (Tablo 20)", gun)):
        L.append(f"  {ad:<44}{100 * t.hits(m[q], y[q]).mean():.1f}")
    print("\n".join(L))
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
