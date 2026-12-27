"""Seçim hattında konu maskesi v2 mi v3 mü? Karar yalnızca doğrulamada verilir.

Önceden belirlenen kural: v3, doğrulamadaki uyum ≥ %70 çiftlerde v2'den en az 1 puan yüksek tercih
doğruluğu verirse seçim hattına alınır (v3 maske başına yaklaşık 17 kat yavaştır). Her iki maske için
L2 aynı ızgarada eğitimde öğrenilip doğrulamada seçilir. Sınama serilerine dokunulmaz.

    python scripts/h5_maske_secimi.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_triage as et  # noqa: E402
import h5_deney as h  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SETS = {"v2": ("pt_kume1_995.csv", "pt_sinama2_800.csv"),
        "v3": ("pt_kume1_995_v3t.csv", "pt_sinama2_800_v3t.csv")}


def main():
    best = {}
    for m, (ftr, fva) in SETS.items():
        tr, ptr = h.load("egitim", ROOT / "cache" / ftr)
        va, pva = h.load("dogrulama", ROOT / "cache" / fva)
        rows = []
        for l2 in h.L2_GRID:
            w, sc = h.fit(tr, ptr, l2)
            D, y = et.design(va, pva, sc)
            rows.append((h.acc(D, y, w, 0.7)[0], h.acc(D, y, w)[0], l2))
        a70, a, l2 = max(rows, key=lambda r: (r[0], -r[2]))
        best[m] = a70
        print(f"{m}: en iyi L2 {l2:g}; doğrulama ≥%70 {a70:.1%}, tüm çiftler {a:.1%}")
    diff = 100 * (best["v3"] - best["v2"])
    print(f"\nv3 − v2: {diff:+.1f} puan -> " +
          ("v3 seçim hattına alınır." if diff >= 1.0 else "seçim hattında v2 kalır (kural: ≥ +1 puan)."))


if __name__ == "__main__":
    main()
