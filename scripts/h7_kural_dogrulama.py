"""Kişili seri kuralı Photo Triage'da tercih doğruluğunu düşürüyor mu? Yalnızca doğrulama serileri.

Model eğitim serilerinde (L2 = 3, H5'te doğrulamada seçilen değer) öğrenilir; doğrulama çiftlerinde
kuralsız ve kurallı (göz düzeyi farklıysa karar düzeye göre) doğruluk karşılaştırılır. Göreli göz
açıklığı (EAR) önbellekte bulunmadığından burada yalnızca göz/bakış düzeyi sınanır. Sınama serilerine
dokunulmaz.

    python scripts/h7_kural_dogrulama.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_triage as et  # noqa: E402
import h5_deney as h  # noqa: E402
from bestframe import ranking  # noqa: E402


def main():
    tr, ptr = h.load("egitim")
    va, pva = h.load("dogrulama")
    w, sc = h.fit(tr, ptr, 3.0)
    D, y = et.design(va, pva, sc)
    m = D @ np.asarray(w, float)
    tiers = {s: ranking.face_tiers(v["X"]) for s, v in va.items()}
    m_rule = m.copy()
    changed = np.zeros(len(pva), bool)
    for k, (s, i, j, *_) in enumerate(pva):
        t = tiers[s]
        if t is not None and t[i] != t[j]:
            changed[k] = True
            m_rule[k] = 1e3 * np.sign(t[i] - t[j])
    print(f"Doğrulama: {len(va)} seri, {len(pva)} çift; yüzlü seri {sum(t is not None for t in tiers.values())}; "
          f"kuralın kararı belirlediği çift {changed.sum()}")
    print(f"  {'':34}{'tüm çiftler':>12}{'uyum≥%70':>12}")
    for name, mm in (("Bradley–Terry", m), ("Bradley–Terry + kişili seri kuralı", m_rule)):
        a, _ = ranking.pair_accuracy(mm[:, None], y, np.ones(1))
        a70, _ = ranking.pair_accuracy(mm[:, None], y, np.ones(1), 0.7)
        print(f"  {name:<34}{a:>12.1%}{a70:>12.1%}")
    if changed.any():
        sub = changed
        for name, mm in (("  yalnızca kuralın değiştirdiği çiftler: BT", m), ("  aynı çiftler: kural", m_rule)):
            a, n = ranking.pair_accuracy(mm[sub][:, None], y[sub], np.ones(1))
            a70, n70 = ranking.pair_accuracy(mm[sub][:, None], y[sub], np.ones(1), 0.7)
            print(f"  {name:<46}{a:>8.1%} (n={n}){a70:>8.1%} (n={n70})")


if __name__ == "__main__":
    main()
