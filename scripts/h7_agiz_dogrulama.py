"""Ağız/ifade kesin elemesi gerçek fotoğraflarda insan tercihiyle uyumlu mu? Yalnızca Photo Triage doğrulama.

Her doğrulama karesinde yüzler aranır (uygulamadaki ayarlarla) ve ağız kararı önbelleğe yazılır
(cache/agiz_pt_dogrulama.csv; varsa yeniden hesaplanmaz). Sonra serilerde uygulamadaki eleme işletilir
ve "bir karesi elenip diğeri elenmeyen" çiftlerde insanların çoğunluğunun elenmeyen kareyi seçme oranı
raporlanır. Bu oranın %50'nin belirgin üstünde olması kuralın genel olarak doğru yönde çalıştığını
gösterir. Sınama serilerine dokunulmaz.

    python scripts/h7_agiz_dogrulama.py --out sonuclar/hafta5/h7_agiz_dogrulama.txt
"""
import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h5_deney as h  # noqa: E402
from bestframe import datasets  # noqa: E402
from bestframe.faces import mouth_status  # noqa: E402
from bestframe.features import analyze  # noqa: E402
from bestframe.imageio import read_image  # noqa: E402
from bestframe.pipeline import eliminations  # noqa: E402

CACHE = h.ROOT / "cache" / "agiz_pt_dogrulama.csv"


def compute(va):
    paths = datasets.triage_series(h.PT.parent / "train_val_sinama2")   # doğrulama bölümü (h5_bolme.py)
    rows = []
    todo = [(s, k) for s, v in va.items() for k in v["idx"]]
    for n, (s, k) in enumerate(todo, 1):
        fl = analyze(read_image(paths[s][k]))["faces"]
        st = [mouth_status(f)[0] for f in fl]
        m = [f.details.get("mouth", {}) for f in fl]
        rows.append({"seri": s, "kare": k, "yuz": len(fl), "agiz": "|".join(st),
                     "tilt": "|".join(f"{abs(x.get('tilt', 0)):.3f}" for x in m),
                     "open": "|".join(f"{x.get('open', 0):.3f}" for x in m)})
        if n % 100 == 0:
            print(f"{n}/{len(todo)}", flush=True)
    with open(CACHE, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class _F:
    def __init__(self, st):
        self.st = st
        self.details = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} zaten var")
    va, pva = h.load("dogrulama")
    if not CACHE.exists():
        compute(va)
    info = {}
    with open(CACHE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            info[(int(r["seri"]), int(r["kare"]))] = [s for s in r["agiz"].split("|") if s]
    # eliminations() yüz nesnesi bekler; önbellekteki ağız kararını taşıyan sahte yüzlerle çağrılır
    elim = {}
    for s, v in va.items():
        members = []
        for k in v["idx"]:
            members.append(SimpleNamespace(info={"faces": [SimpleNamespace(status=x, details={}) for x in info[(s, k)]]}))
        import bestframe.faces as bf
        saved = bf.mouth_status
        bf.mouth_status = lambda f: (f.status, "")
        try:
            elim[s] = eliminations(members)
        finally:
            bf.mouth_status = saved
    n_img = len(info)
    n_face = sum(bool(v) for v in info.values())
    cnt = {}
    for v in info.values():
        for x in v:
            cnt[x] = cnt.get(x, 0) + 1
    L = [f"Photo Triage doğrulama: {len(va)} seri, {n_img} kare; yüzlü kare {n_face}",
         "  yüz başına ağız kararı: " + ", ".join(f"{k} {c}" for k, c in sorted(cnt.items(), key=lambda t: -t[1]))]
    reasons = {}
    for s, e in elim.items():
        for r in e.values():
            reasons[r] = reasons.get(r, 0) + 1
    L.append("  elenen kare: " + (", ".join(f"{k} {c}" for k, c in reasons.items()) or "yok"))
    for title, agree in (("tüm çiftler", 0.0), ("uyum ≥ %70", 0.7)):
        for reason in sorted(set(reasons)) + ["hepsi"]:
            hit = tot = 0
            for s, i, j, p, *_ in pva:
                e = elim[s]
                ei, ej = (i in e and (reason == "hepsi" or e[i] == reason)), (j in e and (reason == "hepsi" or e[j] == reason))
                if ei == ej or i in e and j in e:
                    continue
                if max(p, 1 - p) < agree or p == 0.5:
                    continue
                keep_i = not ei
                hit += (p > 0.5) == keep_i
                tot += 1
            if tot:
                L.append(f"  [{title}] {reason}: elenmeyen kareyi insanların seçtiği çift {hit}/{tot} = {hit / tot:.1%}")
    # Aynı çiftlerde Bradley–Terry (eğitim serilerinde öğrenilmiş, L2 = 3) ve kuralın genel etkisi
    import eval_triage as et
    from bestframe import ranking
    tr, ptr = h.load("egitim")
    w, sc = h.fit(tr, ptr, 3.0)
    D, y = et.design(va, pva, sc)
    m = D @ np.asarray(w, float)
    m_rule = m.copy()
    sub = np.zeros(len(pva), bool)
    for k, (s, i, j, *_) in enumerate(pva):
        e = elim[s]
        if (i in e) != (j in e):
            sub[k] = True
            m_rule[k] = -1e3 if i in e else 1e3
    L.append("\n  Aynı çiftlerde Bradley–Terry ve kural:")
    for agree, title in ((0.0, "tüm çiftler"), (0.7, "uyum ≥ %70")):
        a1, n1 = ranking.pair_accuracy(m[sub][:, None], y[sub], np.ones(1), agree)
        a2, _ = ranking.pair_accuracy(m_rule[sub][:, None], y[sub], np.ones(1), agree)
        b1, nb = ranking.pair_accuracy(m[:, None], y, np.ones(1), agree)
        b2, _ = ranking.pair_accuracy(m_rule[:, None], y, np.ones(1), agree)
        L.append(f"  [{title}] elemenin karar verdiği {n1} çift: BT {a1:.1%}, kural {a2:.1%}; "
                 f"tüm {nb} çift: BT {b1:.1%}, BT + eleme {b2:.1%}")
    txt = "\n".join(L)
    print(txt)
    out.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
