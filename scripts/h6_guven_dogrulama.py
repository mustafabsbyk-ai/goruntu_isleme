"""H6 çekimser karar: skor farkından daha iyi bir güven ölçüsü var mı? Yalnızca doğrulama serileri.

Model ve seçiciler eğitim serilerinde kurulur, %80 kapsamdaki doğruluk artışı doğrulama serilerinde
karşılaştırılır. Sınama serilerine dokunulmaz.

    python scripts/h6_guven_dogrulama.py --out sonuclar/hafta5/h6_guven_dogrulama.txt
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_triage as et  # noqa: E402
import h5_deney as h  # noqa: E402
from bestframe import ranking  # noqa: E402


def gain(conf, D, y, w, agree=0.0):
    keep = (np.abs(y - .5) > 1e-9) & (np.maximum(y, 1 - y) >= agree)
    m, c = D[keep] @ w, conf[keep]
    corr = np.where(m == 0, .5, ((m > 0) == (y[keep] > .5)).astype(float))
    o = np.argsort(-c, kind="stable")
    k = int(round(.8 * len(o)))
    return 100 * (corr[o[:k]].mean() - corr.mean()), corr.mean()


def oof_m(pairs, D, y, k=5, seed=0):
    """Eğitim çiftlerinde seri gruplu çapraz doğrulamayla (sızıntısız) skor farkı."""
    ser = np.array([p[0] for p in pairs])
    us = np.unique(ser)
    fold = dict(zip(us, np.random.default_rng(seed).integers(0, k, len(us))))
    f = np.array([fold[s] for s in ser])
    m = np.zeros(len(y))
    for q in range(k):
        m[f == q] = D[f == q] @ ranking.fit_bt(D[f != q], y[f != q], l2=3.0)
    return m


def selector_feats(D, m, cache, pairs):
    s = np.sign(m)[:, None]
    nser = np.array([len(cache[p[0]]["idx"]) for p in pairs])
    return np.column_stack([np.abs(m), np.abs(D), s * D, (s * D > 0).sum(1), np.abs(D).sum(1), np.log(nser)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    if out.exists():
        sys.exit(f"{out} zaten var")
    tr, ptr = h.load("egitim")
    va, pva = h.load("dogrulama")
    w, sc = h.fit(tr, ptr, 3.0)
    Dt, yt = et.design(tr, ptr, sc)
    Dv, yv = et.design(va, pva, sc)
    mv = Dv @ w
    rows = []

    def add(name, cv):
        g, a = gain(cv, Dv, yv, w)
        g7, _ = gain(cv, Dv, yv, w, .7)
        rows.append((name, g, g7, a))

    add("A  skor farkı |m| (kullanılan)", np.abs(mv))
    rng = np.random.default_rng(0)
    ser = np.array([p[0] for p in ptr])
    us = np.unique(ser)
    W = []
    for _ in range(50):
        idx = np.concatenate([np.where(ser == s)[0] for s in rng.choice(us, len(us))])
        W.append(ranking.fit_bt(Dt[idx], yt[idx], l2=3.0))
    M = Dv @ np.array(W).T
    add("B1 50 modellik topluluk: |ortalama| / std", np.abs(M.mean(1)) / (M.std(1) + 1e-3))
    add("B2 50 modellik topluluk: oy birliği", np.abs((M > 0).mean(1) - .5))
    add("C1 kareler arası fark Σ|Δz|", np.abs(Dv).sum(1))
    add("C2 netlik farkı |Δz|", np.abs(Dv[:, :2]).sum(1))
    for p in (0.5, 1, 2):
        add(f"A·C1^{p:g}", np.abs(mv) * np.abs(Dv).sum(1) ** p)
    mt = oof_m(ptr, Dt, yt)
    keep = np.abs(yt - .5) > 1e-9
    corr_t = ((mt > 0) == (yt > .5)).astype(float)
    Ft = selector_feats(Dt, mt, tr, ptr)
    mu, sd = Ft.mean(0), Ft.std(0) + 1e-9
    Ftz = np.column_stack([(Ft - mu) / sd, np.ones(len(Ft))])
    Fvz = np.column_stack([(selector_feats(Dv, mv, va, pva) - mu) / sd, np.ones(len(Dv))])
    for l2 in (0.1, 1, 10, 100):
        add(f"D  doğru/yanlış seçici (lojistik, L2={l2:g})", Fvz @ ranking.fit_bt(Ftz[keep], corr_t[keep], l2=l2))
        add(f"E  insan uyumu gücü tahmini (L2={l2:g})", Fvz @ ranking.fit_bt(Ftz, np.abs(yt - .5) * 2, l2=l2))
    L = [f"Doğrulama: {len(va)} seri; tam kapsam doğruluğu {rows[0][3]:.1%}. %80 kapsamda artış (puan):",
         f"  {'güven ölçüsü':<46}{'tüm çiftler':>12}{'uyum≥%70':>10}"]
    L += [f"  {n:<46}{g:>+12.1f}{g7:>+10.1f}" for n, g, g7, _ in rows]
    best = max(rows[1:], key=lambda r: r[1])
    L.append(f"\n{len(rows) - 1} seçenek denendi; en iyisi ({best[0].strip()}) tüm çiftlerde {best[1]:+.1f} puan. "
             "Hiçbiri 3 puana yaklaşmadığından sınama serilerinde yeniden ölçüm yapılmadı.")
    txt = "\n".join(L)
    print(txt)
    out.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
