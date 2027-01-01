"""Doğrulama serilerinde keşifsel çözümlemeler (rapor Bölüm 5.4.6, Tablo 25 ve 26). Sınama serileri okunmaz.

A  her kuralın tek başına ve birlikte birinci öneriye etkisi: düzelen, bozulan, değişmeyen yanlış
B  genişletilmiş modelin, aynı eğitim serilerinde beş netlik ölçütüyle öğrenilen netlik modeline göre farkı
C  üç ve üstü kareli serilerde eşit sayıda ikinci öneriyle insanların birincisini yakalama oranı
Ağırlıklar yalnızca eğitim serilerinde öğrenilir. Önce h7_tam_sistem.py ve h8_kusur_kurali.py önbellekleri gerekir.

    python scripts/h12_kural_butce.py --out sonuclar/hafta12/h12_kural_butce.txt
"""
import argparse
import csv
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import h7_tam_sistem as ts  # noqa: E402
import h7_tercih_modeli as tm  # noqa: E402
import h8_kusur_kurali as h8  # noqa: E402
from bestframe import config, kusur, ranking  # noqa: E402
from h10_seri_duzeyi_v2 import yalin  # noqa: E402

NETLIK = ["sharp_lapvar", "sharp_tenengrad", "tenengrad_center", "laplace_half", "reblur"]


def main(yaz):
    tr, ptr = tm.load('egitim'); va, pva = tm.load('dogrulama')
    w, sc = tm.fit(tr, ptr, 100); M = tm.model_dict(w, sc)
    D, y = tm.design(tr, ptr, sc)
    N = [ranking.ALL_NAMES.index(a) for a in NETLIK]
    K = pickle.loads(h8.CACHE.read_bytes()); temiz = {}
    for r in csv.DictReader(open(ts.CACHE, encoding='utf-8')):
        if r['kosul'] == 'temiz': temiz.setdefault(int(r['seri']), {})[int(r['kare'])] = r
    sira = {}
    for s, i, j, p, ra, rb in pva: sira.setdefault(s, {}).update({i: ra, j: rb})
    VAR = {k: getattr(config, k) for k in ('CLIP_RULE', 'DARK_RULE_SHADOW', 'NOISE_RULE', 'NOISE_ABSTAIN')}
    ALL0 = config.DARK_RULE_ALL
    def sec(s, kural):
        ks = sorted(temiz[s]); X = np.array([[float(temiz[s][k][a]) for a in ranking.ALL_NAMES] for k in ks])
        config.CLIP_RULE = VAR['CLIP_RULE'] if 'parlak' in kural else None
        config.DARK_RULE_SHADOW = VAR['DARK_RULE_SHADOW'] if 'karanlik' in kural else 1e9
        config.DARK_RULE_ALL = ALL0 if 'karanlik' in kural else 1e9
        config.NOISE_RULE = VAR['NOISE_RULE'] if 'gurultu' in kural else None
        config.NOISE_ABSTAIN = VAR['NOISE_ABSTAIN'] if 'gurultu' in kural else None
        t = [int(temiz[s][k]['duzey']) for k in ks] if temiz[s][ks[0]]['duzey'] != '' and 'goz' in kural else None
        ex = [temiz[s][k]['elendi'] == '1' for k in ks] if 'eleme' in kural else None
        d = kusur.defects(K['temiz', s][1]) if {'karanlik', 'gurultu'} & set(kural) else None
        return ranking.select(X, M, abstain_prob=.52, tiers=t, excluded=ex, defects=d)
    S = sorted(temiz); h = {s: min(sira[s], key=sira[s].get) for s in S}; n = {s: len(temiz[s]) for s in S}
    T = {'goz': ['goz'], 'eleme (ağız, kayıp yüz)': ['eleme'], 'parlak': ['parlak'], 'karanlik': ['karanlik'], 'gurultu': ['gurultu'], 'hepsi': ['goz', 'eleme', 'parlak', 'karanlik', 'gurultu']}
    taban = {s: sec(s, [])for s in S}
    yaz('\nA. Her kural tek başına, kuralsız modele eklendiğinde birinci öneri')
    for ad, k in T.items():
        o = {s: sec(s, k) for s in S}
        for g, Q in (('bütün', S), ('3+', [s for s in S if n[s] > 2])):
            d = [s for s in Q if o[s]['order'][0] != taban[s]['order'][0]]
            du = sum(o[s]['order'][0] == h[s] for s in d); bo = sum(taban[s]['order'][0] == h[s] for s in d)
            yaz(f"  {ad:<25}{g:<6} değişen {len(d):>3}  düzelen {du:>3}  bozulan {bo:>3}  ikisi de yanlış {len(d)-du-bo:>3}  ikinci öneri {sum(len(o[s]['best'])==2 for s in Q)}")
        if ad == 'hepsi': son = o
    yaz('son sistem Top-1', np.mean([son[s]['order'][0] == h[s] for s in S]), 'beklenen .536')

    def ga(x):
        x = np.asarray(x, float); g = x[np.random.default_rng(0).integers(len(x), size=(5000, len(x)))].mean(1)
        lo, hi = np.percentile(g, [2.5, 97.5]) * 100; return f"{100*x.mean():+.1f} [{lo:+.1f}; {hi:+.1f}]"
    gen = {s: yalin(va[s]['X'], M) for s in S}
    bt = {s: np.asarray(ranking.series_scores(va[s]['X'], M)[0]) for s in S}
    raw = {s: np.log1p(np.asarray(va[s]['raw'], float)) for s in S}
    wn = ranking.fit_signed(D[:, N], y, np.asarray(tm.SIGNS)[N], 100); Wn = np.zeros(len(w)); Wn[N] = wn
    cok = {s: np.asarray(ranking.series_scores(va[s]['X'], tm.model_dict(Wn, sc))[0]) for s in S}
    sir = lambda v: np.argsort(-v, kind='stable')
    yaz('\nB0. Çok ölçütlü netlik tabanı (5 netlik ölçütü, aynı eğitim)', dict(zip([ranking.ALL_NAMES[i] for i in N], wn.round(3))))
    for g, Q in (('bütün', S), ('iki', [s for s in S if n[s] == 2]), ('3+', [s for s in S if n[s] > 2])):
        t = {a: np.array([sir(v[s])[0] == h[s] for s in Q], float) for a, v in (('bt', bt), ('ham', raw), ('cok', cok))}
        t['son'] = np.array([son[s]['order'][0] == h[s] for s in Q], float)
        yaz(f"  {g:<6}", {a: round(100 * v.mean(), 1) for a, v in t.items()}, ' bt-çok', ga(t['bt'] - t['cok']), ' son-çok', ga(t['son'] - t['cok']), ' bt-ham', ga(t['bt'] - t['ham']))
    P = [p for p in pva if p[0] in temiz]; yy = np.array([p[3] for p in P]); sid = np.array([p[0] for p in P])
    ix = {s: {k: i for i, k in enumerate(va[s]['idx'])} for s in S}
    m = {a: np.array([v[s][i] - v[s][j] for s, i, j, *_ in P]) for a, v in (('bt', bt), ('ham', raw), ('cok', cok))}
    for ag in (0., .7):
        yaz('  çift', ag, 'bt/çok', tm.compare(m['bt'], m['cok'], yy, sid, ag), 'bt/ham', tm.compare(m['bt'], m['ham'], yy, sid, ag))
    yaz('\nC. Eşit ikinci öneri bütçesi, 3+ kareli seriler')
    Q = [s for s in S if n[s] > 2]
    for m_ in (sum(len(gen[s]['best']) == 2 for s in Q), sum(len(son[s]['best']) == 2 for s in Q)):
        def kisa(v, olc):
            o = [sir(v[s]) for s in Q]; gap = np.array([olc[s][sir(olc[s])[0]] - olc[s][sir(olc[s])[1]] for s in Q])
            iki = np.zeros(len(Q)); iki[np.argsort(gap, kind='stable')[:m_]] = 1
            t1 = np.array([a[0] == h[s] for a, s in zip(o, Q)], float); t2 = np.array([h[s] in a[:2] for a, s in zip(o, Q)], float)
            return t1, t2, np.where(iki > 0, t2, t1)
        t1, t2, A = kisa(bt, bt); B = t1 + (t2 - t1) * m_ / len(Q); Cc = kisa(bt, raw)[2]; E = kisa(raw, raw)[2]
        yaz(f"  bütçe {m_}/{len(Q)}: BT farkı {A.mean():.1%}, BT sırası+rastgele seri {B.mean():.1%}, BT sırası+netlik farkı {Cc.mean():.1%}, netlik sırası+netlik farkı {E.mean():.1%}")
        yaz('    BT−rastgele', ga(A - B), ' BT−netlik farkı', ga(A - Cc), ' BT−yalnız netlik', ga(A - E))
    so = np.array([h[s] in son[s]['best'] for s in Q], float); st1=np.array([son[s]['order'][0]==h[s] for s in Q],float); st2=np.array([h[s] in son[s]['order'][:2] for s in Q],float)
    b=sum(len(son[s]['best'])==2 for s in Q)/len(Q); yaz('  prototip', so.mean(), 'kendi sırası+rastgele', (st1+(st2-st1)*b).mean(), ga(so-(st1+(st2-st1)*b)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    if out.exists():
        sys.exit(f"{out} zaten var")
    np.set_printoptions(legacy="1.25")  # np.float64(...) yerine yalın sayı
    L = []

    def yaz(*a):
        L.append(" ".join(str(x) for x in a))
        print(L[-1], flush=True)
    main(yaz)
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
