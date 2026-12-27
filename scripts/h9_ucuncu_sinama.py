"""Üçüncü sınama: etiketli Photo Triage serilerinden hiçbir aşamada kullanılmamış olanların tamamı.

İndirme, ölçüm ve özet h7_bagimsiz.py ile aynıdır; yalnızca seri listesi ve dosya yolları değişir, ayrıca güncel
sistemin (az pozlama ve gürültü kurallarıyla) verdiği son sıra "sira" sütununa yazılır.
Ölçüm planı sonuçlardan önce sonuclar/hafta9/h9_plan.txt dosyasına yazılmıştır.

    python scripts/h9_ucuncu_sinama.py sec
    python scripts/h9_ucuncu_sinama.py indir
    python scripts/h9_ucuncu_sinama.py hesapla --workers 9
    python scripts/h9_ucuncu_sinama.py ozet --out sonuclar/hafta9/h9_ucuncu_sinama.txt
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h7_bagimsiz as b  # noqa: E402
from bestframe import datasets, ranking  # noqa: E402

ESKI = ("train_val/train_val_imgs", "train_val_sinama2", "train_val_sinama3", "train_val_bagimsiz")
b.IMGS = b.KOK / "train_val_ucuncu"
b.LISTE = b.tm.h.ROOT / "sonuclar" / "hafta9" / "h9_seriler.txt"
b.CACHE = b.tm.h.ROOT / "cache" / "h9_ucuncu.csv"

b.FIELDS = b.FIELDS + ["sira"]
_run = b.run


def run(sid, paths):
    """h7_bagimsiz.run + güncel sistemin son sırası."""
    orig, son = ranking.select, {}

    def tut(X, model, **kw):
        r = orig(X, model, **kw)
        son["order"] = [int(i) for i in r["order"]]
        return r
    ranking.select = tut
    try:
        satir = _run(sid, paths)
    finally:
        ranking.select = orig
    for r, i in enumerate(son["order"]):
        satir[i]["sira"] = r
    return satir


b.run = run


def sec(a):
    if b.LISTE.exists():
        sys.exit(f"{b.LISTE} zaten var")
    used = set()
    for d in ESKI:
        used |= set(datasets.triage_series(b.KOK / d))
    S = defaultdict(set)
    for s, i, j, *_ in b.ciftler():
        S[s] |= {i, j}
    kalan = sorted(set(S) - used)
    b.LISTE.write_text("".join(f"{s:06d}-{k:02d}.JPG\n" for s in kalan for k in sorted(S[s])), encoding="utf-8")
    print(len(S), "etiketli seri;", len(set(S) & used), "kullanılmış;", len(kalan), "kalan;",
          sum(len(S[s]) for s in kalan), "kare")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sec", "indir", "hesapla", "ozet"])
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--cache", default=str(b.CACHE))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    {"sec": sec, "indir": b.indir, "hesapla": b.hesapla, "ozet": b.ozet}[a.cmd](a)
