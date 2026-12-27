"""Komut satırı: bir klasördeki kareleri gruplar, her grupta en iyi kareyi seçer.

Örnek:
    python select_best.py ornek_klasor --html rapor.html --json sonuc.json
"""
import argparse
import sys
from pathlib import Path

from bestframe import config
from bestframe.pipeline import process_folder
from bestframe.report import render_html, series_head, to_json


def free_path(path):
    """Var olan bir raporun üzerine yazmamak için _2, _3 ... ekler."""
    path = Path(path)
    cand, k = path, 2
    while cand.exists():
        cand = path.with_name(f"{path.stem}_{k}{path.suffix}")
        k += 1
    return cand


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--html", default=None, help="HTML rapor yolu (varsayılan: <klasör>/en_iyi_kare_rapor.html)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--no-cluster", action="store_true", help="Tüm klasörü tek seri say")
    ap.add_argument("--no-faces", action="store_true", help="Yüz/göz ölçütlerini kapat")
    ap.add_argument("--teknik", action="store_true", help="ölçüt adları ve puan farklarıyla teknik açıklama")
    ap.add_argument("--threshold", type=float, default=None,
                    help="sabit kümeleme eşiği (verilmezse kare sayısına göre uyarlanır; "
                         f"v3 sabit eşiği {config.CLUSTER_THRESHOLD})")
    a = ap.parse_args()

    prog = lambda i, n: print(f"\r{i}/{n} kare işlendi", end="", file=sys.stderr)
    warnings = []
    try:
        res = process_folder(a.folder, warnings=warnings, cluster=not a.no_cluster, use_faces=not a.no_faces,
                             threshold=a.threshold, progress=prog)
    except FileNotFoundError as e:
        sys.exit(f"Hata: {e}")
    print(file=sys.stderr)
    for w in warnings:
        print("Uyarı:", w)
    for k, r in enumerate(res, 1):
        best = ", ".join(r.frames[i].path.name for i in r.best)
        if a.teknik:
            print(f"Seri {k} ({len(r.frames)} kare): {best}  [{series_head(r)}]")
            lines = r.explanation
        else:
            print(f"Sahne {k} ({len(r.frames)} fotoğraf): {r.summary_head}")
            lines = r.summary
        for line in lines:
            print("   -", line)
    out = free_path(a.html or Path(a.folder) / "en_iyi_kare_rapor.html")
    out.write_text(render_html(res, warnings=warnings), encoding="utf-8")
    print(f"HTML rapor: {out}")
    if a.json:
        js = free_path(a.json)
        js.write_text(to_json(res), encoding="utf-8")
        print(f"JSON: {js}")


if __name__ == "__main__":
    main()
