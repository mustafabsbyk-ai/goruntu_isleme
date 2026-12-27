"""Photo Triage serileri için ölçütleri hesaplayıp CSV önbelleğine yazar.

Ölçütler seri bağlamında (ortak ölçüm bölgesiyle) hesaplanır. Bozulma deneyleri için
--perturb ile her kareye gürültü ya da gama uygulanmış sürüm hesaplanabilir.

    python scripts/triage_features.py --images D:/veri/phototriage/train --out cache/train.csv --workers 4
    python scripts/triage_features.py --images D:/veri/phototriage/test --out cache/test_noise10.csv --perturb noise10
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bestframe import config, datasets, ranking  # noqa: E402
from bestframe.features import compute_series  # noqa: E402
from bestframe.imageio import add_gaussian_noise, gamma, read_image  # noqa: E402

FIELDS = ["series", "idx", "path"] + ranking.NAMES + ["lapvar_raw", "mean_brightness"]


def perturb(img, kind, seed):
    if not kind:
        return img
    if kind.startswith("noise"):
        return add_gaussian_noise(img, float(kind[5:]), seed)
    if kind.startswith("gamma"):
        return gamma(img, float(kind[5:]))
    raise ValueError(kind)


def set_mask_method(method):
    """İşçi süreçler config'i yeniden yüklediğinden yöntem her süreçte ayrıca ayarlanır."""
    if method:
        config.SUBJECT_MASK_METHOD = method


def run_series(sid, frames, kind):
    idxs = sorted(frames)
    imgs = [perturb(read_image(frames[i]), kind, sid * 100 + i) for i in idxs]
    rows = []
    for i, (f, info) in zip(idxs, compute_series(imgs)):
        rows.append({"series": sid, "idx": i, "path": str(frames[i]), **f, "lapvar_raw": info["lapvar_raw"],
                     "mean_brightness": info["mean_brightness"]})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--perturb", default="", help="noise10 | gamma0.7 | gamma1.5")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-series", type=int, default=0)
    ap.add_argument("--mask-method", choices=["v1", "v2", "v3"], default="",
                    help="konu maskesi yöntemi (verilmezse config.SUBJECT_MASK_METHOD)")
    a = ap.parse_args()
    set_mask_method(a.mask_method)
    print(f"konu maskesi: {config.SUBJECT_MASK_METHOD}")

    series = datasets.triage_series(a.images)
    sids = sorted(series)[: a.max_series or None]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():  # kaldığı yerden devam
        with open(out, encoding="utf-8") as f:
            done = {int(r["series"]) for r in csv.DictReader(f)}
    todo = [s for s in sids if s not in done]
    print(f"{len(sids)} seri, {len(done)} önbellekte, {len(todo)} hesaplanacak")
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        if a.workers > 1:
            with ProcessPoolExecutor(a.workers, initializer=set_mask_method,
                                     initargs=(a.mask_method,)) as ex:
                futs = [ex.submit(run_series, s, series[s], a.perturb) for s in todo]
                for k, fu in enumerate(as_completed(futs), 1):
                    w.writerows(fu.result())
                    print(f"\r{k}/{len(todo)}", end="", file=sys.stderr)
        else:
            for k, s in enumerate(todo, 1):
                w.writerows(run_series(s, series[s], a.perturb))
                print(f"\r{k}/{len(todo)}", end="", file=sys.stderr)
    print(f"\nYazıldı: {out}")


if __name__ == "__main__":
    main()
