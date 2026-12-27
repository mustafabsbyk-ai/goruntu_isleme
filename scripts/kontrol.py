"""Kurulum denetimi: sunumdan / teslimden önce bu bilgisayarda her şeyin hazır olduğunu doğrular.

    python scripts/kontrol.py            # paketler, model dosyaları, ağırlıklar, sentetik seride uçtan uca çalışma
    python scripts/kontrol.py --testler  # ayrıca birim testleri

Hiçbir dosya yazmaz.
"""
import argparse
import importlib
import importlib.metadata
import json
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

ok_all = True


def line(ok, text, hint=""):
    global ok_all
    ok_all &= bool(ok) or ok is None
    mark = "TAMAM " if ok else ("BİLGİ " if ok is None else "SORUN ")
    print(f"[{mark}] {text}" + (f"\n          -> {hint}" if hint and not ok else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testler", action="store_true")
    a = ap.parse_args()

    v = sys.version_info
    line(v >= (3, 9), f"Python {v.major}.{v.minor}.{v.micro}", "Python 3.9 veya üstü gerekir (3.10–3.12 önerilir)")

    need = [("numpy", "numpy"), ("cv2", "opencv-python"), ("flask", "flask"), ("mediapipe", "mediapipe")]
    for mod, pkg in need:
        try:
            importlib.import_module(mod)
            try:
                ver = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                ver = ""
            line(True, f"{pkg} {ver}")
        except Exception as e:
            fatal = mod != "mediapipe"
            line(False if fatal else None,
                 f"{pkg} yüklenemedi ({e.__class__.__name__})" +
                 ("" if fatal else ": göz/bakış ölçütleri kapalı çalışır, geri kalan her şey çalışır"),
                 f"pip install {pkg}")
    for mod, pkg, why in [("pillow_heif", "pillow-heif", "iPhone HEIC fotoğrafları için"),
                          ("matplotlib", "matplotlib", "yalnızca deney grafikleri için"),
                          ("pandas", "pandas", "yalnızca CERTH değerlendirmesi için")]:
        try:
            importlib.import_module(mod)
            line(True, f"{pkg} (isteğe bağlı, {why})")
        except Exception:
            line(None, f"{pkg} yok (isteğe bağlı, {why})")

    from bestframe import config, ranking
    for p in [config.HAAR_FACE, config.HAAR_PROFILE, config.HAAR_EYE, config.HAAR_EYE_GLASSES,
              config.MP_FACE_LANDMARKER]:
        line(p.exists(), f"model dosyası {p.relative_to(ROOT)}", "models/ klasörünü depodan eksiksiz kopyalayın")

    w = config.WEIGHTS_FILE
    if w.exists():
        m = json.loads(w.read_text(encoding="utf-8"))
        line(True, f"{w.name}: eğitilmiş ağırlıklar (L2 = {m.get('l2')}, çekimser eşik {m.get('abstain_prob')})")
    else:
        line(None, f"{w.name} yok: varsayılan (eğitilmemiş) ağırlıklar kullanılır")
    line(ranking.load_model() is not None, "model yükleniyor")

    # Uçtan uca: iki sentetik sahne × 6 varyant (bellekte), kümeleme + seçim
    from make_synthetic import scene, variants
    from bestframe.pipeline import process_images
    imgs, paths = [], []
    for s in (0, 1):
        for name, im in variants(scene(s), s).items():
            imgs.append(im)
            paths.append(Path(f"sahne{s}_{name}.jpg"))
    t = time.perf_counter()
    try:
        res = process_images(paths, images=imgs)
        dt = time.perf_counter() - t
        best = [res_i.frames[res_i.best[0]].path.name for res_i in res]
        line(len(res) >= 2, f"uçtan uca çalışma: {len(imgs)} kare -> {len(res)} sahne, "
                            f"{dt:.1f} s ({1000 * dt / len(imgs):.0f} ms/kare); seçilenler: {', '.join(best)}",
             "sentetik iki sahne ayrı gruplanmalıydı")
        line(all(b.endswith("_net.jpg") for b in best), "her sentetik sahnede net kare seçildi",
             "bulanık/karanlık bir kare seçildi; ağırlık dosyasını kontrol edin")
    except Exception as e:
        line(False, f"uçtan uca çalışma başarısız: {e!r}")

    if a.testler:
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
        r = unittest.TextTestRunner(verbosity=0, stream=open("NUL" if sys.platform == "win32" else "/dev/null", "w")).run(suite)
        line(r.wasSuccessful(), f"birim testleri {r.testsRun - len(r.failures) - len(r.errors)}/{r.testsRun}")

    print("\nSONUÇ:", "HAZIR" if ok_all else "yukarıdaki SORUN satırlarını giderin")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
