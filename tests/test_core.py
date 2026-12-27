"""Çekirdek bileşenlerin sentetik verilerle birim testleri.

    python -m unittest discover -s tests -v
"""
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from bestframe import clustering, config, faces, quality, ranking  # noqa: E402
from bestframe.features import compute_series  # noqa: E402
from make_synthetic import motion_blur, scene, variants  # noqa: E402


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


class Noise(unittest.TestCase):
    def test_immerkaer_estimates_sigma(self):
        flat = np.full((400, 400), 120, np.uint8)
        rng = np.random.default_rng(0)
        for s in (5, 10, 20):
            noisy = np.clip(flat + rng.normal(0, s, flat.shape), 0, 255).astype(np.uint8)
            est = quality.noise_sigma_immerkaer(noisy)
            self.assertAlmostEqual(est, s, delta=0.2 * s)


class Sharpness(unittest.TestCase):
    def test_noise_aware_beats_raw(self):
        img = gray(scene(3))
        sharp = img
        rng = np.random.default_rng(1)
        blurry_noisy = np.clip(cv2.GaussianBlur(img, (0, 0), 2.5) + rng.normal(0, 18, img.shape),
                               0, 255).astype(np.uint8)
        a, b = quality.sharpness(sharp), quality.sharpness(blurry_noisy)
        # Gürültü farkındalıklı ölçüt net kareyi açık farkla önde tutar
        self.assertGreater(a["lapvar"] - b["lapvar"], a["lapvar_raw"] - b["lapvar_raw"])
        self.assertGreater(a["lapvar"], b["lapvar"])

    def test_noise_variance_subtraction(self):
        self.assertAlmostEqual(quality.LAPLACE_NOISE_GAIN, 80.0)
        self.assertAlmostEqual(quality.SOBEL_NOISE_GAIN, 24.0)
        rng = np.random.default_rng(3)
        pure_noise = np.clip(128 + rng.normal(0, 10, (400, 400)), 0, 255).astype(np.uint8)
        s = quality.sharpness(pure_noise)
        # Düz yüzeye eklenen gürültü ham ölçütte "netlik" olarak görünür, düzeltilmiş ölçütte görünmez
        self.assertGreater(s["lapvar_raw"], 8.0)
        self.assertLess(np.expm1(s["lapvar"]), 0.05 * np.expm1(s["lapvar_raw"]))

    def test_motion_anisotropy(self):
        img = gray(scene(2))
        a0, _ = quality.gradient_orientation(img)
        a1, theta = quality.gradient_orientation(gray(motion_blur(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), 31, 0)))
        self.assertGreater(a1, a0)
        # Yatay hareket bulanıklığı -> bulanıklık yönü ~0° (ya da 180°)
        self.assertLess(quality.angle_diff(quality.blur_direction(theta), 0.0), 20)
        # Eğik yön: çekirdek açısı saat yönünün tersine ölçülür; kestirim aynı kuralı izlemeli
        for ang in (30, 120):
            _, th = quality.gradient_orientation(gray(motion_blur(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), 31, ang)))
            self.assertLess(quality.angle_diff(quality.blur_direction(th), ang), 20)


class SubjectMask(unittest.TestCase):
    def test_v3_finds_sharp_region_and_is_deterministic(self):
        """Sol yarısı net, sağ yarısı aynı dokunun bulanık hâli olan görüntüde v3 maskesi net yarıda
        yoğunlaşmalı ve aynı girdiyle aynı sonucu vermelidir."""
        rng = np.random.default_rng(3)
        tex = cv2.GaussianBlur(rng.integers(0, 255, (400, 600, 3)).astype(np.uint8), (0, 0), 1.0)
        blur = cv2.GaussianBlur(tex, (0, 0), 6)
        w = tex.shape[1]
        mix = tex.copy()
        mix[:, w // 2:] = blur[:, w // 2:]
        gray = cv2.cvtColor(mix, cv2.COLOR_BGR2GRAY)
        m1, _ = quality.subject_mask(gray, method="v3", img=mix)
        m2, _ = quality.subject_mask(gray, method="v3", img=mix)
        self.assertEqual(m1.shape, gray.shape)
        self.assertTrue(np.array_equal(m1, m2))
        left, right = (m1[:, : w // 2] > 0).mean(), (m1[:, w // 2:] > 0).mean()
        self.assertGreater(left, 2 * right)


class Exposure(unittest.TestCase):
    def test_dark_gets_gamma_and_clip_measured(self):
        img = gray(scene(1))
        dark = (img * 0.2).astype(np.uint8)
        e, corrected = quality.exposure(dark)
        self.assertLess(e["gamma"], 1.0)
        self.assertGreater(corrected.mean(), dark.mean())
        bright = np.clip(img.astype(int) + 120, 0, 255).astype(np.uint8)
        self.assertGreater(quality.exposure(bright)[0]["clip_high"], quality.exposure(img)[0]["clip_high"])


class Clustering(unittest.TestCase):
    def test_purity_on_synthetic_scenes(self):
        imgs, truth = [], []
        for s in range(5):
            v = variants(scene(s), s)
            for k in ("net", "gauss_bulanik", "hareket_bulanik", "gurultulu_bulanik"):
                imgs.append(cv2.resize(v[k], (256, 170)))
                truth.append(s)
        order = np.random.default_rng(0).permutation(len(imgs))
        imgs, truth = [imgs[i] for i in order], [truth[i] for i in order]
        lab = clustering.cluster_images(imgs)
        self.assertGreaterEqual(clustering.purity(lab, truth), 0.9)
        self.assertGreaterEqual(clustering.inverse_purity(lab, truth), 0.9)

    @staticmethod
    def _reference_average_linkage(D, threshold):
        """Önceki (döngülü) UPGMA uygulaması; vektörel sürümle birebir aynı sonucu vermeli."""
        n = D.shape[0]
        clusters = {i: [i] for i in range(n)}
        C = D.astype(np.float64).copy()
        np.fill_diagonal(C, np.inf)
        active = list(range(n))
        while len(active) > 1:
            sub = C[np.ix_(active, active)]
            k = np.argmin(sub)
            a, b = active[k // len(active)], active[k % len(active)]
            if C[a, b] > threshold:
                break
            na, nb = len(clusters[a]), len(clusters[b])
            for c in active:
                if c not in (a, b):
                    C[a, c] = C[c, a] = (na * C[a, c] + nb * C[b, c]) / (na + nb)
            clusters[a] += clusters.pop(b)
            active.remove(b)
            C[b, :] = C[:, b] = np.inf
        labels = np.empty(n, int)
        for lab, (_, members) in enumerate(sorted(clusters.items(), key=lambda kv: min(kv[1]))):
            labels[members] = lab
        return labels

    def test_vectorized_linkage_matches_reference(self):
        rng = np.random.default_rng(1)
        for n in (2, 5, 30, 80):
            X = rng.normal(size=(n, 4))
            D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
            D = D / D.max()
            merges = clustering.linkage_merges(D)
            for t in (0.0, 0.1, 0.3, 0.5, 0.8, 1.0):
                np.testing.assert_array_equal(clustering.labels_from_merges(merges, n, t),
                                              self._reference_average_linkage(D, t))
                np.testing.assert_array_equal(clustering.average_linkage(D, t),
                                              self._reference_average_linkage(D, t))

    def test_geometric_verification_is_order_independent(self):
        a = scene(1)
        h, w = a.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 4, 1.08)
        b = cv2.warpAffine(a, M, (w, h))
        ka, kb = clustering.sift_keypoints(a), clustering.sift_keypoints(b)
        self.assertGreater(clustering.geometric_inliers(ka, kb), 0)
        self.assertEqual(clustering.geometric_inliers(ka, kb), clustering.geometric_inliers(kb, ka))

    def test_adaptive_threshold_decreases_and_is_bounded(self):
        lo, hi = config.CLUSTER_ADAPT_RANGE
        ts = [clustering.adaptive_threshold(n) for n in (1, 2, 26, 105, 263, 795, 5000)]
        self.assertTrue(all(a >= b for a, b in zip(ts, ts[1:])))
        self.assertTrue(all(lo <= t <= hi for t in ts))
        self.assertAlmostEqual(clustering.adaptive_threshold(263),
                               config.CLUSTER_ADAPT_A - config.CLUSTER_ADAPT_B * np.log(263))


class BradleyTerry(unittest.TestCase):
    def test_recovers_weights(self):
        rng = np.random.default_rng(0)
        w_true = np.array([1.5, -1.0, 0.0])
        D = rng.normal(size=(3000, 3))
        y = 1 / (1 + np.exp(-D @ w_true))
        w = ranking.fit_bt(D, y, l2=0.01)
        np.testing.assert_allclose(w, w_true, atol=0.05)

    def test_abstains_on_near_equal_frames(self):
        model = ranking.default_model()
        x = {n: 0.5 for n in ranking.NAMES}
        X = ranking.matrix([x, dict(x, sharp_lapvar=0.501)])
        self.assertTrue(ranking.select(X, model)["abstain"])
        X = ranking.matrix([x, dict(x, sharp_lapvar=3.0)])
        sel = ranking.select(X, model)
        self.assertFalse(sel["abstain"])
        self.assertEqual(sel["best"], [1])
        self.assertIn("Laplace netliğinde", ranking.contrast_text(sel["contrib"], 1, 0))

    def test_missing_eye_feature_renormalizes(self):
        model = ranking.default_model()
        x = {n: 0.0 for n in ranking.NAMES}
        X = ranking.matrix([dict(x, eyes_open=np.nan), dict(x, eyes_open=np.nan, sharp_lapvar=1.0)])
        s, c = ranking.series_scores(X, model)
        self.assertTrue(np.all(c[:, ranking.NAMES.index("eyes_open")] == 0))
        self.assertGreater(s[1], s[0])


class EyeDecision(unittest.TestCase):
    def test_three_states(self):
        self.assertEqual(faces.eye_decision(0.30, 0.05, 0.1, 0.0)[0], "açık")
        self.assertEqual(faces.eye_decision(0.08, 0.80, 0.1, 0.0)[0], "kapalı")
        # ara değerler: eşiklerin tam ortası (sabit sayı, eşikler değişince sınıra denk gelebilir)
        ear_mid = (config.EAR_CLOSED + config.EAR_OPEN) / 2
        blink_mid = (config.BLINK_OPEN + config.BLINK_CLOSED) / 2
        self.assertEqual(faces.eye_decision(ear_mid, blink_mid, 0.1, 0.0)[0], "belirsiz")
        # Aşağı bakış: kapak inik ama iris aşağıda -> açık
        self.assertEqual(faces.eye_decision(0.12, 0.60, 0.7, 0.10)[0], "açık")
        self.assertEqual(faces.combine_eyes("açık", "kapalı"), "belirsiz")


class Pipeline(unittest.TestCase):
    def test_selects_sharp_frame(self):
        for s in range(3):
            v = variants(scene(s), s)
            names = ["gauss_bulanik", "net", "hareket_bulanik", "gurultulu_bulanik", "karanlik_gurultulu"]
            feats = [f for f, _ in compute_series([v[n] for n in names], use_faces=False)]
            sel = ranking.select(ranking.matrix(feats), ranking.default_model())
            self.assertEqual(names[sel["best"][0]], "net", f"sahne {s}")

    def test_mixed_resolution_series(self):
        """Seride farklı çözünürlükte kareler (ör. önizleme + özgün): hepsi ortak boyutta ölçülür,
        net kare hangi boyutta olursa olsun seçilir."""
        names = ["gauss_bulanik", "net", "hareket_bulanik", "gurultulu_bulanik", "karanlik_gurultulu"]
        for s in range(3):
            v = variants(scene(s), s)
            for small in ("net", "diğerleri"):
                imgs = []
                for n in names:
                    k = 0.45 if (n == "net") == (small == "net") else 1.0
                    imgs.append(cv2.resize(v[n], None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k != 1 else v[n])
                out = compute_series(imgs, use_faces=False)
                sides = {info["work_side"] for _, info in out}
                self.assertEqual(sides, {min(max(im.shape[:2]) for im in imgs)})
                sel = ranking.select(ranking.matrix([f for f, _ in out]), ranking.default_model())
                self.assertEqual(names[sel["best"][0]], "net", f"sahne {s}, küçük: {small}")

    def test_lazy_images_match_arrays(self):
        """Tembel okuma (process_folder) ile bellekteki dizilerle aynı seçim ve ölçüler; büyük kare sınırlanır."""
        import tempfile
        from bestframe.imageio import LazyImages, read_image
        from bestframe.pipeline import process_images
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            v = variants(scene(1), 1)
            paths = []
            for n in ("net", "gauss_bulanik", "gurultulu_bulanik"):
                p = d / f"{n}.png"
                p.write_bytes(cv2.imencode(".png", v[n])[1].tobytes())
                paths.append(p)
            lazy = process_images(paths, use_faces=False, cluster=False)[0]
            arr = process_images(paths, images=[read_image(p) for p in paths], use_faces=False, cluster=False)[0]
            self.assertEqual(lazy.best, arr.best)
            for a, b in zip(lazy.frames, arr.frames):
                self.assertAlmostEqual(a.feats["sharp_lapvar"], b.feats["sharp_lapvar"], places=9)
            big = d / "buyuk.png"
            big.write_bytes(cv2.imencode(".png", np.zeros((50, config.FULL_MAX_SIDE + 900, 3), np.uint8))[1].tobytes())
            li = LazyImages([big])
            self.assertEqual(max(li[0].shape[:2]), config.FULL_MAX_SIDE)
            self.assertEqual(max(li.work(0).shape[:2]), config.WORK_LONG_SIDE)
            self.assertEqual(li.subset([0]).shape(0), li.shape(0))


class Robustness(unittest.TestCase):
    """Uygulama girdisi: bozuk dosya atlanır, tek kare açıklanır, yükleme adları güvenli, rapor üzerine yazılmaz."""

    def test_folder_inputs(self):
        import tempfile
        from bestframe.pipeline import process_folder
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            with self.assertRaises(FileNotFoundError):
                process_folder(d)
            img = variants(scene(3), 3)["net"]
            (d / "tek.jpg").write_bytes(cv2.imencode(".jpg", img)[1].tobytes())
            (d / "bozuk.jpg").write_bytes(b"jpeg degil")
            (d / "not.txt").write_text("x")
            warn = []
            res = process_folder(d, warnings=warn, use_faces=False)
            self.assertEqual(len(res), 1)
            self.assertEqual(len(res[0].frames), 1)
            self.assertIn("tek kare", res[0].explanation[0])
            self.assertTrue(any("bozuk.jpg" in w for w in warn))
            (d / "kucuk.jpg").write_bytes(cv2.imencode(".jpg", cv2.resize(img, (320, 240)))[1].tobytes())
            warn = []
            process_folder(d, warnings=warn, use_faces=False)
            self.assertTrue(any("çözünürlüğü düşük" in w for w in warn))

    def test_safe_upload_names_and_free_path(self):
        import tempfile
        sys.path.insert(0, str(ROOT))
        from app import safe_name
        from select_best import free_path
        used = set()
        self.assertEqual(safe_name("..\\..\\x/ğüş kare.JPG", used), "ğüş kare.jpg")
        self.assertEqual(safe_name("ĞÜŞ KARE.jpg", used), "ĞÜŞ KARE_2.jpg")   # büyük/küçük harf çakışması
        self.assertEqual(safe_name("../<>.png", used), "__.png")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rapor.html"
            self.assertEqual(free_path(p), p)
            p.write_text("eski")
            self.assertEqual(free_path(p).name, "rapor_2.html")


class PortraitRule(unittest.TestCase):
    """Kişili seri: gözü açık ve kameraya bakan kare, netlikte biraz geride olsa da öne geçer."""

    def X(self, rows):
        base = {n: 0.0 for n in ranking.NAMES}
        return ranking.matrix([{**base, **r} for r in rows])

    def test_tiers_and_select(self):
        X = self.X([{"sharp_lapvar": 2.0, "eyes_open": 0.0},                       # net ama göz kapalı
                    {"sharp_lapvar": 1.0, "eyes_open": 1.0, "gaze_center": 0.9},   # göz açık, kameraya
                    {"sharp_lapvar": 1.5, "eyes_open": 1.0, "gaze_center": 0.1}])  # göz açık, yana
        t = ranking.face_tiers(X)
        self.assertEqual(t, [0, 2, 1])
        sel = ranking.select(X, ranking.default_model(), tiers=t)
        self.assertEqual(sel["order"], [1, 2, 0])
        self.assertTrue(sel["rule"])
        self.assertFalse(sel["abstain"])
        # göreli göz açıklığı: en açık gözün %80'inin altı kısık sayılır
        t2 = ranking.face_tiers(X, [math.nan, 0.15, 0.30])
        self.assertEqual(t2[1], 1)

    def test_no_faces(self):
        X = self.X([{"eyes_open": math.nan}, {"eyes_open": math.nan}])
        self.assertIsNone(ranking.face_tiers(X))

    def test_single_spurious_face_ignored(self):
        X = self.X([{"eyes_open": math.nan}, {"eyes_open": math.nan}, {"eyes_open": 1.0, "gaze_center": 1.0}])
        self.assertIsNone(ranking.face_tiers(X, n_faces=[0, 0, 1]))
        self.assertIsNotNone(ranking.face_tiers(X, n_faces=[1, 0, 1]))


class MouthRule(unittest.TestCase):
    """Ağız/ifade: poz düzeltmeli ölçüm ve kesin eleme."""

    @staticmethod
    def lms(tilt=0.0, open_=0.0, yaw_deg=0.0):
        """Sentetik 478 noktalı yüz: gözler arası 1 birim; isteğe göre ağız eğik/açık; baş yaw kadar dönük."""
        from types import SimpleNamespace
        P = {i: np.zeros(3) for i in range(478)}
        P[33], P[263] = np.array([-0.5, 0, 0]), np.array([0.5, 0, 0])           # göz dış köşeleri
        P[9], P[152] = np.array([0, -0.4, 0]), np.array([0, 1.2, 0])             # alın ortası, çene
        for k, i in enumerate((168, 6, 197, 195, 5, 4)):                          # burun sırtı
            P[i] = np.array([0, 0.1 * k, -0.2])
        P[61], P[291] = np.array([-0.3, 0.8 + tilt / 2, 0]), np.array([0.3, 0.8 - tilt / 2, 0])
        P[13], P[14] = np.array([0, 0.8 - open_ * 0.3, 0]), np.array([0, 0.8 + open_ * 0.3, 0])
        a = math.radians(yaw_deg)
        R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        out = []
        for i in range(478):
            q = R @ P[i]
            out.append(SimpleNamespace(x=0.5 + q[0] * 0.2, y=0.3 + q[1] * 0.2, z=q[2] * 0.2))
        return out

    def test_pose_corrected_tilt(self):
        flat = faces.mouth_metrics(self.lms(yaw_deg=40), 1000, 1000, {})
        self.assertLess(abs(flat["tilt"]), 0.01)              # dönük baş, düz ağız: yamuk sayılmaz
        bent = faces.mouth_metrics(self.lms(tilt=0.1, yaw_deg=40), 1000, 1000, {})
        self.assertAlmostEqual(abs(bent["tilt"]), 0.1, places=2)
        opened = faces.mouth_metrics(self.lms(open_=0.5), 1000, 1000, {})
        self.assertGreater(opened["open"], config.MOUTH_OPEN_MAX)

    def test_hard_elimination(self):
        from types import SimpleNamespace
        from bestframe.pipeline import eliminations

        def frame(tilt):
            f = faces.FaceResult(box=(0, 0, 100, 100), state="açık", reason="", evaluable=True)
            f.details["mouth"] = faces.mouth_metrics(self.lms(tilt=tilt), 1000, 1000, {})
            return SimpleNamespace(info={"faces": [f]})

        elim = eliminations([frame(0.0), frame(0.12)])
        self.assertEqual(elim, {1: "ağız yamuk"})
        self.assertEqual(eliminations([frame(0.12), frame(0.12)]), {})   # hepsi yamuksa kural işlemez
        X = PortraitRule.X(None, [{"sharp_lapvar": 1.0}, {"sharp_lapvar": 1.01}])
        sel = ranking.select(X, ranking.default_model(), excluded=[False, True])
        self.assertEqual(sel["best"], [0])
        self.assertFalse(sel["abstain"])


class PersonMatching(unittest.TestCase):
    """Kareler arası kişi eşleştirmesi: kamera kayması, eksik kişi, soldan sağa numaralandırma."""

    @staticmethod
    def face(x, y, w=60, ear=0.3):
        return faces.FaceResult(box=(x, y, w, w), state="açık", reason="", evaluable=True, ear=ear)

    def test_match_with_shift_and_missing(self):
        from bestframe import kisiler
        F = self.face
        frames = [[F(100, 100), F(300, 100), F(500, 100)],
                  [F(545, 110), F(145, 110)],                          # 40 px kayma; ortadaki kişi yok
                  [F(320, 95), F(120, 95), F(520, 95)]]                 # sıra karışık
        ids, n = kisiler.match_people(frames, [(800, 600)] * 3)
        self.assertEqual(n, 3)
        self.assertEqual(ids[0], [0, 1, 2])
        self.assertEqual(ids[1], [2, 0])
        self.assertEqual(ids[2], [1, 0, 2])
        self.assertEqual(kisiler.series_people(ids, n), [0, 1, 2])
        box = kisiler.expected_box(frames, ids, [(800, 600)] * 3, 1, (800, 600))
        self.assertLess(abs(box[0] - 310), 30)

    def test_relative_openness_per_person(self):
        from bestframe import kisiler
        F = self.face
        # kişi 0'ın gözleri doğal olarak dar (0,20), kişi 1'inki geniş (0,35); 2. karede kişi 1 kısık
        frames = [[F(100, 100, ear=0.20), F(300, 100, ear=0.35)],
                  [F(100, 100, ear=0.20), F(300, 100, ear=0.22)]]
        ids, _ = kisiler.match_people(frames, [(800, 600)] * 2)
        r = kisiler.relative_openness(frames, ids)
        self.assertAlmostEqual(r[0], 1.0)
        self.assertLess(r[1], config.EYE_REL_OPEN)

    def test_missing_person_drops_tier(self):
        X = PortraitRule.X(None, [{"eyes_open": 1.0, "gaze_center": 1.0}, {"eyes_open": 1.0, "gaze_center": 1.0}])
        self.assertEqual(ranking.face_tiers(X, missing=[0, 1]), [2, 0])


class ExposureRule(unittest.TestCase):
    """Pozlama kuralı: belirgin biçimde patlamış kare, netliği yüksek görünse de geriye düşer; göz önceliğini aşamaz."""

    def setUp(self):
        self.X = np.full((2, len(ranking.NAMES)), 0.1)
        self.X[1, ranking.NAMES.index("sharp_tenengrad")] = 5.0   # parlak kopya daha "net" ölçülür
        self.clip = ranking.NAMES.index("clip_high")

    def test_blown_frame_goes_behind(self):
        m = ranking.default_model()
        self.assertEqual(ranking.select(self.X, m)["best"], [1])
        self.X[1, self.clip] = 0.1 + config.CLIP_RULE + 0.05
        s = ranking.select(self.X, m)
        self.assertEqual((s["best"], s["exposure_rule"], s["abstain"]), ([0], True, False))

    def test_small_difference_and_eye_priority(self):
        m = ranking.default_model()
        self.X[1, self.clip] = 0.1 + config.CLIP_RULE - 0.05
        self.assertEqual(ranking.blown_out(self.X), [False, False])
        self.X[1, self.clip] = 0.6
        self.assertEqual(ranking.select(self.X, m, tiers=[0, 2])["best"], [1])
        self.assertEqual(ranking.select(self.X, m, excluded=[True, False])["best"], [1])

    def test_pipeline_explains(self):
        from bestframe import pipeline
        rng = np.random.default_rng(1)
        im = cv2.resize(rng.integers(60, 200, (30, 40, 3), np.uint8), (640, 480), interpolation=cv2.INTER_CUBIC)
        r = pipeline.process_images(["a.jpg", "b.jpg"], images=[im, cv2.convertScaleAbs(im, alpha=2.2)],
                                    cluster=False, use_faces=False)[0]
        self.assertEqual((r.best, r.exposure_rule), ([0], True))
        self.assertTrue(any("patlamış" in t for t in r.summary))


class DarkAndNoiseRules(unittest.TestCase):
    """Az pozlama ve gürültü kuralları: belirgin kusur geriye düşer, küçük fark ve göz önceliği korunur."""

    @staticmethod
    def base(lo=50, hi=200):
        g = cv2.resize(np.random.default_rng(1).integers(lo, hi, (30, 40, 3), np.uint8), (800, 600), interpolation=cv2.INTER_CUBIC)
        g[:200] = (g[:200] * 0.1 + 140).astype(np.uint8)      # düz bir bölge (gökyüzü gibi)
        cv2.randu(t := np.zeros((60, 80, 3), np.uint8), 0, 255)
        g[300:360, 300:380] = t                                # eşleşme noktaları
        for k in range(12):
            cv2.rectangle(g, (30 + 60 * k, 220 + 11 * k), (60 + 60 * k, 250 + 23 * k), (20 * k, 255 - 20 * k, 90), -1)
        return g

    def setUp(self):
        self.X = np.full((2, len(ranking.NAMES)), 0.1)
        self.X[1, ranking.NAMES.index("sharp_tenengrad")] = 5.0
        self.m = ranking.default_model()

    def test_dark_rule(self):
        d = {"dark": np.array([[0, 0], [1, 0]], bool), "noise": [0.5, 0.5], "sharp": [5, 5]}
        s = ranking.select(self.X, self.m, defects=d)
        self.assertEqual((s["best"], s["exposure_rule"], s["abstain"]), ([0], True, False))
        self.assertEqual(ranking.select(self.X, self.m, defects=d, tiers=[0, 2])["best"], [1])
        self.assertEqual(ranking.select(self.X, self.m, defects=d, excluded=[True, False])["best"], [1])

    def test_noise_levels(self):
        none = np.zeros((2, 2), bool)

        def sec(fark):
            return ranking.select(self.X, self.m, defects={"dark": none, "noise": [0.5, 0.5 + fark], "sharp": [5, 5]})
        self.assertEqual(sec(config.NOISE_ABSTAIN - 0.1)["best"], [1])
        s = sec(config.NOISE_ABSTAIN + 0.1)
        self.assertEqual((s["best"], s["noise_abstain"]), ([1, 0], True))
        s = sec(config.NOISE_RULE + 0.1)
        self.assertEqual((s["best"], s["noise_rule"], s["abstain"]), ([0], True, False))

    def test_clean_but_blurred_frame_is_not_promoted(self):
        d = {"dark": np.zeros((2, 2), bool), "noise": [0.5, 0.5 + config.NOISE_RULE + 1],
             "sharp": [5, 5 + 1.5 * config.NOISE_SHARP_DROP]}
        self.assertEqual(ranking.select(self.X, self.m, defects=d)["best"], [1])

    def test_measure(self):
        from bestframe import kusur
        from bestframe.imageio import add_gaussian_noise, gamma
        im = self.base()
        g = [gray(im), gray(gamma(im, 2.5)), gray(add_gaussian_noise(im, 12.0, 0))]
        m = kusur.measure(g)
        d = kusur.defects(m)
        self.assertTrue(d["dark"][1, 0] and not d["dark"][0, 1] and not d["dark"][2, 0] and not d["dark"][0, 2])
        self.assertGreater(m["noise"][2] - m["noise"][0], config.NOISE_RULE)
        # gürültü kaba ölçekli netliği yükseltmez, bulanıklık düşürür
        drop = config.NOISE_SHARP_DROP
        self.assertLess(abs(m["sharp"][2] - m["sharp"][0]), drop)
        self.assertGreater(m["sharp"][0] - kusur.measure([cv2.GaussianBlur(g[0], (0, 0), 3)])["sharp"][0], drop)
        # farklı kadraj karanlık sayılmaz: aynı sahnenin yalnızca koyu bölümü
        self.assertFalse(kusur.defects(kusur.measure([g[0], g[0][150:].copy()]))["dark"].any())

    def test_pipeline_explains(self):
        from bestframe import pipeline
        from bestframe.imageio import add_gaussian_noise, gamma
        im = self.base()
        r = pipeline.process_images(["a.jpg", "b.jpg"], images=[im, gamma(im, 2.5)], cluster=False, use_faces=False)[0]
        self.assertEqual((r.best, r.exposure_rule), ([0], True))
        self.assertTrue(any("karanlık" in t for t in r.summary))
        r = pipeline.process_images(["a.jpg", "b.jpg"], images=[im, add_gaussian_noise(im, 15.0, 0)], cluster=False, use_faces=False)[0]
        self.assertEqual((r.best, r.noise_rule), ([0], True))
        self.assertTrue(any("kumlanma" in t for t in r.summary))


class PreferenceFeatures(unittest.TestCase):
    """Tercih ölçütleri: yön, gürültü düzeltmesi, ağırlık işaretleri ve temel modelle uyumluluk."""

    @staticmethod
    def scene(seed=0):
        rng = np.random.default_rng(seed)
        im = cv2.resize(rng.integers(40, 215, (45, 60, 3), np.uint8), (800, 600), interpolation=cv2.INTER_CUBIC)
        for _ in range(60):
            x, y = int(rng.integers(0, 760)), int(rng.integers(0, 560))
            cv2.rectangle(im, (x, y), (x + 30, y + 24), [int(v) for v in rng.integers(0, 255, 3)], -1)
        return im

    @staticmethod
    def measure(im):
        from bestframe import features, quality, tercih
        st = features.analyze(im, use_faces=False)
        return tercih.measure_frame(st, None, quality.noise_sigma_immerkaer(st["gray"]))

    def test_blur_direction(self):
        a, b = self.measure(self.scene()), self.measure(cv2.GaussianBlur(self.scene(), (0, 0), 3))
        self.assertGreater(a["tenengrad_center"], b["tenengrad_center"])
        self.assertGreater(a["laplace_half"], b["laplace_half"])
        self.assertLess(a["reblur"], b["reblur"])

    def test_gray_is_less_colorful(self):
        im = self.scene()
        g = cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        self.assertGreater(self.measure(im)["colorfulness"], self.measure(g)["colorfulness"])

    def test_noise_contribution_removed(self):
        """Düz karede yalnız gürültü varken düzeltilmiş netlik, düzeltmesiz enerjinin çok altında kalır."""
        from bestframe import tercih
        flat = np.clip(128 + np.random.default_rng(0).normal(0, 8, (600, 800, 1)), 0, 255).astype(np.uint8).repeat(3, 2)
        f = self.measure(flat)
        self.assertLess(f["tenengrad_center"], 0.75 * np.log1p(64 * quality.SOBEL_NOISE_GAIN))
        self.assertLess(f["laplace_half"], 0.75 * np.log1p(64 * tercih.HALF_GAIN))

    def test_closeness(self):
        from bestframe import tercih
        im = self.scene()
        zoom = cv2.resize(im[75:525, 100:700], (800, 600), interpolation=cv2.INTER_CUBIC)
        z = tercih.closeness([{"gray": cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)} for i in (im, zoom)])
        self.assertAlmostEqual(z[1], np.log(4 / 3), delta=0.04)
        self.assertAlmostEqual(z[0], -z[1], places=6)

    def test_model_signs_and_compatibility(self):
        m, base = ranking.load_model(), ranking.load_model(config.WEIGHTS_FILE_BASE)
        self.assertEqual((m["features"], base["features"]), (ranking.ALL_NAMES, ranking.NAMES))
        for n, w in zip(m["features"], m["weights"]):
            self.assertGreaterEqual(w * ranking.LABELS[n][1], 0, n)
        X = np.random.default_rng(1).normal(size=(3, len(ranking.ALL_NAMES)))
        self.assertEqual(ranking.series_scores(X, base)[1].shape, (3, 10))
        X[0, ranking.ALL_NAMES.index("smile")] = np.nan      # eksik ölçüt katkısızdır, diğerleri değişmez
        self.assertEqual(ranking.series_scores(X, m)[1][0, ranking.ALL_NAMES.index("smile")], 0)

    def test_fit_signed_drops_contradicting(self):
        D = np.random.default_rng(0).normal(size=(400, 3))
        y = ranking.sigmoid(D @ np.array([1.0, -0.8, 0.5]))
        w = ranking.fit_signed(D, y, [1, 1, 1], l2=1.0)
        self.assertEqual(w[1], 0)
        self.assertTrue(w[0] > 0 and w[2] > 0)


class WebUi(unittest.TestCase):
    """Arayüz: yükleme -> arka plan işi -> sonuç -> işaretlenen karelerin ZIP olarak indirilmesi."""

    def test_upload_select_and_download(self):
        import io
        import tempfile
        import time
        import zipfile
        import app as web
        rng = np.random.default_rng(3)
        base = cv2.resize(rng.integers(0, 255, (30, 40, 3), np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)
        files = {n: cv2.imencode(".jpg", im)[1].tobytes()
                 for n, im in (("net.jpg", base), ("bulanık.jpg", cv2.GaussianBlur(base, (0, 0), 6)))}
        old = web.UPLOADS
        with tempfile.TemporaryDirectory() as d:
            web.UPLOADS = Path(d)
            try:
                c = web.app.test_client()
                self.assertEqual(c.get("/").status_code, 200)
                self.assertEqual(c.post("/basla", data={}).status_code, 400)
                r = c.post("/basla", data={"photos": [(io.BytesIO(b), n) for n, b in files.items()], "nocluster": "on"})
                job = r.get_json()["id"]
                for _ in range(300):
                    j = c.get(f"/durum/{job}").get_json()
                    if j["state"] != "running":
                        break
                    time.sleep(0.1)
                self.assertEqual(j["state"], "done", j.get("error"))
                self.assertNotIn("paths", j)
                self.assertIn("Önerilen fotoğraf: net.jpg", j["html"])
                self.assertIn("Önerilen fotoğraf: net.jpg", c.get(f"/rapor/{job}").get_data(as_text=True))
                z = c.get(f"/secilenler/{job}?k=0:0,0:1,0:0")
                with zipfile.ZipFile(io.BytesIO(z.data)) as zf:
                    self.assertEqual({n: zf.read(n) for n in zf.namelist()}, files)
                z.close()
                for bad in ("0:9", "-1:0", "a", ""):
                    self.assertEqual(c.get(f"/secilenler/{job}?k={bad}").status_code, 400)
                self.assertEqual(c.get("/secilenler/yok?k=0:0").status_code, 404)
            finally:
                web.UPLOADS = old


if __name__ == "__main__":
    unittest.main()
