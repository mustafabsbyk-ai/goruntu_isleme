"""Proje genelindeki yollar, eşikler ve varsayılan ağırlıklar."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
WEIGHTS_FILE = ROOT / "weights_tercih3.json"  # tercih ölçütleriyle genişletilmiş model (scripts/h7_tercih_modeli.py)
WEIGHTS_FILE_BASE = ROOT / "weights.json"     # ilk model: 10 ölçüt (scripts/h5_deney.py)

HAAR_FACE = MODELS / "haarcascade_frontalface_default.xml"
HAAR_PROFILE = MODELS / "haarcascade_profileface.xml"
HAAR_EYE = MODELS / "haarcascade_eye.xml"
HAAR_EYE_GLASSES = MODELS / "haarcascade_eye_tree_eyeglasses.xml"
MP_FACE_LANDMARKER = MODELS / "face_landmarker.task"

# Tüm ölçütler bu uzun kenar boyutuna küçültülmüş kare üzerinde hesaplanır. Bir sahnede daha küçük
# kare varsa (ör. paylaşım uygulamasının önizlemesi), sahnenin bütün kareleri en küçüğünün boyutunda
# ölçülür: netlik ve gürültü ölçüleri çözünürlüğe bağlıdır, farklı ölçekteki kareler adil karşılaştırılamaz.
WORK_LONG_SIDE = 1024
# Tam çözünürlüklü kare (yalnızca küçük yüz aramasında gerekir) bellekte en çok bu uzun kenarda tutulur
# ve gerektiğinde diskten yeniden okunur; 48–200 MP fotoğraflarda bellek taşmasını önler.
FULL_MAX_SIDE = 6000

# --- Kümeleme -----------------------------------------------------------
CLUSTER_METHOD = "v3"              # "v3": v2 + SIFT/RANSAC geometrik doğrulama;
                                   # "v2": 2×2 HSV + gri + Sobel yön histogramı; "v1": eski taban
CLUSTER_GEO_CANDIDATE = 0.65       # v3: geometrik doğrulama yalnızca v2 uzaklığı bunun altındaki çiftlerde
CLUSTER_GEO_BETA = 0.3             # v3: doğrulanan eşleşmeyle uzaklıktan düşülebilecek en büyük pay
CLUSTER_GEO_TAU = 40               # v3: bu kadar doğrulanmış eşleşmede pay tam uygulanır
CLUSTER_SIFT_SIDE = 480            # v3: SIFT bu uzun kenar boyutunda çalışır
CLUSTER_SIFT_N = 500               # v3: kare başına en çok anahtar nokta
CLUSTER_SIFT_RATIO = 0.75          # v3: Lowe oran testi
CLUSTER_RANSAC_PX = 6.0            # v3: RANSAC yeniden izdüşüm hatası sınırı (piksel)
CLUSTER_WORK_SIDE = 256            # tanımlayıcı bu uzun kenar boyutunda hesaplanır
CLUSTER_GRID_BINS = (16, 8)        # v2: 2×2 bölgenin her birinde H, S bölmeleri
CLUSTER_WEIGHTS = (0.53, 0.28, 0.19)  # v2: renk, gri, gradyan payları (Photo Triage geliştirme
                                   # serilerinin ayarlama yarısında lojistik regresyonla öğrenildi)
CLUSTER_TINY = 32                  # küçültülmüş gri görüntü boyutu
CLUSTER_HSV_BINS = (30, 32)        # v1: H, S bölmeleri
CLUSTER_W_HIST = 0.5               # v1: uzaklıkta histogram payı (kalan: gri fark)
CLUSTER_THRESHOLD = 0.52           # v3 sabit kesme uzaklığı: Photo Triage geliştirme serilerinde (40'lık
                                   # karışımlar) saflığı ≥ %93 tutan en büyük eşik. v2 için 0,54; v1 için 0,45.
CLUSTER_ADAPTIVE = True            # True: eşik kare sayısına göre uyarlanır (aşağıdaki kural), False: sabit eşik
CLUSTER_ADAPT_A = 0.633            # uyarlanır eşik t(N) = A − B · ln N (N: kümelenecek kare sayısı);
CLUSTER_ADAPT_B = 0.023            # geliştirme serilerinde K = 10…300 seri için %93 kuralıyla seçilen eşiklere uyduruldu
CLUSTER_ADAPT_RANGE = (0.48, 0.56)  # ölçülen aralığın (N ≈ 26–795) dışına taşınmaz

# --- Gürültü / netlik ---------------------------------------------------
NOISE_SIGMA_LOW = 1.5              # bunun altındaki gürültüde Gauss uygulanmaz
NOISE_GAUSS_K = 0.12               # Gauss sigma = K * gürültü sigma (0.5..2.5)

# --- Konu maskesi -------------------------------------------------------
MIN_LONG_SIDE_WARN = 640           # bunun altındaki karelerde düşük çözünürlük uyarısı verilir
SUBJECT_MASK_METHOD = "v2"         # "v2": yerel Laplace enerjisi + Otsu; "v1": Otsu eşikli Canny + kapama;
                                   # "v3": kontrast + kılavuzlu süzgeç + GrabCut. v3 CUHK'de IoU'yu 0,599'dan
                                   # 0,679'a çıkarır ama Photo Triage doğrulamasında tercih doğruluğunu
                                   # artırmadığı (−0,4 puan) ve ~17 kat yavaş olduğu için seçimde v2 kullanılır
                                   # (scripts/h5_maske_secimi.py).
SUBJECT_ENERGY_WIN = 0.02          # v2 enerji penceresi (kısa kenarın oranı); CUHK geliştirme yarısında
                                   # (çift sıralı 352 görüntü) 0,015–0,08 arasından seçildi
# v3 (kontrast normalizasyonu + kılavuzlu süzgeç + GrabCut); CUHK geliştirme yarısında seçildi
SUBJECT_V3_C = 100.0               # kontrast normalizasyonundaki sabit (gri düzey²)
SUBJECT_V3_GF_RADIUS = 0.05        # kılavuzlu süzgeç yarıçapı (kısa kenarın oranı)
SUBJECT_V3_GF_EPS = 1e-3
SUBJECT_V3_MARGIN = 0.20           # Otsu eşiğinden bu kadar uzak pikseller GrabCut'ta kesin etiketlenir
SUBJECT_V3_ITERS = 3
SUBJECT_V3_SCALE = 0.5             # GrabCut yarım çözünürlükte çalışır

# --- Pozlama ------------------------------------------------------------
CLIP_HIGH = 250                    # >= bu değer kırpılmış parlak piksel
CLIP_LOW = 5                       # <= bu değer ezilmiş karanlık piksel
CLIP_RULE = 0.20                   # kırpılmış parlak oran serinin en az kırpılan karesinden bu kadar fazlaysa kare
                                   # aynı göz düzeyindekilerin arkasına düşer. Eşik Photo Triage eğitim serilerinde
                                   # seçildi (scripts/h6_pozlama_kurali.py); None: kural kapalı
# Az pozlama ve gürültü kuralları (kusur.py; eşikler Photo Triage eğitim serilerinden, scripts/h8_kusur_kurali.py)
DARK_RULE_SHADOW = 1.0             # gölgelerde hizalı parlaklık farkı (durak); None: kural kapalı
DARK_RULE_ALL = 0.5                # ortak alanın tamamında hizalı fark (durak)
DARK_RULE_LEVEL = 0.25             # koyu tarafın ortanca parlaklığı (0-1) bunun altındaysa az pozlama sayılır
DARK_RULE_CLIP = 0.05              # aydınlık kare bundan fazla kırpılmışsa az pozlama kuralı uygulanmaz
NOISE_RULE = 3.0                   # düz bölge gürültü farkı: eğitim serilerinin %99'unda görülenden büyük; None: kapalı
NOISE_ABSTAIN = 1.3                # %95'inde görülenden büyük: gürültülü kare tek başına önerilmez, iki kare önerilir
NOISE_SHARP_DROP = 0.14            # temiz kare bundan fazla bulanıksa gürültü kuralı uygulanmaz (kaba ölçekli netliğin
                                   # eğitim serilerindeki sağlam ölçeği)
DARK_MEAN = 0.30                   # ortalama parlaklık (0-1) bunun altındaysa gama
GAMMA_TARGET_MEAN = 0.45

# --- Hareket bulanıklığı ------------------------------------------------
MOTION_ANISO = 0.35                # yapı tensörü anizotropi eşiği
MOTION_ANGLE_TOL = 25.0            # konu/arka plan yön benzerliği (derece)

# --- Yüz / göz ----------------------------------------------------------
SKIN_CR = (133, 173)
SKIN_CB = (77, 127)
SKIN_MIN_RATIO = 0.25              # Haar yüz kutusunda ten oranı alt sınırı
GAZE_OK = 0.5                      # bakış ölçütü bunun üstündeyse "kameraya bakıyor"
EYE_REL_OPEN = 0.8                 # göz açıklığı serinin en açık karesinin bu katının altındaysa "kısık"
PORTRAIT_RULE = True               # kişili seride gözü açık/kameraya bakan kare önceliği
FACE_MAIN_FRAC = 0.5               # karedeki en büyük yüzün bu katından küçük yüzler (arka plan) sayılmaz
# Ağız/ifade eleme kuralı (scripts/eval_agiz.py; sonuclar/hafta5/h7_agiz_dagilim.txt)
MOUTH_TILT_MAX = 0.065             # |dudak köşeleri dikey farkı| / göz arası; kontrollü çekim en yüksek 0,058, CEW p99,5 0,058
MOUTH_SHIFT_MAX = 0.45             # |köşelerin orta çizgiye uzaklık farkı| / ağız genişliği; düz ağızda en yüksek 0,41
MOUTH_OPEN_MAX = 0.14              # iç dudak aralığı / ağız genişliği (gülümsemeden); düz ağızda en yüksek 0,076; CEW 0,12-0,20 arası çoğunlukla aralık dudak
MOUTH_SMILE_EXEMPT = 0.3           # gülümseme katsayısı bunun üstündeyse açık ağız (dişli gülüş) elenmez
PERSON_MATCH_MAX = 1.0             # kareler arası kişi eşleştirmesi: yüz genişliği cinsinden en büyük kayma + boyut farkı
MOUTH_MAX_YAW = 50.0               # baş bundan çok dönükse uzak köşe görünmez: ağız ölçülmez, elenmez
FACE_HIRES = True                  # büyük fotoğrafta küçük yüzleri tam çözünürlükte ara
FACE_HIRES_DET_SIDE = 2048         # küçük yüz adayları bu boyutta Haar ile aranır
FACE_HIRES_CROP_SIDE = 768         # aday çevresindeki kırpıntı MediaPipe'a en çok bu boyutta verilir
MIN_FACE_WIDTH = 60                # px (çalışma boyutunda); altı -> belirsiz
MAX_YAW_DEG = 35.0                 # bunun üstünde baş dönük -> belirsiz
# Göz eşikleri CEW'de (2423 yüz) `eval_eyes.py cew --calibrate` ile seçildi; kontrollü çekim
# ayarda kullanılmadı. Önceki başlangıç değerleri: 0.16 / 0.23 / 0.55 / 0.35.
# BLINK_CLOSED, iki gözün ortalamasını kullanan hatalı taramada 0.45 çıkmıştı; göz başına
# değerlerle düzeltilmiş tarama 0.55 seçti.
EAR_CLOSED = 0.12
EAR_OPEN = 0.20
BLINK_CLOSED = 0.55                # MediaPipe eyeBlink katsayısı
BLINK_OPEN = 0.35
LOOK_DOWN = 0.45                   # eyeLookDown katsayısı -> aşağı bakış ipucu
IRIS_DOWN_NEUTRAL = -0.06          # karşıya bakışta iris merkezinin köşe çizgisine göre konumu (göz genişliği oranı)
IRIS_DOWN_OFFSET = 0.06            # nötre göre bu kadar aşağı iniş -> aşağı bakış
PROFILE_MIN_YAW = 20.0             # profil kaskadı ancak bu yaw üstünde 'baş dönük' kanıtı sayılır
EAR_DOWN_MIN = 0.09                # aşağı bakışta bile bu açıklık kalır; altı kapalı sayılır

# --- Karar --------------------------------------------------------------
ABSTAIN_PROB = 0.60                # P(1. > 2.) bunun altındaysa iki kare önerilir

# Ölçüt adı: (Türkçe etiket, varsayılan (eğitilmemiş) ağırlık, açıklama metnindeki biçim).
# İşaret: pozitif ağırlık "değer arttıkça kare daha iyi" demektir.
FEATURES = {
    "sharp_lapvar":   ("netlik (Laplace)", 1.00, "Laplace netliğinde"),
    "sharp_tenengrad": ("netlik (Sobel/Tenengrad)", 0.60, "Sobel netliğinde"),
    "motion_aniso":   ("hareket bulanıklığı", -0.40, "hareket bulanıklığında"),
    "noise_sigma":    ("gürültü", -0.35, "gürültüde"),
    "clip_high":      ("kırpılmış parlak bölge", -0.50, "parlak bölge kırpılmasında"),
    "crushed_dark":   ("kurtarılamaz karanlık", -0.30, "karanlık bölgelerde"),
    "exposure_dev":   ("pozlama sapması", -0.20, "pozlamada"),
    "composition":    ("kompozisyon", 0.25, "kompozisyonda"),
    "eyes_open":      ("göz durumu", 1.00, "göz durumunda"),
    "gaze_center":    ("bakış yönü", 0.35, "bakış yönünde"),
}
# Tercih ölçütleri (bestframe/tercih.py): (etiket, beklenen işaret, açıklama metnindeki biçim)
EXTRA_FEATURES = {
    "tenengrad_center": ("orta bölge netliği (Sobel)", 1.0, "orta bölge netliğinde"),
    "laplace_half": ("yarı ölçek netliği (Laplace)", 1.0, "yarı ölçek netliğinde"),
    "reblur":       ("yeniden bulanıklaştırma oranı", -1.0, "yeniden bulanıklaştırma ölçütünde"),
    "entropy":      ("histogram entropisi", 1.0, "ton zenginliğinde"),
    "colorfulness": ("renklilik", 1.0, "renklilikte"),
    "line_clutter": ("çizgi yoğunluğu (Hough)", -1.0, "çizgi yoğunluğunda"),
    "subject_low":  ("konunun dikey konumu", 1.0, "konunun dikey konumunda"),
    "closeness":    ("yakınlık (ORB ölçeği)", 1.0, "yakınlıkta"),
    "face_count":   ("görünen yüz sayısı", 1.0, "görünen yüz sayısında"),
    "smile":        ("gülümseme", 1.0, "gülümsemede"),
    "blink":        ("göz kırpma katsayısı", -1.0, "göz kırpma katsayısında"),
}
FEATURE_GROUPS = {
    "netlik": ["sharp_lapvar", "sharp_tenengrad"],
    "hareket": ["motion_aniso"],
    "gürültü": ["noise_sigma"],
    "pozlama": ["clip_high", "crushed_dark", "exposure_dev"],
    "kompozisyon": ["composition"],
    "göz": ["eyes_open", "gaze_center"],
}
