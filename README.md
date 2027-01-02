# Fotoğraf Serilerinde Açıklanabilir ve Güven Duyarlı En İyi Kare Seçimi

YZM209 Sayısal Görüntü İşleme dersinin proje kodu. Derin ağ eğitimi kullanmaz. Her ölçüt dersteki
bir işleme karşılık gelir ve her seçim ölçüt bazında gerekçesiyle verilir.

## Hızlı başlangıç (Windows)

**`baslat.bat` dosyasına çift tıklayın.** Betik sırasıyla şunları yapar:

1. Gerekli paketler sistem Python'unda varsa onu kullanır.
2. Yoksa proje klasöründe `.venv` sanal ortamını kurar. İlk seferde internet gerekir ve birkaç dakika sürer.
3. `scripts/kontrol.py` ile kurulumu denetler.
4. Arayüzü açar: http://127.0.0.1:5000

Arayüzde fotoğrafları seçip **Yükle ve seç** düğmesine basın ya da bir klasör yolu girin. Her sahne
için önerilen fotoğraf ve nedeni herkesin anlayacağı dille yazılır ("daha net", "gözler kapalı",
"kameraya bakılmıyor"). Ölçüt katkı çubukları ve puan farkları her fotoğrafın altındaki **Teknik
ayrıntılar** bölmesindedir; komut satırında `--teknik` ile görülür.

**Kişili seriler:** Fotoğraflarda yüz varsa önce gözlere bakılır. Gözleri açık ve kameraya bakan kare,
netlikte biraz geride olsa da öne geçer. Gözü kapalı, kısık ya da başı dönük kareler geride kalır.
Boydan çekimlerde küçük yüzler tam çözünürlükte bulunup kırpılarak incelenir. Arka plandaki küçük yüzler
(kalabalık) karara katılmaz. Ölçüm: `python scripts/eval_kisi_secimi.py --images cekim --labels ..\etiketler_v2.csv --out <txt>`.

**Birden fazla kişi:** Yüzler kareler arasında konum ve boyutlarına göre eşleştirilir (`bestframe/kisiler.py`).
Kameranın küçük kayması düzeltilir; derin öğrenmeli yüz tanıma kullanılmaz. Bir kare ancak asıl kişilerin hepsinin
gözü açıksa üst sıraya çıkar. Karelerin en az yarısında görülen bir kişi bir karede yoksa, beklenen konumunda
yeniden aranır. Yine bulunamazsa o kare geride kalır ve açıklamada "1 kişinin yüzü bulunamadı" yazar. Kısık göz
kontrolü kişi başına yapılır: her kişinin göz açıklığı kendi en açık karesiyle karşılaştırılır. Teknik ayrıntılarda
yüzler "kişi 1, 2, …" (soldan sağa) olarak gösterilir.

**Ağız/ifade kesin elemesi:** Bu bir ceza puanı değil, kesin bir kuraldır. Sahnede ağzı düzgün en az bir kare varsa,
ağzı yamuk ya da konuşurken yarı açık yakalanmış kare aday olmaz ve kartında fotoğrafın üstü çizilir.
Ölçümler MediaPipe yüz noktalarından, yüzün kendi 3B ekseninde yapılır (x: göz köşesinden göz köşesine,
y: çeneden alına). Bu sayede başın yana dönük olması asimetriyi yapay olarak büyütmez.
- dikey fark: dudak köşelerinin göz çizgisine göre yükseklik farkı / gözler arası > 0,065
- yana kayma: köşelerin burun sırtına uzaklık farkı / ağız genişliği > 0,45
- açık ağız: iç dudak aralığı / ağız genişliği > 0,14, gülümseme yoksa (dişli gülüş elenmez)

Baş 50°'den fazla dönükse uzak dudak köşesi görünmediği için ağız ölçülmez. Eşikler, ağzı düz kontrollü
çekimin (147 kare) ve CEW'nin (2.403 yüz) dağılımından seçildi: `sonuclar/hafta5/h7_agiz_dagilim.txt`.
Sahnenin en az yarısında yüz varken bir karede yüz bulunamazsa, yüz önce diğer karelerdeki konumunda kırpılıp
büyütülerek, sonra pencereli taramayla yeniden aranır. Yine bulunamazsa o kare önerilmez.

| İstek | Komut |
|---|---|
| kurulum denetimi (paketler, modeller, ağırlıklar, uçtan uca deneme, testler) | `python scripts/kontrol.py --testler` |
| web arayüzü | `python app.py --tarayici` |
| telefondan çekip yükleme (aynı Wi-Fi) | `python app.py --ag` → ekranda yazan `http://192.168.x.x:5000` adresi telefonda açılır |
| komut satırı | `python select_best.py C:\Fotograflar\seri` (HTML rapor klasöre yazılır; var olan raporun üzerine yazılmaz, `_2` eklenir) |
| JSON çıktı, tek seri | `python select_best.py C:\Fotograflar\seri --json sonuc.json --no-cluster` |
| gösterim klasörü hazırlama | `python scripts/demo_hazirla.py ornek_demo` (sentetik; `--phototriage <test_imgs> --seri 4` ile gerçek seriler) |
| birim testleri | `python -m unittest discover -s tests -v` |

### Elle kurulum

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install pillow-heif        # isteğe bağlı: iPhone HEIC fotoğrafları
python scripts/kontrol.py
```

Python 3.12 ya da üzeri gerekir; `requirements.txt` raporda kullanılan paket sürümlerini sabitler. Proje Python 3.14.7, numpy 2.5.4, opencv-python 5.0.0, mediapipe 1.1.1 ve
Flask 3.1.3 ile denenmiştir. `models/` klasöründe Haar kaskadları (OpenCV deposundan) ve MediaPipe
`face_landmarker.task` hazırdır; internet bağlantısı yalnızca paket kurulumunda gerekir.

### Sorun giderme

* **MediaPipe kurulamıyor** (çok yeni ya da çok eski Python): Sistem yine çalışır. Göz ve bakış
  ölçütleri kapatılır, kalan ağırlıklar yeniden normalleştirilir ve raporda bir uyarı gösterilir.
* **iPhone fotoğrafları (.heic)**: `pip install pillow-heif` kurun ya da telefonda *Ayarlar → Kamera →
  Biçimler → En Uyumlu* seçeneğini kullanın.
* **Bozuk ya da görüntü olmayan dosya**: Atlanır ve raporda listelenir. Çalışma durmaz.
* **Telefon arayüzü açamıyor**: Bilgisayar ve telefon aynı Wi-Fi ağında olmalıdır. Windows güvenlik
  duvarı sorduğunda *Özel ağ* için izin verin. Okul ağları cihazlar arası erişimi engelleyebilir; bu
  durumda fotoğrafları kabloyla ya da bulut üzerinden bilgisayara aktarıp yükleyin. Ağdan gelen
  isteklerde güvenlik için klasör yolu kutusu kapalıdır.
* **Fotoğraf boyutu (piksel)**: Her boyut kabul edilir; 32 px ile 9000 px arası, gri tonlu, 16 bitlik ve
  saydam PNG, panorama oranı denendi. Ölçütler en çok 1024 px uzun kenarda hesaplanır. Bir sahnede farklı
  çözünürlükte kareler varsa (ör. WhatsApp önizlemesi ile özgün fotoğraf), sahnenin bütün kareleri en
  küçüğünün boyutunda ölçülür. Netlik ve gürültü ölçüleri çözünürlüğe bağlı olduğu için aksi hâlde büyük kare
  haksız öne geçer. Bu durum sonuçta sade dille belirtilir. Büyük fotoğraflar (48–200 MP) belleğe hep birlikte
  alınmaz; tam çözünürlük yalnızca küçük yüz aramasında, en çok 6000 px'e indirilerek kullanılır. 640 px'in
  altındaki karelerde yüz ve göz ölçütleri güvenilir değildir; uyarı verilir.
* **Hız**: Sahnelere ayırma dahil kare başına yaklaşık 1,1 s, tam çözünürlüklü telefon fotoğraflarında yaklaşık 1,5 s sürer (`sonuclar/hafta10/h10_sure.txt`); grafik işlemci gerekmez.

## Kodun yapısı

| Dosya | İçerik | Ders konusu |
|---|---|---|
| `bestframe/imageio.py` | okuma, ölçekleme, gri/HSV/YCbCr, ten maskesi, gama | renk uzayları, yoğunluk dönüşümleri |
| `bestframe/clustering.py` | v3: v2 uzaklığı + SIFT/RANSAC geometrik doğrulama (aday çiftlerde, karelerin sırasından bağımsız); v2: medyan filtre + 2×2 bölgeli HSV histogramı (Bhattacharyya) + küçültülmüş gri fark + Sobel gradyan yönü histogramı; ortalama bağlantılı kümeleme; kesme eşiği kare sayısına göre uyarlanır, t(N) = a − b·ln N; saflık (v1: eski taban) | renk uzayları, histogram, filtreleme, kenar bulma, anahtar nokta eşleme |
| `bestframe/quality.py` | Immerkær gürültü maskesi, medyan artığı, gürültü varyansı çıkarılmış Laplace varyansı ve Tenengrad (σ̂²·‖L‖²), yapı tensörüyle hareket bulanıklığı yönü ve kaynağı, kırpılmış/kurtarılamaz pozlama, konu maskesi (v3: kontrasta göre normalleştirilmiş netlik + kılavuzlu süzgeç + GrabCut; v2: yerel Laplace enerjisi + Otsu + delik doldurma; v1: Otsu–Canny), kompozisyon | konvolüsyon, kenar bulma, eşikleme, morfoloji |
| `bestframe/faces.py` | Haar önden/profil yüz + göz, YCbCr süzgeci; MediaPipe EAR, göz kırpma katsayısı, iris konumu, yaw → **açık / kapalı / belirsiz** | Haar, MediaPipe |
| `bestframe/features.py` | kare başına ölçütler; seri içinde ortak ölçüm bölgesi | — |
| `bestframe/ranking.py` | seri içi göreli z değerleri, Bradley–Terry (Newton, L2), eksik ölçütte ağırlıkların yeniden normalleştirilmesi, çekimser karar, karşıtlıklı açıklama | — |
| `bestframe/pipeline.py`, `report.py` | klasör → seriler → seçim → HTML/JSON | — |
| `bestframe/gorunum.py` | arayüz ve HTML raporun ortak görünümü (açık/koyu tema, yan yana karşılaştırma); dış kaynak kullanmaz | — |
| `app.py` | yerel web arayüzü: yükleme, ilerleme, sonuç, işaretlenen fotoğrafların ZIP olarak indirilmesi | — |
| `bestframe/datasets.py` | Photo Triage, CERTH, CUHK, CEW, kontrollü çekim yükleyicileri | — |

## Hedeflerle eşleşen deney betikleri

| Hedef | Komut |
|---|---|
| H2 kümeleme saflığı ≥ %90 | sabit eşik seçimi: `python scripts/eval_clustering.py --images <PT>/test_imgs --series 40 --trials 20 --sweep --target 0.93 --grid 0.40 0.70 0.01`; uyarlanır eşik kuralı: `... --images <PT>/test_imgs --fit-adaptive 10 20 40 70 100 150 200 300 --trials 20 --target 0.93 --grid 0.40 0.60 0.01`; sınama: `... --images <sınama klasörü> --series 100 --trials 20 --thresholds 0.52 --adaptive` (v3; `--method v2 --thresholds 0.54`, `--method v1 --thresholds 0.45 0.50`) |
| H3 CERTH net/bulanık ≥ %80 (+ gürültü) | `python scripts/eval_certh.py --root <CERTH> --noise 0 5 10 20` |
| H3 CUHK maske IoU/F1 | `python scripts/eval_cuhk.py --root <CUHK> --save-examples ornekler` (`--noise 10` ile gürültülü); v3 parametre taraması (yalnızca geliştirme yarısı): `scripts/iou_kesif/kesif1.py`–`kesif3.py` |
| H3 hareket bulanıklığı, pozlama | `python scripts/eval_quality.py motion --certh <CERTH> --cuhk <CUHK>`; `... exposure --certh <CERTH>` |
| H3 tek ölçütlerin insan tercihiyle uyumu | `python scripts/eval_single_criteria.py --cache cache/trainval_995.csv --pairs <PT>/train_pairlist.txt <PT>/val_pairlist.txt` |
| H4 kontrollü çekim, 7 poz | `python scripts/eval_eyes.py controlled --images <cekim> --labels ..\etiketler.csv` |
| H4 CEW (+eşik taraması) | `python scripts/eval_eyes.py cew --root <CEW> --calibrate` |
| ölçüt önbelleği | `python scripts/triage_features.py --images <PT>/train_val/train_val_imgs --out cache/pt_kume1_995.csv --workers 4`; aynı komut `train_val_sinama2` → `cache/pt_sinama2_800.csv` ve `train_val_sinama3` → `cache/pt_sinama3_800.csv` için |
| H5 eğitim/doğrulama/sınama bölmesi | `python scripts/h5_bolme.py --root <PT> --out sonuclar/hafta4/h5_bolme.csv --caches cache/pt_kume1_995.csv cache/pt_sinama2_800.csv cache/pt_sinama3_800.csv` (eğitim 995, doğrulama 800, sınama 800 seri; sınama yalnızca bir kez ölçülür) |
| önbellek karşılaştırması | `python scripts/onbellek_karsilastir.py cache/trainval_995.csv cache/pt_kume1_995.csv` |
| H5 L2 ve çekimser eşik seçimi (doğrulama) | `python scripts/h5_deney.py secim` |
| H5–H6 sınama (bir kez): baz yöntemler, risk–kapsam, ablasyon, gece serileri, hata analizi | `python scripts/h5_deney.py sinama --l2 3 --abstain 0.515 --weights weights.json --plot <png>` |
| H6 dayanıklılık | sınama-3 önbelleğini `--perturb noise10`, `gamma0.7`, `gamma1.5` ile üretip `python scripts/h5_deney.py dayaniklilik --weights weights.json --perturbed <üç önbellek>` |
| H6 tam hat (kural katmanı + BT) ve sıkıştırma/küçültme dayanıklılığı (yalnızca doğrulama serileri) | `python scripts/h6_tam_sistem.py hesapla --workers 7`, ardından `... ozet --out sonuclar/hafta6/h6_tam_sistem_pozlama_kurali.txt` |
| telefon fotoğraflarında denetim (kontrollü çekim) | `python scripts/h6_telefon.py --images cekim --labels ../etiketler_v2.csv --out sonuclar/hafta6/h6_telefon_pozlama_kurali.txt` |
| H7 tercih ölçütleri: ölçüm, seçim, ağırlıklar | `python scripts/h7_tercih_olc.py --images <klasör> --out cache/tercih3_<bölüm>.csv`, `python scripts/h7_tercih_modeli.py secim --out <txt>`, `... yaz --l2 100 --abstain 0.52` |
| H7 genişletilmiş modelin grup ablasyonu (eğitim → doğrulama) | `python scripts/h7_ablasyon.py --out <txt>` (sonuç `sonuclar/hafta7/h7_ablasyon.txt`) |
| H7 ham ve düzeltilmiş netlik (doğrulama; Tablo 26 ile 27 arasındaki fark) | `python scripts/h7_netlik_farki.py --out <txt>` (sonuç `sonuclar/hafta7/h7_netlik_farki.txt`) |
| H7 ikinci sınama: kullanılmamış 800 seri, bir kez (sonuç `sonuclar/hafta7/h7_bagimsiz.txt`) | `python scripts/h7_bagimsiz.py sec`, `indir`, `hesapla`, `ozet --out <txt>`; denetim: `python scripts/h7_bagimsiz_denetim.py` |
| H9 üçüncü sınama: kalan 1.360 serinin tamamı, bir kez (sonuç `sonuclar/hafta9/h9_ucuncu_sinama.txt`) | `python scripts/h9_ucuncu_sinama.py sec`, `indir`, `hesapla`, `ozet --out <txt>`; denetim ve birleşik sonuç: `python scripts/h9_birlesik.py --caches cache/h7_bagimsiz.csv cache/h9_ucuncu.csv --out <txt>` |
| H7 tam sistem ve dayanıklılık (yalnızca doğrulama) | `python scripts/h7_tam_sistem.py hesapla`, ardından `... ozet --out <txt>` |
| H8 az pozlama ve gürültü kuralları: eşikler (eğitim), etki (doğrulama) | `python scripts/h8_kusur_kurali.py hesapla`, ardından `... ozet --out <txt>`; telefon: `python scripts/h6_telefon.py --images cekim --labels ../etiketler_v2.csv --out <txt>` |
| H10 seri düzeyinde başarım: Top-1 ve Top-2 (yalnızca doğrulama; Tablo 18) | `python scripts/h10_seri_duzeyi_v2.py --out <txt>` (sonuç `sonuclar/hafta10/h10_seri_duzeyi_v2.txt`) |
| H10 tercih olasılığının kalibrasyonu (yalnızca doğrulama) | `python scripts/h10_kalibrasyon.py --out <txt>` (sonuç `sonuclar/hafta10/h10_kalibrasyon.txt`) |
| H10 uçtan uca işlem süresi (Tablo 19) | `python scripts/h10_sure.py --telefon cekim --out <txt>` (sonuç `sonuclar/hafta10/h10_sure.txt`; `--telefon` isteğe bağlıdır) |
| H11 SnapGrade ve bppicker ile karşılaştırma (yalnızca doğrulama; rapor Bölüm 5.4.8) | `python scripts/h11_rakip_kiyas.py --out <txt>` (sonuç `sonuclar/hafta11/h11_rakip_kiyas.txt`); puanların üretilmesi: `scripts/h11_rakip_olc.py` (yazılımların kaynak kodu depoda yoktur) |
| H12 kuralların tek tek etkisi, güçlü netlik modeli, eşit ikinci öneri bütçesi (yalnızca doğrulama; rapor Bölüm 5.4.6, Tablo 28 ve 29) | `python scripts/h12_kural_butce.py --out <txt>` (sonuç `sonuclar/hafta12/h12_kural_butce.txt`) |
| H12 bölümler arası benzerlik (rapor Bölüm 6.2) | etkisi, eğitim ve doğrulama serilerinde: `python scripts/h12_album_etkisi.py --out <txt>`; benzer karelerin aranması: `python scripts/h12_benzer_seri.py --out <txt>` (sonuçlar `sonuclar/hafta12/`) |
| H13 üç ve daha çok kareli 832 sınama serisinde en iyi karenin bulunması (plan önceden yazıldı, bir kez ölçüldü; rapor Bölüm 5.4.6 ve 5.4.8, Tablo 20 ve 30) | `python scripts/h13_seri_sinama.py hazirla`, ardından `python scripts/h13_seri_sinama.py olc --out <txt>` (plan `sonuclar/hafta13/h13_plan.txt`, sonuç `sonuclar/hafta13/h13_seri_sinama.txt`); SnapGrade ve bppicker puanları: `scripts/h13_rakip_olc.py` |
| H14 modelin gerekçesi ile katılımcı yorumlarının örtüşmesi (plan önceden yazıldı; yalnızca doğrulama; Tablo 22) | `python scripts/h14_gerekce.py --egitim <eğitim yorumları> --yorum <doğrulama yorumları> --out <txt>` |
| H15 WhatsApp benzeri sıkıştırma (plan önceden yazıldı; yalnızca doğrulama ve kontrollü çekim) | `python scripts/h15_whatsapp.py --images cekim --labels ../etiketler_v2.csv --out <txt>` |
| H16 yazılımlara farkın ölçüt ve öğrenme payları (plan önceden yazıldı; Tablo 21) | `python scripts/h16_ogrenme_payi.py --out <txt>` (sonuç `sonuclar/hafta16/h16_ogrenme_payi.txt`) |
| H17 dört hazır derin model, 832 sınama serisi (plan önceden yazıldı, bir kez ölçüldü; Tablo 20 ve 30) | `python scripts/h17_derin_kiyas.py olc --out <txt>`; puanlar ayrı bir Python 3.12 ortamında pyiqa 0.2.0 ile üretilir: `h17_derin_kiyas.py puan --veri <Photo Triage klasörü> --model topiq_nr` (sonuç `sonuclar/hafta16/h17_derin_kiyas.txt`) |
| H18 Top-1 karşılaştırmalarına Holm düzeltmesi (sonradan eklendi, yeni ölçüm yapmaz; rapor Bölüm 5.4.8) | `python scripts/h18_holm.py olc --out <txt>` (sonuç `sonuclar/hafta16/h18_holm.txt`; önerilen modelin kare puanları `h18_onerilen_model.csv`, seri başına isabet `h18_isabet.csv`) |
| pozlama kuralının eşiği (eğitimde seçim, doğrulamada denetim) | `python scripts/h6_pozlama_kurali.py --out sonuclar/hafta6/h6_pozlama_kurali.txt` |
| seçimde maske v2 mi v3 mü (doğrulama) | v3 önbellekleri `--mask-method v3` ile üretilir; `python scripts/h5_maske_secimi.py` |
| eski tek bölmeli betik (ilk denemeler; raporlanan sonuçlar `h5_deney.py` ile alındı) | `python scripts/eval_triage.py train/ablation/coverage/robustness/night ...` |

`h5_deney.py sinama --weights weights.json` eğitilmiş ağırlıkları ve doğrulamada seçilen çekimser eşiği
yazar (dosya varsa üzerine yazmaz); bu dosya on ölçütlü ilk modeldir ve karşılaştırma için saklanır. Seçici ve
arayüz, genişletilmiş modelin ağırlıklarını içeren `weights_tercih3.json` dosyasını kullanır
(`python scripts/h7_tercih_modeli.py yaz --l2 100 --abstain 0.52`). Dosya yoksa
`config.py` içindeki varsayılan ağırlıklar devreye girer. Deney çıktılarının dökümü:
`sonuclar/hafta5/BENIOKU.txt` ve `sonuclar/hafta6/BENIOKU.txt`.

## Verilerle ilgili doğrulanması gerekenler

* **Photo Triage çift listesi:** Varsayılan sütun sırası `seri kareA kareB oranA sıraA sıraB`.
  `train` komutu tercih oranıyla sıra sütunlarının uyumunu yazdırır. Bu oran düşük çıkarsa
  `--pref-of b` ya da `--cols` ile düzeltin. Görüntü adları `000123-02.JPG` biçiminde varsayılır.
* **CUHK gt renk kutbu:** Beyaz bölge bulanıktır (görsel olarak doğrulandı). `out_of_focus0508` ve `0509` görüntülerinin
  etiketi terstir (bkz. `sonuclar/hafta3/cuhk_ters_etiket.txt`); sonuçlar bu görüntüler dahil verilir.
* **Photo Triage test bölümü** insan tercihi içermez (etiketler kapanan karşılaştırma sitesindeydi). Tercih
  deneyleri yalnızca etiketli eğitim/doğrulama serileriyle yapılır.
* **CERTH değerlendirme etiketleri** `.xlsx` biçimindeyse `pip install openpyxl` gerekir.
* **Göz eşikleri** (`EAR_*`, `BLINK_*`, `IRIS_DOWN_*`) başlangıç değerleridir. CEW/kontrollü çekimde
  `--calibrate` ile tarayıp `config.py`'ye işleyin. Karşıya bakışta iris konumunun nötr değeri
  (`IRIS_DOWN_NEUTRAL ≈ −0,06`) örnek yüzlerden ölçüldü.

## Gizlilik

Kontrollü çekim fotoğrafları KVKK gereği depoya eklenmez ve gösterimde kullanılmaz (`.gitignore`).
Betikler yalnızca yerel klasörlerden okur ve ağa bir şey göndermez. Arayüze yüklenen fotoğraflar
`yuklemeler/` altında kalır (depoya eklenmez); gösterimden sonra elle silinebilir.

## Lisans

Proje kodu MIT lisanslıdır (`LICENSE`). `models/` klasöründeki Haar kaskadları ve MediaPipe modeli ile
`bestframe/fontlar/` klasöründeki yazı tipleri kendi lisanslarına tabidir.
