# Sayıların kaynakları

Tablo numaraları "(teslim 24)" raporuna göredir. Rapora sonradan giren her sayının kaynağı. Yollar proje klasörüne göredir.
Ağırlık dosyası `weights_tercih3.json`, çalışmanın başında (SHA-256, satır sonu LF):
`71faf586e2914c60fc161800d9b7449251ea040fdbc35fb846a8ae4016cdeb74`

## Faz 1 (deneysiz düzeltmeler)

| Rapordaki yer | Sayı | Kaynak |
|---|---|---|
| 5.2, eğitilmemiş ağırlıklarla fark | tüm çiftlerde +2,5 [−0,2; +5,2]; ≥ %70 çiftlerde +4,8 [+1,1; +8,5] | `sonuclar/hafta7/h7_bagimsiz_denetim.txt` |
| Tablo 16, genişletilmiş model (kuralsız) | 84/0/0; 10/8/24; 2/2/17; 3/3/15; 17/3/1 | `sonuclar/hafta8/h8_telefon_son.txt`, "yalnız BT" (düzeyler toplandı) |
| 5.4.4, bulanıklık | kuralsız 84/84, prototip 78/84 | aynı dosya |
| 5.2, H4 | 64 fotoğrafta sabit bölge; 86/101 = %85,1 | `sonuclar/hafta4/h4_kontrollu_kirpilmis_son.txt` |
| 5.2, H4, kırpmasız ilk ölçüm | %72,6; belirsiz %41,0 | `sonuclar/hafta4/h4_kontrollu_cekim.txt` |
| 5.2, H4, her zaman "açık" | 81/101 = %80,2 | `h4_kontrollu_kirpilmis_son.txt`: karar verilen açık göz 21+18+21+21 |
| 5.2, H4, gözlük | gözlüksüz 75/87 = %86,2; gözlüklü 11/14 = %78,6 | fotoğraf bazındaki ham ölçüm (KVKK gereği depoda yok) |
| Tablo 23 ve 6.2, H2 | 7 seri tek sahnede; 21/147 = %14,3 | `sonuclar/hafta10/h10_sure.txt`, telefon satırı; oran hesaplandı |
| 5.1, etkin ölçüt sayısı | 14 (yalnızca eğitim), 16 (teslim edilen) | `sonuclar/hafta7/h7_tercih_secim_son.txt`, `weights_tercih3.json` |
| 6.2, gürültü kuralı | fark > 3: eğitimde 4, doğrulamada 12 çift | `sonuclar/hafta8/h8_kusur_kurali_son.txt` |
| 6.1, çekimser karar | olasılık 0,520–0,547: uyum %55,2 | `sonuclar/hafta10/h10_kalibrasyon.txt` |
| 1.3, kümeleme eşiği | 100 seride %90,2 → %93,5; 40 seride %95,5 → %94,5 | `sonuclar/calisma5/sinama3_v3_K100.txt`, `sinama3_v3_K40.txt` |
| 1.3, kuralların bedeli | 832 seride Top-1 −2,6 puan | `sonuclar/hafta13/h13_seri_sinama.txt` |
| 6.1, literatür farkı | 4,4 ile 11,5 puan | 74,7 − 70,3 ve 74,7 − 63,2 |
| Tablo 31, eşikler | bütün değerler | `bestframe/config.py`, `bestframe/faces.py` (`eye_decision`, `mouth_status`) |
| Tablo 31 notu, ağız | 0,058 ve 0,414 | `sonuclar/hafta5/h7_agiz_dagilim.txt` |

## Kaynakça denetimi

| Kaynak | Nasıl doğrulandı |
|---|---|
| US 10,671,895 B2 | Google Patents sayfası açıldı: başlık, buluşçular, tarih, özet |
| US 8,416,312 B2 | Google Patents sayfası açıldı; kişiye göre eşik metinde geçiyor ("sets a threshold of blink determination for each person") |
| 10.1109/TMM.2024.3382469 | Crossref kaydı ile Semantic Scholar ve OpenAlex'teki özet okundu; yayıncı sayfası otomatik erişime yanıt vermedi |
| arXiv 2203.09736 | PDF metni tarandı; çiftler için uyum eşiği belirtilmiyor (%74,7) |

## Faz 2 (gerekçe örtüşmesi)

Plan, sözlük ve betik ölçümden önce kaydedildi: `e7dc1e9`. Ölçüm bir kez yapıldı.

| Sayı | Kaynak |
|---|---|
| örtüşme %26,5; karıştırılmış yorumlar %19,4, fark +7,1 [+5,3; +8,8]; her zaman "kadraj" %25,1, fark +1,5 [−1,3; +4,3] | `sonuclar/hafta14/h14_gerekce.txt`, BİRİNCİL |
| modelin yanıldığı çiftler: %16,2; karıştırılmış %17,2, fark −0,8 [−2,7; +1,1] | aynı dosya, ikincil |
| grup dağılımları ve gruba girmeyen yorumlar | aynı dosya |

## WhatsApp benzeri sıkıştırma

Plan ve betik ölçümden önce kaydedildi: `e863372`. Ölçüm bir kez yapıldı.

| Sayı | Kaynak |
|---|---|
| %68,1 → %67,3; fark −0,8 [−2,6; +1,0]; birinci önerinin değiştiği seriler %13,2 | `sonuclar/hafta15/h15_whatsapp.txt`, (a) |
| kusursuz poz önde %97,1 → %98,9; kapalı göz 19/21 → 17/21 | aynı dosya, (b), "özgün" ve "küçük" |

## Katkılar, özet ve tartışma (teslim 22)

| Sayı | Kaynak |
|---|---|
| 832 seride %45,8; %43,1; SnapGrade %36,6; bppicker %38,1 | `sonuclar/hafta13/h13_seri_sinama.txt` |
| 14.626 eğitim yorumu, 995 seri | `sonuclar/hafta14/h14_plan.txt` |
| arXiv 1606.03556 ve 2606.29689 | PDF'leri açılıp okundu |
| Narrative doğruluk yüzdesi yayımlamıyor | https://narrative.so/faq sayfası açılıp okundu (02.01.2027) |

## Rakiplerle karşılaştırma (teslim 24)

Planlar ölçümlerden önce kaydedildi: `fee5fe7` (H16), `b24f5e7` ve `1338fbc` (H17). Her ölçüm bir kez yapıldı.

| Sayı | Kaynak |
|---|---|
| Tablo 20 ve 30, klasik yöntemler, SnapGrade, bppicker | `sonuclar/hafta13/h13_seri_sinama.txt` |
| Tablo 20 ve 30, TOPIQ, MUSIQ, CLIP-IQA+, NIMA | `sonuclar/hafta16/h17_derin_kiyas.txt` |
| Tablo 21; eğitilmemiş ağırlıklar %40,8 ve %64,7 | `sonuclar/hafta16/h16_ogrenme_payi.txt` |
| derin modellerin kare başına süresi | `sonuclar/hafta16/h17_sure.txt` |
| 800 doğrulama serisinde SnapGrade %59,0, bppicker %55,5 ve %61,3 | `sonuclar/hafta11/h11_rakip_kiyas.txt` |
| Tablo 2 ve 3, PixCull (493 kare, öğrenme, “belki” düzeyi) | depo README, docs/JUDGING.md, docs/README-CLAIMS.md, SECURITY.md (commit 207703d) |
| Tablo 2 ve 3, Facet | depo README, docs/SCORING.md, docs/COMMANDS.md (commit ec461b5) |
| Tablo 3, SnapGrade ve bppicker | kaynak kod (`decide.py`) ve paket açıklaması (0.3.2) |
| Tablo 3, Lightroom ve Narrative | Adobe yardım sayfası; https://narrative.so/faq |
