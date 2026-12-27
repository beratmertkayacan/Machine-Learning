# Kredi Kartında Sahte İşlem Tespiti

Kart işlemlerini Kafka'dan okuyan, her işlem için risk hesaplayıp **onayla / doğrula / engelle** kararı veren ve kararı
nedeniyle birlikte PostgreSQL'e yazan bir makine öğrenmesi projesi.

**Kısaca sonuçlar:**

| | Sonuç |
|---|---|
| Test dönemi (Ekim-Aralık 2016, bir kez açıldı) | Sahte işlem kaybının **%89.2'si** önlendi, PR-AUC **0.839** |
| Dolandırıcılığın şekli değişince (2018) | Aynı modelin önlediği kayıp ilk üç çeyrekte yaklaşık **%0'a** düştü |
| Yeni özellik ve yeniden eğitimden sonra (Ocak-Ekim 2019) | Önlenen kayıp yeniden **%88.5** |
| Canlı akış (Ekim 2019, 117.374 işlem) | 177 sahte işlemin 158'ine müdahale edildi, karar süresi ortanca **63 ms** |

Veri sentetik olduğu için gerçek bir bankada daha düşük sonuç beklenir (9. bölüm).

## 1. Proje amacı

Bir kart işlemi geldiğinde bankanın karar vermek için bir saniyeden az zamanı vardır. İki tür hata yapılabilir:
sahte işlem onaylanırsa para kaybedilir, gerçek müşteri engellenirse müşteri kaybedilir.

Projenin sorusu: **Bu işlem onaylansın mı, müşteriden ek doğrulama mı istensin, yoksa engellensin mi?**

| İş sorusu | Makine öğrenmesi karşılığı |
|---|---|
| İşlem ne kadar riskli? | Sınıflandırma, sahte olma olasılığı |
| Ne yapılmalı? | Beklenen maliyeti en düşük olan karar |
| Müşteriye ne söylenecek? | Riski en çok artıran üç neden (SHAP) |

İşlemler sürekli geldiği için sistem **streaming** olarak kuruldu: her işlem oluştuğunda işlenir.

## 2. Veri

**Kaynak:** [CaixaBank Tech 2024 AI Hackathon kart işlemleri](https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets) (Kaggle). **Veri sentetiktir**, gerçek müşterilere ait değildir.
Ocak 2015 - Ekim 2019 arası kullanıldı: **6.734.248 işlem**, bunların 4.512.208'i etiketli ve 7.798'i sahte (%0.17).

- **Etiketsiz işlemler silinmedi.** Eğitimde kullanılmazlar, ama kartın geçmişinin parçasıdırlar.
- **Kart numarası ve CVV içeren dosya bilerek indirilmedi.**
- **Veri ölçülerek seçildi.** Kaggle'daki bazı güncel veri setlerinde etiketin rastgele dağıldığı (ROC-AUC 0.50) ya da cevabı ele veren bir sütun olduğu (ROC-AUC 1.00) görüldü.

### Veri keşfi bulguları
Ayrıntılar `notebooks/01_eda.ipynb` dosyasındadır. Keşif, eğitim döneminin sonuna (Haziran 2016) kadar olan veriyle yapıldı.

- **Yaklaşık 400 işlemden 1'i sahte.** "Hiçbiri sahte değil" diyen bir model %99.75 accuracy alır, bu yüzden accuracy kullanılmadı.
- **Sahte işlemlerin %85'i online.** Online işlemlerin %1.77'si, çipli işlemlerin %0.03'ü sahte.
- **Sahte işlemler peş peşe geliyor:** kartın son işleminden ortanca 1.4 saat sonra. Normal işlemlerde bu süre 11.4 saat.
- **%64'ü, kartın daha önce hiç alışveriş yapmadığı bir işyerinde.** Normal işlemlerde bu oran %9.

## 3. Ne yapıldı ve neden

```
EĞİTİM   CSV -> temizleme -> kart geçmişi özellikleri -> deneyler (MLflow) -> champion model
                                      │ aynı kod                                    │
CANLI    producer -> Kafka -> consumer: özellik -> risk -> karar -> neden -> PostgreSQL -> rapor
```

| Adım | Dosya | Ne yapar | Neden |
|---|---|---|---|
| Temizleme | `src/data.py` | Veriyi sadeleştirir ve kontrol eder | Bozuk veri modele ulaşmadan hata verir |
| Özellikler | `src/features.py` | Her işlemi kartın kendi geçmişiyle karşılaştırır | Eğitim ve canlı sistem aynı sınıfı kullanır, hesap farkı oluşmaz |
| Deneyler | `src/train.py`, `src/tracking.py` | Modelleri eğitir, MLflow'a kaydeder | Her deneme ayarlarıyla birlikte saklanır, seçilen model sürüm numarası alır |
| Karar | `src/decision.py`, `src/cost_report.py` | Risk ve tutara göre en ucuz kararı seçer | İş kuralı modelden ayrıdır, maliyet değişince model yeniden eğitilmez |
| Açıklama | `src/explain.py` | Riski artıran nedenleri bulur | "Kartım neden engellendi?" sorusuna cevap verilebilir |
| Test | `src/final_test.py` | Kabul şartlarını kontrol eder | Şartlar test sonucu görülmeden yazıldı |
| İzleme | `src/monitor.py` | Aylık sinyaller ve alarmlar üretir | Modelin bozulduğu fark edilir |
| Yeniden eğitim | `src/retrain.py`, `src/backtest.py` | Yeni modeli mevcut modelle yarıştırır | Yeni model ancak daha iyiyse canlıya alınır |
| Canlı akış | `src/producer.py`, `src/consumer.py` | İşlemleri Kafka'ya gönderir, okuyup karar verir | Consumer dursa da işlemler Kafka'da bekler |

**Veri sızıntısı nasıl önlendi?** Bir işlemin özellikleri hesaplanırken yalnızca kartın önceki işlemleri kullanılır, işlem geçmişe sonra eklenir.
"Önceki işlem sahte miydi?" güçlü bir özellik olurdu, ama gerçekte etiket günler sonra geldiği için kullanılmadı.

## 4. Model ve eğitim

**Özellikler (14 adet):**

| Grup | Sütunlar |
|---|---|
| İşlemin kendisi | `amount`, `channel`, `mcc` (iş kolu), `hour`, `has_error` |
| Kartın yakın geçmişi | `hours_since_last`, `count_1h`, `count_24h`, `spent_24h` |
| Kartın alışkanlığı | `amount_ratio` (tutar / kartın ortalaması), `new_merchant`, `new_mcc` |
| Yer (2018 incelemesinden sonra eklendi) | `is_abroad`, `new_state` |

**Veri bölme:** Veri karıştırılmadı, zamana göre bölündü.

| Bölüm | Dönem | Etiketli işlem | Sahte |
|---|---|---|---|
| Isınma (yalnızca kart geçmişi) | Ocak - Mart 2015 | 227.408 | 9 |
| Eğitim | Nisan 2015 - Haziran 2016 | 1.164.948 | 3.534 |
| Doğrulama (model seçimi) | Temmuz - Eylül 2016 | 235.075 | 613 |
| Test | Ekim - Aralık 2016 | 235.555 | 481 |

**Ölçü: PR-AUC.** Nadir görülen sınıfın ne kadar isabetli bulunduğunu özetler. Rastgele tahmin 0.003, kusursuz model 1 alır.

**Doğrulama sonuçları (ilk modelin 12 özelliğiyle):**

| Deney | PR-AUC | En riskli 1000 işlemde yakalanan sahte | Tahmin / gerçek oranı |
|---|---|---|---|
| Lojistik regresyon | 0.670 | %73 | 0.90 |
| LightGBM, kart geçmişi olmadan | 0.711 | %71 | 1.08 |
| LightGBM, varsayılan | 0.753 | %81 | 0.97 |
| LightGBM, sahte işlemlere 10 kat ağırlık | 0.784 | %82 | 2.19 |
| LightGBM, normal işlemler azaltılmış | 0.797 | %82 | 3.22 |
| **LightGBM, `reg_lambda=10`** | **0.833** | **%85** | **0.93** |

**Seçilen model: LightGBM, `reg_lambda=10`.**
- Varsayılan model birkaç sahte örneğe bakıp aşırı emin oluyordu. Önemsiz bir ayar değişikliğinde bile skoru 0.753 ile 0.811 arasında oynadı. `reg_lambda` bunu frenledi.
- Ağırlık verme ve azaltma, dengesiz veride sık kullanılan yöntemlerdir. Burada skoru düşürdüler ve riski 2-3 kat abarttılar. Maliyet hesabı gerçekçi olasılık istediği için kullanılmadılar.
- Kart geçmişi özellikleri 0.12 puan kazandırdı.
- 0.833 için %95 güven aralığı 0.808 - 0.855. Lojistik regresyonla fark (0.14 - 0.19) şansla açıklanamaz.

## 5. Risk nasıl karara dönüşüyor

Sabit bir eşik yerine her karar için beklenen maliyet hesaplanır ve en ucuzu seçilir.

| Hata | Bedel | Dayanak |
|---|---|---|
| Sahte işlem onaylandı | tutar + 10 $ | İtiraz işleme gideri (Mastercard, State of Chargebacks 2025) |
| Gerçek müşteri engellendi | 35 $ | Yıllık işlem sayısı x banka komisyonu (ABD Reg II) x %39 kartı bırakma oranı (Javelin) |
| Gerçek müşteriden doğrulama istendi | 3.5 $ | %10'unun doğrulamayı tamamlayamadığı tahmin edildi |
| Sahte işleme doğrulama soruldu | kaybın %10'u | Doğrulamanın sahtelerin %90'ını durdurduğu **varsayıldı** |

Sonuç olarak tutar büyüdükçe daha düşük riskte önlem alınır. 10 dolarlık işlemde %16, 500 dolarlık işlemde %0.8 riskten sonra doğrulama istenir.

**Varsayımlar yanlışsa?** Doğrulama döneminde bedeller tek tek değiştirildi. Önlenen kayıp %79 ile %89 arasında kaldı (temel değer %86.4).

## 6. Test sonuçları

Kabul şartları test açılmadan önce yazıldı: lojistik regresyonu en az 0.05 PR-AUC ile geçmek ve kaybın en az %75'ini önlemek. **İkisi de sağlandı.**

| Ekim - Aralık 2016 | Müdahale edilen sahte | Rahatsız edilen gerçek müşteri | Maliyet | Önlenen kayıp |
|---|---|---|---|---|
| Hepsini onayla | 0 / 481 | 0 | 77.376 $ | - |
| Kural: online + yeni işyeri | 213 / 481 | 2.007 | 45.951 $ | %41 |
| Sabit eşik: risk > 0.5 | 315 / 481 | 21 | 22.241 $ | %71 |
| Sabit iki eşik: 0.03 ve 0.6 | 433 / 481 | 830 | 9.755 $ | %87 |
| **Maliyete göre karar** | **411 / 481** | **711** | **8.334 $** | **%89** |

- Test sonucu doğrulamadan kötü değil: PR-AUC 0.839 (doğrulama 0.833), lojistik regresyon 0.683.
- **İki eşikli yöntem daha çok sahte işleme müdahale ediyor, ama daha pahalı.** 5 dolarlık ve 500 dolarlık işleme aynı davranıyor. Amaç sahte sayısını değil, kaybı azaltmak.

![Riskli bulunan işlemlerde özelliklerin etkisi](reports/shap_importance.png)

## 7. Model bozulunca ne oldu

Aynı model 2018 verisiyle denendi. Sahte işlemler online'dan yurt dışındaki çipli işlemlere kaymıştı, model ise "çipli işlem güvenlidir" diye öğrenmişti.
Yakalama oranı %86'dan %8'e indi.

**Hangi sinyal fark etti?**

| Sinyal | İlk alarm | Yorum |
|---|---|---|
| Veri dağılımı (PSI) | Hiç | Sahte işlemler çok az olduğu için genel dağılım değişmedi |
| Engelleme oranı, müdahale isabeti | Ocak 2017 | Veride o ay sahte işlemler kesildi. Değişimi gösterir, bozulmayı ayırt etmez |
| Yakalama oranı | Kasım 2017 | Çöküşü gösteren sinyal. Etiket beklediği için yaklaşık 1 ay geç öğrenildiği varsayıldı |

**Hangi çözüm işe yaradı?** Zaman ileri sarılarak dört strateji karşılaştırıldı (2018 - Eylül 2019):

| Strateji | Önlenen kayıp |
|---|---|
| Model hiç değişmez | %8 |
| Yalnızca yeni özellikler | %4 |
| Yalnızca yeniden eğitim (son 24 ay) | %44 |
| **Yeniden eğitim + yeni özellikler** | **%76** |

![Bakım stratejileri](reports/backtest.png)

Yeni özellik tek başına yetmedi, çünkü eski veride yurt dışında sahte işlem yoktu. Yeniden eğitim tek başına yetmedi, çünkü modelde yer bilgisi yoktu.
Özellik olarak ülke adı değil "yurt dışı mı" ve "kart için yeni yer mi" bilgisi verildi, böylece model tek bir ülkeyi ezberlemedi.

**Yarış:** Yeni model, eğitimde görmediği üç ayda mevcut modelle karşılaştırıldı ve kazandığı için canlıya alındı.

| | İlk model | Yeniden eğitilen model |
|---|---|---|
| Eylül - Kasım 2018 (kararı veren dönem) | 82 / 499 sahte, %21 | **400 / 499 sahte, %82** |
| Ocak - Ekim 2019 (kontrol) | 71 / 1.360 sahte, %6 | **1.201 / 1.360 sahte, %88.5** |

## 8. Canlı sistem nasıl çalışıyor

```
producer.py ──> Kafka: transactions (3 partition) ──> consumer.py ──> PostgreSQL: decisions
                                                          │
                                              bozuk mesaj ──> rejected_messages
```

Producer, Ekim 2019 işlemlerini canlıymış gibi sırayla gönderir. Mesajda etiket yoktur, çünkü canlıda işlemin sahte olup olmadığı bilinmez.

- **Kartın işlemleri sırası bozulmadan işlenir:** Mesajın anahtarı kart numarasıdır, bir kartın bütün işlemleri aynı partition'a gider.
- **İşlem kaybolmaz:** Önce karar kaydedilir, sonra Kafka'ya "okundu" bilgisi gönderilir. Arada çökerse mesaj tekrar gelir.
- **Tekrar gelen mesaj ikinci kez işlenmez:** Daha önce karar verilmiş işlem numaraları ayıklanır.
- **Çöktükten sonra kaldığı yerden devam eder:** Kart geçmişi, hazır dosyadan ve `decisions` tablosundan yeniden kurulur.
- **Bozuk mesaj sistemi durdurmaz:** Sebebiyle birlikte `rejected_messages` tablosuna ayrılır.
- **Model kod değişmeden güncellenir:** Consumer, MLflow'da `champion` etiketini taşıyan sürümü yükler. Sorun çıkarsa etiket eski sürüme geri alınır.

**Ölçülenler (tek bilgisayarda):**

| Deneme | Sonuç |
|---|---|
| Ekim 2019'un tamamı, saniyede 3.000 işlem | 117.374 karar, süre ortanca 63 ms, %99'u 180 ms altında |
| Yakalama | 158 / 177 sahte (48 engelle, 110 doğrula), önlenen kayıp %90.2 |
| Rahatsız edilen gerçek müşteri | 78.202 işlemde 173 (%0.22) |
| Akış sırasında consumer'ı zorla kapatma, bozuk mesaj gönderme, ikinci consumer ekleme | Kayıp işlem yok, 4 bozuk mesajın 4'ü ayrıldı |
| Canlı risk ile toplu hesaplanan riskin farkı | 0 |

Ekim 2019, 7. bölümdeki kontrol döneminin içindedir. Bu yüzden yeni bir sınav değil, modelin canlı ortamda da aynı çalıştığının kontrolüdür.

## 9. Varsayımlar ve sınırlar

- **Veri sentetiktir ve gerçek hayattan kolaydır.** 2019'da "İtalya ise engelle" kuralı tek başına kaybın %94'ünü önlüyor, yani modelden iyi. Aynı kural 2016'da zarar ettiriyor.
- **2018-2019 sonuçları iyimserdir.** Yeni özellikler ve 24 aylık pencere bu döneme bakılarak seçildi. El değmemiş tek test, 2016'nın son çeyreğidir.
- **Yeni bir dolandırıcılık türünde ilk aylar zayıf geçer.** 2018'in ilk çeyreğinde en iyi strateji bile kaybın %26'sını önledi. Gerçekte bu boşluk uzmanların yazdığı geçici kurallarla kapatılır.
- **"Müdahale edildi" kesin yakalandı demek değildir.** Doğrulama istenen sahte işlemlerin %90'ının durduğu varsayıldı.
- **Maliyetler gerçek bir bankadan alınmadı.** Kaynaklardan ve tahminlerden hesaplandı, `src/decision.py` içinde tek yerde değiştirilebilir.
- **Bu veri boyutunda Kafka şart değildir.** Streaming mimarisini uygulamak için kullanıldı.
- **Kafka tek sunucuda ve şifresiz çalışır,** yalnızca bu bilgisayardan erişilebilir. Gerçek sistemde birden çok sunucu, kopya ve kimlik doğrulama gerekir.
- **İzleme ve yeniden eğitim elle çalıştırılır.** Yeni `champion` modelin kullanılması için consumer yeniden başlatılmalıdır.

## 10. Çalıştırma

Gerekenler: Docker, Python 3.11, yaklaşık 3 GB boş disk alanı. macOS'ta LightGBM için `brew install libomp` gerekebilir.

**1. Ortam ve veri (açılmış hali yaklaşık 1.3 GB)**
```bash
cd 03_credit_card_fraud_project
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

./download_data.sh
python -m src.data                     # temizleme
python -m src.features                 # kart geçmişi özellikleri
```

**2. İlk model**
```bash
python -m src.train --register         # 6 deney, seçilen model sürüm 1 olarak kaydedilir
python -m src.evaluate                 # basit kurallar ve lojistik regresyon
python -m src.cost_report              # karar yöntemlerinin maliyeti
python -m src.explain                  # nedenler ve grafik
python -m src.final_test --promote     # test, şartlar sağlanırsa sürüm 1 champion olur
./run_mlflow_ui.sh                     # isteğe bağlı: deneyler, http://localhost:5050
```

**3. İzleme ve yeniden eğitim**
```bash
python -m src.monitor                  # aylık sinyaller ve alarmlar
python -m src.backtest                 # dört stratejinin karşılaştırması
python -m src.retrain --promote        # yarışı kazanan sürüm 2 champion olur
```

**4. Canlı sistem**
```bash
cp .env.example .env                   # dosyadaki şifre değiştirilir
docker compose up -d --wait            # Kafka (9092) ve PostgreSQL (5434)
docker exec fraud-kafka /opt/kafka/bin/kafka-topics.sh --create --topic transactions --partitions 3 --bootstrap-server localhost:9092
python -m src.history                  # kartların geçmişi hazırlanır
python -m src.consumer                 # birinci terminal, Ctrl+C ile durur
```
Consumer "sorumlu olunan partition'lar" yazdıktan sonra ikinci terminalde:
```bash
python -m src.producer --days 1        # bir günlük işlem. Bütün ay: --days 31 --rate 3000
python -m src.live_report              # başarı, gecikme, tutarlılık
```

**5. Testler**
```bash
python -m pytest -q                    # 52 test, Docker gerekmez
```

## 11. Klasör yapısı

```
03_credit_card_fraud_project/
├── docker-compose.yml          Kafka ve PostgreSQL
├── download_data.sh            veriyi indirir
├── run_mlflow_ui.sh            MLflow arayüzü
├── sql/init/                   decisions ve rejected_messages tabloları
├── notebooks/01_eda.ipynb      veri keşfi
├── src/
│   ├── data.py                 okuma, temizleme, kontrol
│   ├── features.py             kart geçmişi özellikleri (eğitim ve canlı)
│   ├── dataset.py              özellik listesi, zamana göre bölme
│   ├── models.py               model tarifleri
│   ├── metrics.py              precision, recall, yakalanan tutar
│   ├── evaluate.py             basit kurallar ve başlangıç modeli
│   ├── tracking.py             MLflow ayarları, champion modeli
│   ├── train.py                deneyler
│   ├── decision.py             maliyete göre karar
│   ├── cost_report.py          karar yöntemlerinin karşılaştırması
│   ├── explain.py              kararların nedenleri
│   ├── final_test.py           kabul şartları ve test
│   ├── monitor.py              aylık sinyaller ve alarmlar
│   ├── retrain.py              yeniden eğitim ve yarış
│   ├── backtest.py             bakım stratejileri
│   ├── messages.py             Kafka mesajının biçimi ve kontrolü
│   ├── history.py              canlı sistem için kart geçmişi
│   ├── producer.py             işlemleri gönderir
│   ├── consumer.py             karar verir ve kaydeder
│   ├── db.py                   veritabanı bağlantısı
│   └── live_report.py          canlı kararların karnesi
├── tests/                      pytest testleri
├── reports/                    grafikler
├── requirements.txt            canlı bağımlılıklar (sürümler sabit)
└── requirements-dev.txt        geliştirme bağımlılıkları
```
