# Taksi Talep Tahmini (NYC Yellow Taxi)

New York'ta her bölgede, yarının her saatinde kaç taksi yolculuğu başlayacağını tahmin eden ve sonucu
PostgreSQL'e yazan, her gece çalışacak şekilde tasarlanmış bir makine öğrenmesi projesi.

## 1. Proje amacı

Operasyon ekibi, araçları yarın hangi bölgeye ve hangi saate yönlendireceğini bir gece önceden planlamak istiyor.
Az araç gönderilirse müşteri bekler, çok araç gönderilirse araçlar boş gezer.

Projenin sorusu: **Yarın, hangi bölgede, saat kaçta, kaç yolculuk olacak?**

| İş sorusu | Makine öğrenmesi karşılığı |
|---|---|
| Kaç yolculuk beklenir? | Regresyon, her bölge ve saat için ortalama tahmin |
| Kaç araç hazır tutulmalı? | p90 tahmini: gerçek talebin yaklaşık %90 ihtimalle altında kalacağı sayı |

Plan bir gece önceden yapıldığı için anlık cevap veren bir API gerekmez. Tahminler toplu üretilir ve tabloya yazılır (**batch skorlama**).

## 2. Veri

**Kaynak:** [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), Yellow Taxi, Ekim 2023 - Mart 2024.
6 parquet dosyası, **19.793.345 yolculuk**. Dosyalar büyük olduğu için repoda tutulmaz, indirme komutu 8. bölümdedir.

**Temizleme kuralları:**

| Kural | İhlal eden satır |
|---|---|
| Alınış tarihi veri aralığında olmalı | 55 |
| Süre 0'dan büyük, en fazla 3 saat olmalı | 21.472 |
| Ücret 0'dan büyük, en fazla 500 dolar olmalı (eksi ücretler iade kaydıdır) | 259.661 |
| Mesafe 0 ile 100 mil arasında olmalı | 490 |
| Alınış bölgesi bilinmeli | 111.725 |

Toplam 389.418 satır (%1.97) elendi, 19.403.927 satır kaldı. Bir satır birden fazla kuralı ihlal edebilir.

**Hedef tablo:** 263 bölge x 4.392 saat = 1.155.096 satır. Hiç yolculuk olmayan saatler de 0 olarak tutulur,
çünkü "talep yok" da öğrenilmesi gereken bir bilgidir.

### Veri keşfi bulguları
Ayrıntılar `notebooks/02_feature_experiments.ipynb` dosyasındadır. Test ayı (Mart) keşfe dahil edilmedi.

- **Satırların %61'inde yolculuk sayısı 0.** En yoğun 20 bölge, toplam talebin %64'ünü oluşturuyor.
- **Haftalık örüntü günlükten güçlü:** geçen hafta aynı saat, dün aynı saatten daha iyi tahmin ediyor.
- **Tatiller en büyük hata kaynağı:** geçmiş haftalara bakan tahminin hatası normal günlerde 0.20, tatillerde 0.60.
  Tatilin etkisi, geçmiş değer olarak kullanıldığı sonraki iki haftaya da taşınıyor.

## 3. Ne yapıldı ve neden

```
parquet -> raw -> staging -> analytics (saatlik talep, özellikler) -> model -> analytics.predictions -> rapor
```

| Adım | Dosya | Ne yapar | Neden |
|---|---|---|---|
| Veritabanı | `docker-compose.yml`, `sql/init/` | PostgreSQL 16 ve tablolar kurulur | Her bilgisayarda aynı ortam tek komutla açılır |
| Yükleme | `src/load_raw.py` | Parquet dosyaları `COPY` ile ham tabloya yazılır | `COPY`, satır satır eklemekten çok daha hızlıdır. Aynı dosya tekrar yüklenirse çift kayıt oluşmaz |
| Temizleme | `sql/transform/01_clean_trips.sql` | Beş kural uygulanır | Ham veri değiştirilmez, kural değişirse temiz tablo yeniden üretilir |
| Saatlik talep | `sql/transform/03_hourly_demand.sql` | Yolculuklar bölge ve saate göre sayılır | Model tek tek yolculukları değil, saatlik sayıyı tahmin eder |
| Özellikler | `sql/transform/05_demand_features.sql` | Geçmiş değerler pencere fonksiyonlarıyla hesaplanır | Eğitim ve gece çalışan iş aynı tabloyu okur |
| Eğitim | `src/train.py` | Ortalama ve p90 modeli tek pakette kaydedilir | İki tahmin aynı sürüme ait olur |
| Değerlendirme | `src/evaluate.py` | Modeller basit tahminlerle karşılaştırılır | Model, basit bir ortalamadan iyi değilse gerekli değildir |
| Tahmin | `src/predict.py` | Verilen günün tahminlerini tabloya yazar | Her gece aynı komut çalışır |
| İzleme | `sql/reports/prediction_accuracy.sql` | Tahmin ile gerçek talebi karşılaştırır | Modelin zamanla bozulup bozulmadığı görülür |

**Veri sızıntısı nasıl önlendi?** Tahmin bir gece önceden yapıldığı için bütün geçmiş değerler en az 24 saat öncesine aittir.
"1 saat önceki talep" güçlü bir özellik gibi görünür, ama tahmin anında henüz bilinmediği için kullanılmadı.

**Index:** Tek bir bölge ve tarih aralığı arayan örnek sorgu 765 ms'den 9.4 ms'ye indi. Bütün tabloyu okuyan sorgularda fark olmadı.
Index'in bedeli 279 MB disk alanıdır.

## 4. Model ve eğitim

**Özellikler (10 adet):**

| Grup | Sütunlar |
|---|---|
| Takvim | `hour_of_day`, `day_of_week`, `is_weekend` |
| Tatil | `is_holiday`, `holiday_lag_168`, `holiday_lag_336` (1 ve 2 hafta önceki gün tatil miydi) |
| Geçmiş talep | `trips_lag_24`, `trips_lag_168`, `trips_lag_336` (dün, 1 ve 2 hafta önce aynı saat) |
| Bölgenin büyüklüğü | `avg_week_ending_24h_ago` (son bir haftanın ortalaması) |

**Veri bölme:** Veri karıştırılmadı, zamana göre bölündü. Geçmiş 14 gün gerektiği için ilk 14 gün kullanılmadı.

| Bölüm | Dönem | Satır |
|---|---|---|
| Eğitim | 15 Ekim - 31 Ocak | 688.008 |
| Doğrulama (model seçimi) | Şubat | 183.048 |
| Test (tek kez, en sonda) | Mart | 195.672 |

**Ölçü: WAPE** = toplam hata / toplam gerçek yolculuk. 0.19, toplamda %19 yanılma demektir. Düşük olan iyidir.
Satırların çoğu 0 olduğu için ortalama mutlak hata (MAE) tek başına yanıltıcı olabilir.

**Doğrulama sonuçları (Şubat):**

| Model | WAPE (tek başına) | WAPE (karışım) |
|---|---|---|
| Basit tahmin: geçen hafta aynı saat | 0.2238 | - |
| Basit tahmin: son 2 haftanın ortalaması | 0.1973 | - |
| Ridge | 0.2245 | 0.2026 |
| HistGradientBoosting | 0.1993 | 0.1902 |
| **LightGBM (Poisson)** | 0.1936 | **0.1876** |

**Seçilen model: LightGBM + karışım.** Karışım, model tahmini ile son 2 haftanın ortalamasının yarı yarıya birleşimidir.
Poisson hedefi, yolculuk sayısı gibi eksi olamayan sayım verilerine uygundur.

## 5. Sonuçlar

Test ayı olan Mart 2024'te:

| | WAPE (hepsi) | WAPE (yoğun 20 bölge) | MAE |
|---|---|---|---|
| Basit tahmin: geçen hafta | 0.2176 | 0.1763 | 3.90 |
| Basit tahmin: 2 hafta ortalaması | 0.1976 | 0.1615 | 3.54 |
| LightGBM tek başına | 0.1862 | 0.1522 | 3.34 |
| **Seçilen: LightGBM + karışım** | **0.1874** | **0.1527** | **3.36** |

- Seçilen model, en iyi basit tahminden **%5.2 daha az** hata yapıyor. Kazanç ölçülü, çünkü talep zaten haftadan haftaya kendini tekrar ediyor.
- Testte LightGBM tek başına çok az daha iyi çıktı. Karar yine de değiştirilmedi: test sonucuna göre model seçilirse test artık tarafsız olmaz.
- **p90 kapsaması 0.911** (hedef 0.90): gerçek talep, saatlerin %91'inde p90 değerini aşmadı.
- SQL raporu ile Python değerlendirmesi, iki ayrı yoldan aynı WAPE değerini (0.1874) verdi.

![Test ayının ilk haftası](reports/test_week.png)

Model günün genel şeklini yakalıyor, beklenmedik yükselişlerde ise düşük kalabiliyor. Örneğin 6 Mart akşamı Upper East Side South.

## 6. Sistem nasıl çalışıyor

```
cron (her gece 01:00) ──> run_predict.sh ──> src/predict.py ──> analytics.predictions
                                                  │
                                    veri eksikse -> hata, tabloya yazılmaz
```

- **Tekrar çalıştırılabilir:** Günün eski tahminleri silinip yenileri aynı işlemde (transaction) yazılır. İş iki kez çalışsa da çift kayıt oluşmaz.
- **Eksik veride durur:** Günün 24 saat x 263 bölge = 6.312 satırı tam değilse hata verir ve hiçbir şey yazmaz.
- **İzlenebilir:** Her tahminin yanında onu üreten modelin sürümü yazılır.
- **Geçmişe dönük çalışır (backfill):** İki tarih verildiğinde aradaki bütün günler üretilir. Mart ayının 31 günü yaklaşık 8 saniye sürdü.

cron satırı:
```
0 1 * * * /proje/yolu/02_taxi_trip_demand_project/run_predict.sh
```

## 7. Varsayımlar ve sınırlar

- **Yolculuk sayısı gerçek talep değildir.** Taksi bulamayan müşteri veride görünmez, yani gerçek talep daha yüksek olabilir.
- **Yalnızca 6 aylık veri var.** Yaz ayları ve yıllık mevsimsellik hiç görülmedi.
- **Tatil listesi elle yazıldı.** Paskalya ve Sevgililer Günü gibi günler listede yok, bu günlerde hata artabilir. Hava durumu ve etkinlik bilgisi de kullanılmadı.
- **Yaz saati geçişi ele alınmadı.** En kötü tahmin günü 10 Mart (WAPE 0.252). O gece saatler ileri alındığı için 02:00 hiç yaşanmadı ve yolculuk sayısı 0.
  01:00-04:59 arası çıkarıldığında o günün hatası 0.191'e iniyor.
- **Veri tarihsel olduğu için gece işi canlı çalışmıyor,** Mart ayı üzerinde geçmişe dönük çalıştırıldı.
  Gerçek kullanımda her gece yeni verinin yüklenmesi ve yarının özellik satırlarının oluşturulması da gerekir.
- **Otomatik yeniden eğitim ve hata bildirimi yok.** Hatalar yalnızca `logs/predict.log` dosyasına yazılır.

## 8. Çalıştırma

Gerekenler: Docker, Python 3.11.

**1. Veritabanı ve ortam**
```bash
cd 02_taxi_trip_demand_project
cp .env.example .env              # dosyadaki şifre değiştirilir
docker compose up -d              # PostgreSQL, localhost:5433

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```
macOS'ta LightGBM için `brew install libomp` gerekebilir.

**2. Veriyi indirme (yaklaşık 330 MB)**
```bash
mkdir -p data
URL=https://d37ci6vzurychx.cloudfront.net
curl -o data/taxi_zone_lookup.csv $URL/misc/taxi_zone_lookup.csv
for month in 2023-10 2023-11 2023-12 2024-01 2024-02 2024-03; do
  curl -o data/yellow_tripdata_$month.parquet $URL/trip-data/yellow_tripdata_$month.parquet
done
```

**3. Yükleme ve dönüşüm**
```bash
python -m src.load_raw
for file in sql/transform/*.sql; do ./run_sql.sh $file; done
```

**4. Model, tahmin ve rapor**
```bash
python -m src.evaluate                              # karşılaştırma tablosu, modeli de eğitip kaydeder
./run_predict.sh 2024-03-01 2024-03-31              # Mart ayının tahminleri, çıktı logs/predict.log
./run_sql.sh sql/reports/prediction_accuracy.sql    # günlük doğruluk raporu
python -m pytest -q                                 # testler (20 adet), veritabanı açık olmalı
```

## 9. Klasör yapısı

```
02_taxi_trip_demand_project/
├── docker-compose.yml          PostgreSQL servisi
├── sql/
│   ├── init/                   şemalar, ham tablolar, tahmin tablosu
│   ├── transform/              tatiller, temizleme, saatlik talep, index, özellikler
│   └── reports/                tahmin doğruluk raporu
├── notebooks/                  özellik denemeleri
├── src/
│   ├── db.py                   veritabanı bağlantısı
│   ├── load_raw.py             parquet -> PostgreSQL
│   ├── data.py                 özellikleri okuma, zamana göre bölme
│   ├── metrics.py              MAE ve WAPE
│   ├── train.py                modeller, karışım, kayıt
│   ├── evaluate.py             karşılaştırma ve test
│   └── predict.py              günlük tahmin işi
├── tests/                      pytest testleri
├── reports/test_week.png       test haftası grafiği
├── run_sql.sh                  SQL dosyası çalıştırır
├── run_predict.sh              cron'un çağırdığı betik
├── requirements.txt            canlı bağımlılıklar (sürümler sabit)
└── requirements-dev.txt        geliştirme bağımlılıkları
```
