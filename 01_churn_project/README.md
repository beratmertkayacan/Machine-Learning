# Telekom Müşteri Kaybı (Churn) Tahmini

Bir telekom şirketinde hangi müşterilerin yakında hizmeti bırakacağını tahmin eden ve bu tahmini
bir API olarak sunan uçtan uca bir makine öğrenmesi projesi.

## 1. Proje amacı

Yeni müşteri bulmak, mevcut müşteriyi tutmaktan çok daha pahalıdır. Pazarlama ekibi, hizmeti bırakmak
üzere olan müşterileri gitmeden önce arayıp indirim teklif etmek istiyor. Ama herkesi aramak da maliyetli.

Projenin sorusu: **Hangi müşteriler gidecek ve hangilerini aramaya değer?**

Bu iki parçaya ayrıldı:

| İş sorusu | Makine öğrenmesi karşılığı |
|---|---|
| Müşteri gidecek mi? | İkili sınıflandırma, her müşteri için gitme olasılığı üretilir |
| Kimi aramalı? | Olasılık ve müşterinin değeri birlikte değerlendirilir, arama maliyetini karşılıyorsa aranır |

Sistem çalışır halde teslim edilir: CRM bir müşteri bilgisini API'ye gönderir, cevap olarak
gitme olasılığını ve "ara / arama" kararını alır.

## 2. Veri

**Kaynak:** IBM'in açık Telco Customer Churn veri seti, 7043 müşteri, 21 sütun.
Dosya: `data/telco_churn.csv`

**Hedef sütun:** `Churn` (Yes/No). Müşterilerin %26.5'i gitmiş, %73.5'i kalmış. Yani veri **dengesiz**.

**Özellikler (19 adet):**

| Grup | Sütunlar |
|---|---|
| Müşteri bilgisi | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| Hesap ve ödeme | `tenure` (kaç aylık müşteri), `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |
| Hizmetler | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |

`customerID` yalnızca bir kimlik olduğu için modele verilmez.

### Veri keşfi (EDA) bulguları
Ayrıntılar `notebooks/01_eda.ipynb` dosyasındadır.

- **`TotalCharges` sütunu sayı değil metin olarak okunuyor ve 11 satırı boş.** Bu 11 müşterinin hepsinde `tenure` 0.
  Yani yeni gelmiş, henüz faturası kesilmemiş müşteriler. Değer eksik değil, gerçekte 0. Satırlar silinmedi, 0 yazıldı.
- **Sözleşme tipi en güçlü ayırıcı:** aylık sözleşmelilerin %43'ü, iki yıllık sözleşmelilerin %3'ü gitmiş.
- **Riskli gruplar:** fiber internet kullananlar (%42), elektronik çek ile ödeyenler (%45), teknik destek ve online güvenlik hizmeti almayanlar.
- **Müşterilik süresi:** gidenlerin medyan süresi 10 ay, kalanlarınki 38 ay (korelasyon -0.35).
- **Cinsiyet** neredeyse hiçbir şey söylemiyor (gruplar arası fark %1).
- `tenure` ile `TotalCharges` birbirine çok bağlı (korelasyon 0.83), çünkü toplam ödeme kabaca ay sayısı x aylık ücret.
- Aykırı değer bulunmadı.

Bunlar ilişkidir, sebep değildir. Fiber müşterisinin daha çok gitmesi fiberin kötü olduğunu değil, belki sadece daha pahalı olduğunu gösterebilir.

## 3. Ne yapıldı ve neden

```
ham veri -> temizleme -> ön işleme -> model -> değerlendirme -> API -> Docker
```

| Adım | Dosya | Ne yapar | Neden |
|---|---|---|---|
| Temizleme | `src/data.py` | `TotalCharges` sayıya çevrilir, boşlar 0 yapılır, `customerID` atılır. Hatalı değerde işlem durur | Aynı fonksiyon hem eğitimde hem API'de kullanılır, böylece iki taraf veriyi farklı işlemez. Bozuk veri sessizce düzeltilmez, hata verilir |
| Ön işleme | `src/features.py` | Sayısal sütunlar ölçeklenir, kategorik sütunlar 0/1 sütunlarına çevrilir (19 sütun -> 46 girdi) | Model sayıyla çalışır. Ölçekleme sadece eğitim verisinden öğrenilir, böylece test verisinden bilgi sızmaz |
| Eğitim | `src/train.py` | Ön işleme + model tek bir Pipeline olarak eğitilir ve kaydedilir | API ham veriyi gönderebilir, dönüşümleri model kendisi yapar |
| Değerlendirme | `src/evaluate.py` | Modeller karşılaştırılır, karar stratejileri iş değeriyle ölçülür | Veri dengesiz olduğu için sadece accuracy yeterli bir ölçü değildir |
| İş kuralları | `src/business.py` | Müşteri değeri ve "ara / arama" kuralı | Hem değerlendirme hem API aynı kuralı kullanır |
| Servis | `api/main.py` | FastAPI ile `/health` ve `/predict` | Başka sistemler modeli HTTP üzerinden kullanabilir |
| Paketleme | `Dockerfile` | Servis, model dahil bir Docker imajına konur | Her ortamda aynı şekilde çalışır |

## 4. Model ve eğitim

**Veri bölme:** %80 eğitim (5634 müşteri), %20 test (1409 müşteri). Bölme sırasında gitme oranı iki tarafta da korunur (`stratify`).
Test verisi yalnızca en sonda, tek kez kullanılır.

**Karşılaştırılan modeller:** 5 katlı çapraz doğrulama ile, sadece eğitim verisi üzerinde.

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| **Logistic Regression** | 0.846 | 0.662 |
| Random Forest | 0.845 | 0.661 |
| Gradient Boosting | 0.833 | 0.645 |

- **ROC-AUC:** modelin gidecek bir müşteriye, kalacak bir müşteriden daha yüksek risk skoru verme olasılığı. 0.5 şans, 1.0 mükemmel.
- **PR-AUC:** dengesiz veride gidenleri bulma başarısını daha dürüst gösterir.

**Seçilen model: Logistic Regression.** Üç model arasında anlamlı bir fark çıkmadı, bu durumda basit, hızlı ve
yorumlanabilir olan tercih edildi. Not: Random Forest ve Gradient Boosting'e hiperparametre ayarı yapılmadı.

## 5. Sonuçlar

Aşağıdaki sonuçlar eğitimde hiç kullanılmamış test setindedir.

**Model kalitesi:** ROC-AUC 0.842, PR-AUC 0.634.

**Accuracy neden tek başına yeterli değil?** "Kimse gitmez" diyen bir model %73.5 accuracy alır
ama gidenlerin hiçbirini yakalayamaz (recall 0.000).

**En riskli 100 müşteri:** Modelin en riskli bulduğu 100 müşteriden **74'ü** gerçekten gitti.
Rastgele 100 müşteri seçilseydi yaklaşık 27'si gidecekti.

**Karar stratejileri:**

| Strateji | Aranan müşteri | Precision | Recall | Kâr (varsayımlarla) |
|---|---|---|---|---|
| Herkesi ara | 1409 | 0.265 | 1.000 | 27.524 |
| Olasılık >= 0.50 | 318 | 0.657 | 0.559 | 43.271 |
| Olasılık >= 0.27 (kâr için seçilmiş eşik) | 569 | 0.515 | 0.783 | 52.137 |
| **Müşteri başına beklenen kâr** | 637 | 0.471 | 0.802 | **53.208** |

- **Precision:** "gidecek" dediklerimizin kaçı gerçekten gitti. **Recall:** gidenlerin kaçını yakaladık.
- Beklenen kâr kuralı: `gitme olasılığı x ikna olma ihtimali x müşteri değeri > arama maliyeti` ise müşteri aranır.
  Müşteri değeri, müşterinin kendi aylık ücretinden hesaplanır, yani her müşteri için farklıdır.
- Bu kuralın ayarlanmış sabit eşiğe üstünlüğü yalnızca yaklaşık %2'dir. Bu test seti için küçük bir farktır.
  Asıl avantajı, ayrıca eşik ayarı gerektirmemesidir.

![Değerlendirme grafikleri](reports/evaluation.png)

## 6. Sistem nasıl çalışıyor

```
CRM ── POST /predict ──> şema doğrulama ──> clean() ──> model ──> { olasılık, ara / arama }
                              │
                       hatalı veri -> 422 ve açıklama
```

**Örnek istek:**
```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "gender":"Female","SeniorCitizen":0,"Partner":"No","Dependents":"No","tenure":2,
  "PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic",
  "OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No",
  "StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month",
  "PaperlessBilling":"Yes","PaymentMethod":"Electronic check",
  "MonthlyCharges":85.5,"TotalCharges":171.0}'
```
**Cevap:** `{"churn_probability": 0.6268, "call_customer": true}`

Yeni, aylık sözleşmeli, fiber internetli ve elektronik çek ile ödeyen bu müşteri %62.7 riskli bulunur ve aranır.
İki yıllık sözleşmeli, 5 yıllık bir müşteri ise yaklaşık %2.3 çıkar ve aranmaz.

- Eksik alan, sayı yerine metin, bilinmeyen kategori ya da negatif değer gönderilirse `422` hatası ve hangi alanın hatalı olduğu döner.
- Servis `app` adlı normal bir kullanıcıyla çalışır, root yetkisi yoktur.
- `GET /health` servisin ayakta olup olmadığını söyler.

## 7. Varsayımlar ve sınırlar

- **Kâr hesabındaki üç sayı gerçek değil, örnek varsayımdır:**
  arama maliyeti 50, ikna olma ihtimali %30, kurtarılan müşterinin 12 ay daha kalacağı.
  Gerçek bir şirkette bunlar finans, operasyon ve geçmiş kampanya sonuçlarından (A/B testi) gelir.
  Sonucu en çok etkileyen sayı ikna olma ihtimalidir ve bu veri setinde ölçülemez.
  Örneğin ikna ihtimali %10 ve arama maliyeti 100 olduğunda kâr neredeyse sıfıra düşer.
- Veri tek bir döneme aittir. Zaman içinde müşteri davranışı değişirse model bozulur, bu projede izleme yoktur.
- Bölme tek seferliktir, sonuçlar belli bir şansa bağlıdır. Fold'lar arası sapma yaklaşık ±0.023 PR-AUC'dir.
- Model seçiminde farklar küçüktür, "Logistic Regression kesin en iyi" denemez.
- API'deki kategori listesi sabittir. Veride yeni bir ödeme yöntemi çıkarsa şema güncellenmelidir.
- Proje, yeni bir veriyle (örneğin şikayet kayıtları, kullanım verisi) en çok gelişebilecek durumdadır. Mevcut sütunlarla skor tavana yakındır.

## 8. Çalıştırma

```bash
cd 01_churn_project
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

python -m src.train          # modeli eğitir, models/model.joblib dosyasını üretir
python -m src.evaluate       # karşılaştırma ve kâr raporunu basar
python -m pytest -q          # testler (18 adet)
uvicorn api.main:app --port 8000     # API, tarayıcıda localhost:8000/docs
```

**Docker ile:**
```bash
docker build -t churn-api:1 .
docker run -d --name churn -p 8000:8000 churn-api:1
curl localhost:8000/health
```
Model, imajın içinde build sırasında eğitilir.

## 9. Klasör yapısı

```
01_churn_project/
├── data/telco_churn.csv        ham veri
├── notebooks/01_eda.ipynb      veri keşfi
├── src/
│   ├── data.py                 yükleme, temizleme, doğrulama, bölme
│   ├── features.py             ön işleme
│   ├── train.py                eğitim ve model kaydı
│   ├── evaluate.py             model karşılaştırma ve kâr analizi
│   └── business.py             müşteri değeri ve karar kuralı
├── api/main.py                 FastAPI servisi
├── tests/                      pytest testleri
├── reports/evaluation.png      değerlendirme grafikleri
├── Dockerfile
├── requirements.txt            canlı bağımlılıklar (sürümler sabit)
└── requirements-dev.txt        geliştirme bağımlılıkları
```
