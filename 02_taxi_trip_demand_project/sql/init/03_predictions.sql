-- Günlük batch job'ın (src/predict.py) yazdığı tahminler.
-- Diğer analytics tablolarından farkı: boru hattı her çalıştığında silinmez, tahmin geçmişi birikir.
-- Bu yüzden DROP yoktur, tekrar çalıştırmak güvenlidir.
-- Var olan bir veritabanında bir kez: ./run_sql.sh sql/init/03_predictions.sql

CREATE TABLE IF NOT EXISTS analytics.predictions (
    pickup_hour          TIMESTAMP        NOT NULL,
    pickup_zone_id       INTEGER          NOT NULL,
    predicted_trips      DOUBLE PRECISION NOT NULL,   -- ortalama tahmin (model ve 2 hafta ortalamasının karışımı)
    predicted_trips_p90  DOUBLE PRECISION NOT NULL,   -- talebin %90 ihtimalle aşmayacağı değer (kapasite planı için)
    model_version        TEXT             NOT NULL,   -- hangi modelin ürettiği (geriye dönük izleme için)
    created_at           TIMESTAMPTZ      NOT NULL DEFAULT now(),
    PRIMARY KEY (pickup_hour, pickup_zone_id)
);
