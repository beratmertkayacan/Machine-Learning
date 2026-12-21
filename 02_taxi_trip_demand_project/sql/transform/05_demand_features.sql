-- analytics.hourly_demand -> analytics.demand_features
-- Her satır: bir bölge ve saat için hedef (trips) ve o saati tahmin ederken bilinen özellikler.
-- Tahmin her gece 00:00'da bir sonraki gün için yapılır, bu yüzden tüm geçmiş değerler en az 24 saat geridedir.
-- Seçim gerekçesi: notebooks/02_feature_experiments.ipynb
-- Tatil bayrakları raw.holidays tablosundan gelir (00_holidays.sql önce çalışmalı).
-- Çalıştırma: ./run_sql.sh sql/transform/05_demand_features.sql

DROP TABLE IF EXISTS analytics.demand_features;

CREATE TABLE analytics.demand_features AS
SELECT
    pickup_hour,
    pickup_zone_id,
    trips,                                                            -- tahmin edilecek değer (hedef)
    extract(hour FROM pickup_hour)::int          AS hour_of_day,
    extract(isodow FROM pickup_hour)::int        AS day_of_week,      -- 1 = Pazartesi, 7 = Pazar
    extract(isodow FROM pickup_hour) >= 6        AS is_weekend,
    -- Tatil bayrakları: model 'bu gün olağan değil' ve 'lag değeri olağan olmayan bir güne ait' bilgisini alır
    h0.holiday_date IS NOT NULL                  AS is_holiday,
    h7.holiday_date IS NOT NULL                  AS holiday_lag_168,   -- geçen hafta aynı gün tatildi
    h14.holiday_date IS NOT NULL                 AS holiday_lag_336,   -- 2 hafta önce aynı gün tatildi
    lag(trips, 24)  OVER by_zone                 AS trips_lag_24,     -- dün aynı saat
    lag(trips, 168) OVER by_zone                 AS trips_lag_168,    -- geçen hafta aynı saat
    lag(trips, 336) OVER by_zone                 AS trips_lag_336,    -- 2 hafta önce aynı saat
    -- Tahminden 24 saat öncesine kadar olan son 168 saatin ortalaması (bölgenin ölçeği).
    -- 168 saatlik geçmiş yoksa boş bırakılır, aksi halde ilk satırlar eksik pencerenin ortalamasını alır.
    CASE WHEN count(*) OVER last_week = 168 THEN avg(trips) OVER last_week END AS avg_week_ending_24h_ago
FROM analytics.hourly_demand d
LEFT JOIN raw.holidays h0  ON h0.holiday_date  = d.pickup_hour::date
LEFT JOIN raw.holidays h7  ON h7.holiday_date  = d.pickup_hour::date - 7
LEFT JOIN raw.holidays h14 ON h14.holiday_date = d.pickup_hour::date - 14
WINDOW
    by_zone   AS (PARTITION BY pickup_zone_id ORDER BY pickup_hour),
    last_week AS (PARTITION BY pickup_zone_id ORDER BY pickup_hour ROWS BETWEEN 191 PRECEDING AND 24 PRECEDING);

ALTER TABLE analytics.demand_features ADD PRIMARY KEY (pickup_hour, pickup_zone_id);
ANALYZE analytics.demand_features;
