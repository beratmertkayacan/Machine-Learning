-- raw.yellow_trips -> staging.yellow_trips_clean
-- Amaç: talep tahmini için "gerçekten gerçekleşmiş" yolculukları ayırmak.
-- Ham veri değiştirilmez, kurallar sadece bu tabloyu üretir. Tekrar çalıştırılabilir.
-- Çalıştırma: ./run_sql.sh sql/transform/01_clean_trips.sql   (veri aralığı run_sql.sh içindeki START_DATE ve END_DATE)

DROP TABLE IF EXISTS staging.yellow_trips_clean;

CREATE TABLE staging.yellow_trips_clean AS
SELECT
    tpep_pickup_datetime    AS pickup_at,
    tpep_dropoff_datetime   AS dropoff_at,
    pulocationid            AS pickup_zone_id,
    dolocationid            AS dropoff_zone_id,
    passenger_count,                          -- NULL olabilir, talep için kullanılmıyor
    trip_distance,
    fare_amount,
    total_amount,
    payment_type,
    round(extract(epoch FROM tpep_dropoff_datetime - tpep_pickup_datetime) / 60) AS trip_minutes
FROM raw.yellow_trips
WHERE
    -- Kural 1: Yolculuk veri aralığında olmalı, dışındaki tarihler hatalı kayıt (2002, 2008, komşu aylar)
    tpep_pickup_datetime >= :'start_date' AND tpep_pickup_datetime < :'end_date'
    -- Kural 2: Bitiş başlangıçtan sonra olmalı ve yolculuk 3 saati geçmemeli (p99.9 = 116 dk)
    AND tpep_dropoff_datetime > tpep_pickup_datetime
    AND tpep_dropoff_datetime - tpep_pickup_datetime <= interval '3 hours'
    -- Kural 3: Ücret pozitif olmalı. Negatif/sıfır ücretler iade ve anlaşmazlık kayıtları, aynı yolculuk iki kez sayılır
    --          Üst sınır 500 dolar (p99.99 = 298, üstü giriş hatası)
    AND fare_amount > 0 AND fare_amount <= 500
    -- Kural 4: Mesafe negatif olamaz, 100 milden uzun yolculuk giriş hatası (p99.99 = 55 mil)
    AND trip_distance >= 0 AND trip_distance <= 100
    -- Kural 5: Talep bölge bazında sayıldığı için alınış bölgesi bilinmeli (264 = Unknown, 265 = Outside of NYC)
    AND pulocationid NOT IN (264, 265);

-- Tahminler pickup_at ve bölgeye göre filtrelendiği için sonraki adımlarda bu iki alan kullanılacak
ANALYZE staging.yellow_trips_clean;
