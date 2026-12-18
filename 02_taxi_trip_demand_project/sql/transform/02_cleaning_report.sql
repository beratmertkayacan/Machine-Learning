-- Her kuralın ham veride kaç satırı ihlal ettiğini gösterir (kurallar birbiriyle kesişebilir)
-- Çalıştırma: docker exec -i taxi-db psql -U taxi -d taxi < sql/transform/02_cleaning_report.sql

SELECT 'Kural 1: tarih Ocak-Mart 2024 dışı' AS kural, count(*) AS ihlal_eden_satir
FROM raw.yellow_trips
WHERE NOT (tpep_pickup_datetime >= '2024-01-01' AND tpep_pickup_datetime < '2024-04-01')
UNION ALL
SELECT 'Kural 2: süre geçersiz (<=0 veya >3 saat)', count(*)
FROM raw.yellow_trips
WHERE NOT (tpep_dropoff_datetime > tpep_pickup_datetime
           AND tpep_dropoff_datetime - tpep_pickup_datetime <= interval '3 hours')
UNION ALL
SELECT 'Kural 3: ücret geçersiz (<=0 veya >500)', count(*)
FROM raw.yellow_trips
WHERE NOT (fare_amount > 0 AND fare_amount <= 500)
UNION ALL
SELECT 'Kural 4: mesafe geçersiz (<0 veya >100 mil)', count(*)
FROM raw.yellow_trips
WHERE NOT (trip_distance >= 0 AND trip_distance <= 100)
UNION ALL
SELECT 'Kural 5: alınış bölgesi bilinmiyor (264, 265)', count(*)
FROM raw.yellow_trips
WHERE pulocationid IN (264, 265);

-- Özet: ham veriden temiz veriye
SELECT
    (SELECT count(*) FROM raw.yellow_trips)              AS ham_satir,
    (SELECT count(*) FROM staging.yellow_trips_clean)    AS temiz_satir,
    (SELECT count(*) FROM raw.yellow_trips) - (SELECT count(*) FROM staging.yellow_trips_clean) AS elenen,
    round(100.0 * (1 - (SELECT count(*) FROM staging.yellow_trips_clean)::numeric
                       / (SELECT count(*) FROM raw.yellow_trips)), 2) AS elenen_yuzde;
