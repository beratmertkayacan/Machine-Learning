-- staging.yellow_trips_clean -> analytics.hourly_demand
-- Her satır: bir bölgede bir saatte kaç yolculuk başladı.
-- Hiç yolculuk olmayan bölge-saatler de 0 olarak yazılır. Zaman serisi özellikleri (geçen hafta aynı saat gibi)
-- için aralıklarda boşluk olmaması gerekir.
-- Çalıştırma: docker exec -i taxi-db psql -U taxi -d taxi < sql/transform/03_hourly_demand.sql

DROP TABLE IF EXISTS analytics.hourly_demand;

CREATE TABLE analytics.hourly_demand AS
WITH hours AS (
    SELECT generate_series(timestamp '2024-01-01 00:00', timestamp '2024-03-31 23:00', interval '1 hour') AS pickup_hour
),
zones AS (
    SELECT locationid AS pickup_zone_id
    FROM raw.taxi_zones
    WHERE locationid NOT IN (264, 265)
),
counts AS (
    SELECT date_trunc('hour', pickup_at) AS pickup_hour, pickup_zone_id, count(*) AS trips
    FROM staging.yellow_trips_clean
    GROUP BY 1, 2
)
SELECT h.pickup_hour, z.pickup_zone_id, coalesce(c.trips, 0) AS trips
FROM hours h
CROSS JOIN zones z
LEFT JOIN counts c USING (pickup_hour, pickup_zone_id);

-- Bir bölge-saat çifti sadece bir kez olmalı. Anahtar bunu garanti eder ve aramaları hızlandırır.
ALTER TABLE analytics.hourly_demand ADD PRIMARY KEY (pickup_hour, pickup_zone_id);
ANALYZE analytics.hourly_demand;
