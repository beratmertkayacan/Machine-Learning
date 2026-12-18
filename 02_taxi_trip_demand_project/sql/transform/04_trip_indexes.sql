-- staging.yellow_trips_clean için indeks.
-- Analistler genelde "şu bölgede, şu gün" diye soru sorar. İndeks yoksa Postgres 9.3 milyon satırın hepsine bakar.
-- Sütun sırası önemli: önce eşitlikle aranan (bölge), sonra aralıkla aranan (zaman).
-- Çalıştırma: docker exec -i taxi-db psql -U taxi -d taxi < sql/transform/04_trip_indexes.sql

CREATE INDEX IF NOT EXISTS idx_trips_clean_zone_time
    ON staging.yellow_trips_clean (pickup_zone_id, pickup_at);

ANALYZE staging.yellow_trips_clean;
