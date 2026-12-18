-- Ham veri kaynağa sadık tutulur, temizleme staging katmanında yapılır.
-- source_file ve loaded_at: her satırın hangi dosyadan ve ne zaman geldiğini izlemek için.
CREATE TABLE raw.yellow_trips (
    vendorid                INTEGER,
    tpep_pickup_datetime    TIMESTAMP,
    tpep_dropoff_datetime   TIMESTAMP,
    passenger_count         BIGINT,
    trip_distance           DOUBLE PRECISION,
    ratecodeid              BIGINT,
    store_and_fwd_flag      TEXT,
    pulocationid            INTEGER,
    dolocationid            INTEGER,
    payment_type            BIGINT,
    fare_amount             DOUBLE PRECISION,
    extra                   DOUBLE PRECISION,
    mta_tax                 DOUBLE PRECISION,
    tip_amount              DOUBLE PRECISION,
    tolls_amount            DOUBLE PRECISION,
    improvement_surcharge   DOUBLE PRECISION,
    total_amount            DOUBLE PRECISION,
    congestion_surcharge    DOUBLE PRECISION,
    airport_fee             DOUBLE PRECISION,
    source_file             TEXT NOT NULL,
    loaded_at               TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE raw.taxi_zones (
    locationid     INTEGER,
    borough        TEXT,
    zone           TEXT,
    service_zone   TEXT
);
