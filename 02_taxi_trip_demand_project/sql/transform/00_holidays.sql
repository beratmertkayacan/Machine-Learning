-- Elle tutulan referans tablo: tatil ve tatil sezonu günleri (raw.taxi_zones gibi).
-- Kural: sadece resmi tatiller ve tatil sezonu günleri girer. Sevgililer Günü, Cadılar Bayramı gibi
-- etkinlik günleri girmez: bunları doğrulama sonucuna bakıp eklemek skoru yapay olarak iyileştirir.
-- Boru hattında ilk çalışan dosyadır, özellik tablosu (05) bu tabloya bağlıdır.
-- Çalıştırma: ./run_sql.sh sql/transform/00_holidays.sql

DROP TABLE IF EXISTS raw.holidays;

CREATE TABLE raw.holidays (
    holiday_date  DATE PRIMARY KEY,
    name          TEXT NOT NULL
);

INSERT INTO raw.holidays (holiday_date, name) VALUES
    ('2023-10-09', 'Columbus Day'),
    ('2023-11-10', 'Veterans Day (observed)'),
    ('2023-11-22', 'Thanksgiving Eve'),
    ('2023-11-23', 'Thanksgiving'),
    ('2023-11-24', 'Day after Thanksgiving'),
    ('2023-12-24', 'Christmas Eve'),
    ('2023-12-25', 'Christmas'),
    ('2023-12-26', 'Year-end week'),
    ('2023-12-27', 'Year-end week'),
    ('2023-12-28', 'Year-end week'),
    ('2023-12-29', 'Year-end week'),
    ('2023-12-30', 'Year-end week'),
    ('2023-12-31', 'New Year''s Eve'),
    ('2024-01-01', 'New Year''s Day'),
    ('2024-01-15', 'Martin Luther King Jr. Day'),
    ('2024-02-19', 'Presidents'' Day');
