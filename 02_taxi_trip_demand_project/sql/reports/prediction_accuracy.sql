-- Yazılan tahminlerin, sonradan gerçekleşen talebe göre doğruluğu (izleme raporu).
-- Gerçek talep tahminden sonra öğrenilir: bu rapor geçmiş günler için anlamlıdır.
-- p90_kapsama: gerçek talebin p90 tahminini aşmadığı saatlerin oranı, 0.90 civarı beklenir.
-- Çalıştırma: ./run_sql.sh sql/reports/prediction_accuracy.sql

-- Gün bazında
SELECT
    p.pickup_hour::date                                                           AS gun,
    sum(h.trips)                                                                  AS gercek,
    round(sum(p.predicted_trips))                                                 AS tahmin,
    round((sum(abs(h.trips - p.predicted_trips)) / sum(h.trips))::numeric, 3)     AS wape,
    round(avg((h.trips <= p.predicted_trips_p90)::int)::numeric, 3)               AS p90_kapsama
FROM analytics.predictions p
JOIN analytics.hourly_demand h USING (pickup_hour, pickup_zone_id)
GROUP BY 1
ORDER BY 1;

-- Tüm dönem
SELECT
    min(p.pickup_hour::date)                                                      AS ilk_gun,
    max(p.pickup_hour::date)                                                      AS son_gun,
    round((sum(abs(h.trips - p.predicted_trips)) / sum(h.trips))::numeric, 4)     AS wape,
    round(avg((h.trips <= p.predicted_trips_p90)::int)::numeric, 3)               AS p90_kapsama,
    string_agg(DISTINCT p.model_version, ', ')                                    AS model_surumu
FROM analytics.predictions p
JOIN analytics.hourly_demand h USING (pickup_hour, pickup_zone_id);
