"""Günlük batch skorlama: bir günün 24 saati x tüm bölgeler için tahmin üretir ve analytics.predictions'a yazar.

Kullanım:
    python -m src.predict                         # yarın (cron her gece bunu çalıştırır)
    python -m src.predict 2024-03-15              # tek gün
    python -m src.predict 2024-03-01 2024-03-31   # geçmiş günleri sırayla yeniden üretme (backfill)
"""
import argparse
import logging
from datetime import date, timedelta

import joblib
import numpy as np
import pandas as pd

from src.data import FEATURES
from src.db import connect
from src.train import MODEL_PATH, predict

log = logging.getLogger("predict")


def load_day(conn, day):
    # Hedef sütun (trips) bilerek okunmaz: tahmin anında o günün gerçek talebi bilinmez
    cur = conn.execute(
        f"SELECT pickup_hour, pickup_zone_id, {', '.join(FEATURES)} FROM analytics.demand_features "
        "WHERE pickup_hour >= %s AND pickup_hour < %s ORDER BY pickup_hour, pickup_zone_id",
        (day, day + timedelta(days=1)),
    )
    df = pd.DataFrame(cur.fetchall(), columns=[col.name for col in cur.description])
    df[FEATURES] = df[FEATURES].astype(float)
    return df


def run(day, bundle):
    with connect() as conn:
        df = load_day(conn, day)
        n_zones = conn.execute("SELECT count(*) FROM raw.taxi_zones WHERE locationid NOT IN (264, 265)").fetchone()[0]
        # Eksik veriyle sessizce yarım tahmin yazmaktansa durmak daha güvenli
        if len(df) != 24 * n_zones:
            raise ValueError(f"{day}: {len(df)} satır var, {24 * n_zones} bekleniyordu (özellik tablosu bu günü içermiyor)")
        if df[FEATURES].isna().any().any():
            raise ValueError(f"{day}: özelliklerde boş değer var")

        mean = predict(bundle["mean"], df)
        p90 = np.maximum(bundle["p90"].predict(df[FEATURES]), mean)   # üst sınır ortalamanın altına düşmesin
        rows = [
            (hour, int(zone), float(m), float(p), bundle["version"])
            for hour, zone, m, p in zip(df["pickup_hour"], df["pickup_zone_id"], mean, p90)
        ]

        # Idempotent yazma: önce o günün eski tahminleri silinir, tek işlem (transaction) içinde yenisi yazılır
        with conn.transaction():
            conn.execute("DELETE FROM analytics.predictions WHERE pickup_hour >= %s AND pickup_hour < %s",
                         (day, day + timedelta(days=1)))
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO analytics.predictions "
                    "(pickup_hour, pickup_zone_id, predicted_trips, predicted_trips_p90, model_version) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    rows,
                )
    log.info("%s: %d tahmin yazıldı, toplam beklenen yolculuk %.0f (p90 %.0f)", day, len(rows), mean.sum(), p90.sum())
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description="Günlük talep tahmini")
    parser.add_argument("start", nargs="?", type=date.fromisoformat, default=date.today() + timedelta(days=1))
    parser.add_argument("end", nargs="?", type=date.fromisoformat)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    bundle = joblib.load(MODEL_PATH)
    log.info("model: %s", bundle["version"])
    day = args.start
    while day <= (args.end or args.start):
        run(day, bundle)
        day += timedelta(days=1)


if __name__ == "__main__":
    main()
