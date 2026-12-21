import pandas as pd

from src.db import connect

FEATURES = [
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "is_holiday",
    "holiday_lag_168",
    "holiday_lag_336",
    "trips_lag_24",
    "trips_lag_168",
    "trips_lag_336",
    "avg_week_ending_24h_ago",
]
TARGET = "trips"

# Zaman bazlı bölme sınırları (bu tarihin kendisi sonraki parçaya girer)
# Eğitim: veri başlangıcından 31 Ocak'a (ilk 14 gün özelliksiz olduğu için atılır), doğrulama: Şubat, test: Mart
VALID_START = "2024-02-01"
TEST_START = "2024-03-01"


def load_features():
    with connect() as conn:
        cur = conn.execute("SELECT * FROM analytics.demand_features ORDER BY pickup_hour, pickup_zone_id")
        df = pd.DataFrame(cur.fetchall(), columns=[col.name for col in cur.description])
    df[FEATURES] = df[FEATURES].astype(float)   # NULL değerler NaN olur
    # İlk 14 günde geçmiş değerler yok. Canlıda özellikler hiç boş gelmeyeceği için bu satırlar eğitime girmez
    return df.dropna(subset=FEATURES).reset_index(drop=True)


def split_by_time(df):
    train = df[df["pickup_hour"] < VALID_START]
    valid = df[(df["pickup_hour"] >= VALID_START) & (df["pickup_hour"] < TEST_START)]
    test = df[df["pickup_hour"] >= TEST_START]
    return train, valid, test
