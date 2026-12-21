import pandas as pd
import psycopg
import pytest

from src.data import FEATURES, load_features, split_by_time
from src.db import connect


@pytest.fixture(scope="module")
def splits():
    try:
        df = load_features()
    except psycopg.OperationalError:
        pytest.skip("PostgreSQL çalışmıyor (docker compose up -d)")
    return df, *split_by_time(df)


def test_no_missing_features(splits):
    df = splits[0]
    assert not df[FEATURES].isna().any().any()


def test_splits_are_in_time_order_without_overlap(splits):
    _, train, valid, test = splits
    assert train["pickup_hour"].max() < valid["pickup_hour"].min()
    assert valid["pickup_hour"].max() < test["pickup_hour"].min()


def test_splits_cover_all_rows(splits):
    df, train, valid, test = splits
    assert len(train) + len(valid) + len(test) == len(df)


def test_first_two_weeks_are_dropped(splits):
    # Özellik tablosundaki ilk saatten tam 14 gün sonrası eğitimin ilk saati olmalı
    with connect() as conn:
        first_hour = conn.execute("SELECT min(pickup_hour) FROM analytics.hourly_demand").fetchone()[0]
    assert splits[0]["pickup_hour"].min() == first_hour + pd.Timedelta(days=14)


def test_validation_is_february_and_test_is_march(splits):
    # Beklenen tarihler koddaki sabitten değil, testin adından gelir
    _, _, valid, test = splits
    assert valid["pickup_hour"].min() == pd.Timestamp("2024-02-01 00:00")
    assert valid["pickup_hour"].max() == pd.Timestamp("2024-02-29 23:00")
    assert test["pickup_hour"].min() == pd.Timestamp("2024-03-01 00:00")
    assert test["pickup_hour"].max() == pd.Timestamp("2024-03-31 23:00")
