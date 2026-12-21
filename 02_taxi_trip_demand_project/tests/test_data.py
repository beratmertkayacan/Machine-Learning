import psycopg
import pytest

from src.data import FEATURES, load_features, split_by_time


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
    assert splits[0]["pickup_hour"].min().strftime("%Y-%m-%d") == "2024-01-15"
