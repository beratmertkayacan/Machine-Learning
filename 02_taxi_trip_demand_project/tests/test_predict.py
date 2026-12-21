from datetime import date, timedelta

import joblib
import psycopg
import pytest

from src.db import connect
from src.predict import run
from src.train import MODEL_PATH, train

DAY = date(2024, 3, 15)


@pytest.fixture(scope="module")
def bundle():
    try:
        connect().close()
    except psycopg.OperationalError:
        pytest.skip("PostgreSQL çalışmıyor (docker compose up -d)")
    if not MODEL_PATH.exists():
        train()
    return joblib.load(MODEL_PATH)


def rows_for(day):
    with connect() as conn:
        return conn.execute(
            "SELECT count(*), count(*) FILTER (WHERE predicted_trips_p90 < predicted_trips), "
            "count(*) FILTER (WHERE predicted_trips < 0) FROM analytics.predictions "
            "WHERE pickup_hour >= %s AND pickup_hour < %s", (day, day + timedelta(days=1))).fetchone()


def test_running_twice_does_not_duplicate(bundle):
    run(DAY, bundle)
    run(DAY, bundle)
    assert rows_for(DAY)[0] == 24 * 263


def test_p90_is_not_below_mean_and_nothing_is_negative(bundle):
    run(DAY, bundle)
    _, p90_below_mean, negative = rows_for(DAY)
    assert p90_below_mean == 0
    assert negative == 0


def test_day_without_features_fails_and_writes_nothing(bundle):
    missing = date(2030, 1, 1)
    with pytest.raises(ValueError):
        run(missing, bundle)
    assert rows_for(missing)[0] == 0
