import pandas as pd
import psycopg
import pytest

from src.db import connect


@pytest.fixture(scope="module")
def conn():
    try:
        connection = connect()
    except psycopg.OperationalError:
        pytest.skip("PostgreSQL çalışmıyor (docker compose up -d)")
    yield connection
    connection.close()


def scalar(conn, sql):
    return conn.execute(sql).fetchone()[0]


def test_no_rows_lost(conn):
    assert scalar(conn, "SELECT count(*) FROM analytics.demand_features") == scalar(
        conn, "SELECT count(*) FROM analytics.hourly_demand"
    )


@pytest.mark.parametrize("hours,column", [(24, "trips_lag_24"), (168, "trips_lag_168"), (336, "trips_lag_336")])
def test_lag_equals_trips_of_earlier_hour(conn, hours, column):
    # Her satırdaki lag değeri, tam N saat önceki satırın gerçek talebi olmalı
    wrong = scalar(conn, f"""
        SELECT count(*) FROM analytics.demand_features f
        JOIN analytics.hourly_demand h
          ON h.pickup_zone_id = f.pickup_zone_id AND h.pickup_hour = f.pickup_hour - interval '{hours} hours'
        WHERE f.{column} IS DISTINCT FROM h.trips""")
    assert wrong == 0


def test_history_columns_are_empty_at_start(conn):
    # İlk 168 saatte geçen hafta, ilk 336 saatte 2 hafta önce bilinemez
    assert scalar(conn, "SELECT count(*) FROM analytics.demand_features WHERE trips_lag_168 IS NULL") == 263 * 168
    assert scalar(conn, "SELECT count(*) FROM analytics.demand_features WHERE trips_lag_336 IS NULL") == 263 * 336


def test_weekly_average_matches_pandas(conn):
    # SQL'deki pencere hesabı, notebook'ta denenen pandas hesabıyla aynı sonucu vermeli
    rows = conn.execute("SELECT pickup_hour, trips, avg_week_ending_24h_ago FROM analytics.demand_features "
                        "WHERE pickup_zone_id = 132 ORDER BY pickup_hour").fetchall()
    sql_df = pd.DataFrame(rows, columns=["pickup_hour", "trips", "avg_week_ending_24h_ago"])
    expected = sql_df["trips"].shift(24).rolling(168).mean()
    pd.testing.assert_series_equal(sql_df["avg_week_ending_24h_ago"].astype(float), expected, check_names=False)


def flags(conn, hour):
    return conn.execute(
        "SELECT is_holiday, holiday_lag_168, holiday_lag_336 FROM analytics.demand_features "
        "WHERE pickup_zone_id = 132 AND pickup_hour = %s", (hour,)).fetchone()


def test_holiday_flags_on_known_days(conn):
    # Beklentiler elle yazıldı. MLK Günü (15 Ocak) seçildi: komşu günler tatil değil,
    # bu yüzden 1 gün kayan bir hata da yakalanır (ardışık tatillerin yanında yakalanmaz)
    assert flags(conn, "2024-01-15 18:00") == (True, False, True)    # 14 gün önce 1 Ocak (Yılbaşı)
    assert flags(conn, "2024-01-22 18:00") == (False, True, False)
    assert flags(conn, "2024-01-29 18:00") == (False, False, True)
    assert flags(conn, "2024-02-07 18:00") == (False, False, False)   # sıradan bir Çarşamba
