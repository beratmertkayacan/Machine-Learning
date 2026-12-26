import pandas as pd
import pytest

from src.features import build_features


def transactions(rows):
    df = pd.DataFrame(rows, columns=["card_id", "timestamp", "amount", "merchant_id", "mcc"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.assign(transaction_id=range(len(df)), channel="online", errors="", is_fraud=0)


@pytest.fixture
def features():
    # Beklenen değerler elle hesaplandı
    return build_features(transactions([
        (1, "2015-01-01 10:00", 100.0, 5, 50),
        (1, "2015-01-01 10:30", 50.0, 5, 50),
        (2, "2015-01-01 10:40", 10.0, 5, 50),    # başka bir kart
        (1, "2015-01-01 11:00", -20.0, 6, 50),   # iade
        (1, "2015-01-02 10:30", 300.0, 5, 60),
    ]))


def test_first_transaction_of_a_card_has_no_history(features):
    for row in (0, 2):
        first = features.loc[row]
        assert pd.isna(first["hours_since_last"]) and pd.isna(first["amount_ratio"])
        assert first["count_24h"] == 0
        assert first["new_merchant"] == 1


def test_history_uses_only_earlier_transactions(features):
    second = features.loc[1]
    assert second["hours_since_last"] == 0.5
    assert second["count_1h"] == 1
    assert second["spent_24h"] == 100.0
    assert second["amount_ratio"] == 0.5
    assert second["new_merchant"] == 0


def test_window_excludes_exactly_one_hour_and_one_day_ago(features):
    assert features.loc[3, "count_1h"] == 1     # 10:00 tam 1 saat önce, sayılmaz
    assert features.loc[4, "count_24h"] == 1    # 10:30 tam 24 saat önce, yalnızca 11:00 kalır


def test_refund_is_not_counted_as_spending(features):
    last = features.loc[4]
    assert last["spent_24h"] == 0.0
    assert last["amount_ratio"] == 6.0          # 300 / ((100 + 50 + 0) / 3)
    assert last["new_merchant"] == 0
    assert last["new_mcc"] == 1
