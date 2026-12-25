import pandas as pd
import pytest

from src.data import CLEAN_PATH, clean, load_data, validate


@pytest.fixture
def raw():
    # Zaman sırası bilerek karışık: 2 numaralı işlem en eski
    return pd.DataFrame({
        "id": [1, 2, 3],
        "date": ["2015-01-02 10:00:00", "2015-01-01 09:00:00", "2015-01-03 08:00:00"],
        "card_id": [10, 10, 11],
        "merchant_id": [5, 6, 7],
        "amount": ["$14.57", "$-77.00", "$1200.00"],
        "use_chip": ["Swipe Transaction", "Online Transaction", "Chip Transaction"],
        "merchant_state": ["CA", None, "NY"],
        "mcc": [5411, 5812, 5732],
        "errors": [None, "Bad CVV", None],
    })


LABELS = {1: "No", 2: "Yes"}   # 3 numaralı işlemin etiketi yok


def test_clean_converts_values_and_sorts_by_time(raw):
    df = clean(raw, LABELS)
    assert df["transaction_id"].tolist() == [2, 1, 3]
    assert df["amount"].tolist() == [-77.0, 14.57, 1200.0]
    assert df["channel"].tolist() == ["online", "swipe", "chip"]
    assert df["merchant_state"].tolist() == ["", "CA", "NY"]


def test_unlabeled_transaction_is_kept_with_empty_label(raw):
    df = clean(raw, LABELS)
    assert df["is_fraud"].tolist()[:2] == [1, 0]
    assert pd.isna(df["is_fraud"].iloc[2])


def test_valid_data_passes(raw):
    validate(clean(raw, LABELS))


@pytest.mark.parametrize("column, value, message", [
    ("id", 2, "işlem numarası"),
    ("amount", None, "eksik değer"),
    ("use_chip", "Phone Transaction", "kanalı"),
])
def test_bad_data_raises(raw, column, value, message):
    raw.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        validate(clean(raw, LABELS))


def test_no_matching_label_raises(raw):
    with pytest.raises(ValueError, match="etiket"):
        validate(clean(raw, {99: "Yes"}))


@pytest.mark.skipif(not CLEAN_PATH.exists(), reason="önce ./download_data.sh ve python -m src.data çalıştırılmalı")
def test_prepared_data_has_expected_size_and_period():
    df = load_data()
    assert len(df) == 2780182
    assert df["is_fraud"].sum() == 4637
    assert df["timestamp"].min() >= pd.Timestamp("2015-01-01")
    assert df["timestamp"].max() < pd.Timestamp("2017-01-01")
    assert df["timestamp"].is_monotonic_increasing
