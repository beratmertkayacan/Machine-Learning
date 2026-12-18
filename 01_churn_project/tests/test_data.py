import pandas as pd
import pytest

from src.data import clean, load_data, split


def one_row(total_charges):
    return pd.DataFrame({"customerID": ["a"], "tenure": [0], "TotalCharges": [total_charges]})


def test_blank_total_charges_becomes_zero():
    assert clean(one_row(" "))["TotalCharges"].iloc[0] == 0.0


def test_valid_total_charges_is_kept():
    assert clean(one_row("29.85"))["TotalCharges"].iloc[0] == 29.85


def test_garbage_total_charges_raises():
    with pytest.raises(ValueError):
        clean(one_row("abc"))


def test_customer_id_is_dropped():
    assert "customerID" not in clean(one_row("1")).columns


def test_load_data_returns_features_and_binary_target():
    X, y = load_data()
    assert X.shape == (7043, 19)
    assert "Churn" not in X.columns
    assert set(y) == {0, 1}


def test_split_keeps_churn_rate_in_both_parts():
    X, y = load_data()
    _, _, y_train, y_test = split(X, y)
    assert abs(y_train.mean() - y_test.mean()) < 0.01
