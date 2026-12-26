import numpy as np
import pandas as pd

from src.final_test import check

DATA = pd.DataFrame({"is_fraud": [1] * 10 + [0] * 990, "amount": 100.0})
PERFECT = np.where(DATA["is_fraud"] == 1, 0.999, 0.001)
USELESS = np.full(len(DATA), 0.01)


def test_good_model_is_accepted():
    result = check(DATA, PERFECT, USELESS)
    assert result["accepted"] and result["saving"] == 1


def test_model_without_gain_over_baseline_is_rejected():
    assert not check(DATA, PERFECT, PERFECT)["accepted"]


def test_model_that_prevents_no_loss_is_rejected():
    # Sıralaması mükemmel ama olasılıkları çok düşük: hiçbir işleme müdahale etmez
    assert not check(DATA, PERFECT / 1000, USELESS)["accepted"]
