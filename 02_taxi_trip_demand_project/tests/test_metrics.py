import numpy as np

from src.metrics import mae, wape


def test_wape_hand_calculated_example():
    # Gerçek: 10, 0, 30 (toplam 40). Hatalar: 2, 1, 5 (toplam 8). 8 / 40 = 0.2
    y_true = np.array([10, 0, 30])
    y_pred = np.array([8, 1, 35])
    assert wape(y_true, y_pred) == 0.2


def test_mae_hand_calculated_example():
    y_true = np.array([10, 0, 30])
    y_pred = np.array([8, 1, 35])
    assert mae(y_true, y_pred) == (2 + 1 + 5) / 3


def test_perfect_prediction_has_zero_error():
    y = np.array([3, 5, 7])
    assert wape(y, y) == 0
