import numpy as np

from src.evaluate import expected_value_rule, profit


def test_profit_hand_calculated():
    y_true = np.array([1, 0, 1])
    called = np.array([True, True, False])
    value = np.array([100.0, 100.0, 100.0])
    # Aranan 2 kişiden biri gerçekten gidecekti: 0.5 x 100 = 50 kazanç, 2 arama x 10 = 20 maliyet
    assert profit(y_true, called, value, accept=0.5, cost=10) == 30


def test_calling_nobody_gives_zero_profit():
    y_true = np.array([1, 0])
    assert profit(y_true, np.array([False, False]), np.array([100.0, 100.0])) == 0


def test_rule_calls_valuable_customer_but_not_cheap_one():
    proba = np.array([0.5, 0.5])
    value = np.array([100.0, 1000.0])
    # 0.5 x 0.3 x 100 = 15 < 50 maliyet, 0.5 x 0.3 x 1000 = 150 > 50 maliyet
    assert list(expected_value_rule(proba, value, accept=0.3, cost=50)) == [False, True]
