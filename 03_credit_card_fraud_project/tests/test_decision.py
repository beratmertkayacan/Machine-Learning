import numpy as np
import pytest

from src.decision import Costs, decide, total_cost


def test_low_medium_and_high_risk_get_different_decisions():
    assert decide([0.01, 0.40, 0.99], [88, 88, 88]).tolist() == ["approve", "challenge", "block"]


@pytest.mark.parametrize("amount, challenge_from, block_from", [
    (10, 0.163, 0.940),    # 3.5 / (3.5 + 18)   ve 31.5 / (31.5 + 2)
    (500, 0.0076, 0.382),  # 3.5 / (3.5 + 459)  ve 31.5 / (31.5 + 51)
])
def test_thresholds_match_hand_calculation(amount, challenge_from, block_from):
    assert decide(challenge_from * 0.98, amount) == "approve"
    assert decide(challenge_from * 1.02, amount) == "challenge"
    assert decide(block_from * 0.98, amount) == "challenge"
    assert decide(block_from * 1.02, amount) == "block"


def test_refund_is_not_treated_as_negative_loss():
    # İadede kayıp yalnızca 10 dolarlık itiraz gideridir, tutar kadar "kazanç" sayılmaz
    assert decide(0.9, -500) == decide(0.9, 0) == "challenge"
    assert total_cost([1], [-500], ["approve"]) == 10


def test_total_cost_matches_hand_calculation():
    y = [1, 1, 1, 0, 0, 0]
    amount = [90, 90, 90, 50, 50, 50]
    decisions = ["approve", "challenge", "block", "approve", "challenge", "block"]
    # sahte: 100 + 10 + 0, gerçek: 0 + 3.5 + 35
    assert total_cost(y, amount, decisions) == pytest.approx(148.5)


def test_costs_change_the_decision():
    assert decide(0.9, 88) == "block"
    assert decide(0.9, 88, Costs(false_block=1000)) == "challenge"
    assert np.ndim(decide(0.9, 88)) == 0   # tek işlemde tek karar döner
