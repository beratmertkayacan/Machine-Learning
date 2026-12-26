import pytest

from src.metrics import alarm_report, riskiest


def test_alarm_report_matches_hand_calculation():
    # 3 sahte işlem (100, 300, 0 dolar), 2 alarm, alarmların 1'i doğru
    report = alarm_report(y=[1, 1, 1, 0, 0], amount=[100, 300, -50, 20, 20], alarm=[False, True, False, True, False])
    assert report["alarm"] == 2
    assert report["precision"] == 0.5
    assert report["recall"] == pytest.approx(1 / 3)
    assert report["yakalanan tutar"] == 0.75


def test_riskiest_marks_highest_scores():
    assert riskiest([0.1, 0.9, 0.5, 0.7], 2).tolist() == [False, True, False, True]
