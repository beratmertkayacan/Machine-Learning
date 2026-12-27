import numpy as np
import pandas as pd
import pytest

from src.monitor import alarms, psi, saving, signals

BASELINE = {"en büyük PSI": 0.0, "engelleme (10 binde)": 14.0, "müdahale isabeti": 0.40, "yakalama oranı": 0.86}


def test_psi_is_zero_for_same_and_large_for_shifted_distribution():
    values = pd.Series(np.random.default_rng(0).normal(0, 1, 5000))
    assert psi(values, values) == pytest.approx(0)
    assert psi(values, values + 2) > 0.25


def test_psi_works_for_categories():
    old, new = pd.Series(["online"] * 50 + ["chip"] * 50), pd.Series(["online"] * 90 + ["chip"] * 10)
    # elle: (0.5-0.9)*ln(0.5/0.9) + (0.5-0.1)*ln(0.5/0.1) = 0.879
    assert psi(old, new) == pytest.approx(0.879, abs=0.002)


def test_no_alarm_in_a_normal_month():
    assert not any(alarms({"en büyük PSI": 0.05, "engelleme (10 binde)": 10.0, "müdahale isabeti": 0.33, "yakalama oranı": 0.84}, BASELINE).values())


@pytest.mark.parametrize("signal, value, name", [
    ("en büyük PSI", 0.30, "PSI"),
    ("engelleme (10 binde)", 1.0, "engelleme"),
    ("müdahale isabeti", 0.03, "isabet"),
    ("yakalama oranı", 0.08, "yakalama"),
])
def test_each_signal_raises_only_its_own_alarm(signal, value, name):
    fired = alarms({**BASELINE, signal: value}, BASELINE)
    assert [key for key, on in fired.items() if on] == [name]


def test_saving_is_undefined_without_fraud():
    df = pd.DataFrame({"is_fraud": [0, 1], "amount": [50.0, 90.0], "decision": ["approve", "block"]})
    assert saving(df) == 1
    assert np.isnan(saving(df[df["is_fraud"] == 0]))


def test_signals_use_labels_only_where_they_exist(monkeypatch):
    monkeypatch.setattr("src.monitor.FEATURES", ["channel"])
    df = pd.DataFrame({
        "channel": "chip",
        "is_fraud": [1, 1, 0, 0, None],
        "decision": ["block", "approve", "challenge", "approve", "block"],
    })
    result = signals(df, df)
    assert result["engelleme (10 binde)"] == 4000    # 5 işlemin 2'si, etiketsiz olan da sayılır
    assert result["müdahale isabeti"] == 0.5         # etiketli 2 müdahalenin 1'i sahte
    assert result["yakalama oranı"] == 0.5           # 2 sahtenin 1'i yakalandı
    quiet = signals(df[df["is_fraud"] == 0], df)
    assert not alarms(quiet, result)["yakalama"]     # sahte işlem yoksa yakalama alarmı çalmaz
