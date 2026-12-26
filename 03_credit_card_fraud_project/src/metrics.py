import numpy as np


def alarm_report(y, amount, alarm):
    """alarm: her işlem için True/False. Yakalanan tutar, sahte işlemlerin toplam tutarına oranlanır."""
    y, alarm = np.asarray(y) == 1, np.asarray(alarm)
    spent = np.clip(np.asarray(amount), 0, None)
    caught = y & alarm
    return {
        "alarm": int(alarm.sum()),
        "precision": caught.sum() / alarm.sum(),
        "recall": caught.sum() / y.sum(),
        "yakalanan tutar": spent[caught].sum() / spent[y].sum(),
    }


def riskiest(score, n):
    """En yüksek skorlu n işlemi işaretler."""
    alarm = np.zeros(len(score), dtype=bool)
    alarm[np.argsort(-np.asarray(score), kind="stable")[:n]] = True
    return alarm
