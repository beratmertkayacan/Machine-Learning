from dataclasses import dataclass

import numpy as np

DECISIONS = np.array(["approve", "challenge", "block"])


@dataclass(frozen=True)
class Costs:
    """Hataların dolar karşılığı. Kaynaklı ya da tahmini değerlerdir, gerçekte bankadan gelir."""
    dispute: float = 10.0             # onaylanan sahte işlemde, tutara ek itiraz işleme gideri
    false_block: float = 35.0         # gerçek müşteriyi engellemenin bedeli (kartı bırakma riski)
    challenge_fail_rate: float = 0.1  # doğrulamayı tamamlayamayan gerçek müşteri oranı
    challenge_stop_rate: float = 0.9  # doğrulamanın durdurduğu sahte işlem oranı (varsayım)


def cost_table(amount, costs):
    """Her karar için iki bedel: işlem sahteyse ve gerçekse. Sütun sırası DECISIONS ile aynıdır."""
    loss = np.clip(np.asarray(amount, dtype=float), 0, None) + costs.dispute
    zero = np.zeros_like(loss)
    if_fraud = np.stack([loss, loss * (1 - costs.challenge_stop_rate), zero], axis=-1)
    if_genuine = np.stack([zero, zero + costs.false_block * costs.challenge_fail_rate, zero + costs.false_block], axis=-1)
    return if_fraud, if_genuine


def decide(risk, amount, costs=Costs()):
    """Beklenen maliyeti en düşük kararı seçer. Tek işlemle de bütün tabloyla da çalışır."""
    if_fraud, if_genuine = cost_table(amount, costs)
    risk = np.asarray(risk, dtype=float)[..., None]
    return DECISIONS[np.argmin(risk * if_fraud + (1 - risk) * if_genuine, axis=-1)]


def total_cost(y, amount, decisions, costs=Costs()):
    """Kararların gerçekleşen maliyeti: işlemin sahte olup olmadığı artık biliniyor."""
    if_fraud, if_genuine = cost_table(amount, costs)
    actual = np.where(np.asarray(y)[:, None] == 1, if_fraud, if_genuine)
    chosen = np.asarray(decisions)[:, None] == DECISIONS
    return float(actual[chosen].sum())
