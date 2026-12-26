from collections import defaultdict, deque
from pathlib import Path

import pandas as pd

from src.data import load_data

FEATURES_PATH = Path(__file__).parent.parent / "data" / "features.parquet"
HOUR = 3600
DAY = 24 * HOUR


class CardHistory:
    """Tek bir kartın geçmişi. Hem eğitimde hem Kafka consumer'ında aynı sınıf kullanılır."""

    def __init__(self):
        self.last_time = None
        self.last_day = deque()   # son 24 saatteki (zaman, harcama) kayıtları
        self.count = 0
        self.total = 0.0
        self.merchants = set()
        self.mccs = set()

    def features(self, time, amount, merchant_id, mcc):
        # Yalnızca önceki işlemler kullanılır, şu anki işlem geçmişe henüz eklenmemiştir
        while self.last_day and time - self.last_day[0][0] >= DAY:
            self.last_day.popleft()
        average = self.total / self.count if self.count else None
        return {
            "hours_since_last": (time - self.last_time) / HOUR if self.last_time is not None else None,
            "count_1h": sum(time - t < HOUR for t, _ in self.last_day),
            "count_24h": len(self.last_day),
            "spent_24h": sum(spent for _, spent in self.last_day),
            "amount_ratio": amount / average if average else None,
            "new_merchant": int(merchant_id not in self.merchants),
            "new_mcc": int(mcc not in self.mccs),
        }

    def update(self, time, amount, merchant_id, mcc):
        spent = max(amount, 0)   # eksi tutar iadedir, harcama sayılmaz
        self.last_time = time
        self.last_day.append((time, spent))
        self.count += 1
        self.total += spent
        self.merchants.add(merchant_id)
        self.mccs.add(mcc)


class FeatureBuilder:
    """Bütün kartların geçmişini tutar. İşlemler zaman sırasıyla verilmelidir."""

    def __init__(self):
        self.cards = defaultdict(CardHistory)

    def process(self, tx):
        time = tx["timestamp"].timestamp()
        history = self.cards[tx["card_id"]]
        past = history.features(time, tx["amount"], tx["merchant_id"], tx["mcc"])
        history.update(time, tx["amount"], tx["merchant_id"], tx["mcc"])
        return {
            "amount": tx["amount"],
            "channel": tx["channel"],
            "mcc": tx["mcc"],
            "hour": tx["timestamp"].hour,
            "has_error": int(tx["errors"] != ""),
            **past,
        }


def build_features(df):
    builder = FeatureBuilder()
    columns = list(df.columns)
    rows = []
    for values in df.itertuples(index=False, name=None):
        features = builder.process(dict(zip(columns, values)))
        rows.append(tuple(features.values()))   # milyonlarca sözlük tutmak belleği doldurur
    features = pd.DataFrame(rows, columns=list(features), index=df.index)
    return pd.concat([df[["transaction_id", "timestamp", "is_fraud"]], features], axis=1)


if __name__ == "__main__":
    features = build_features(load_data())
    features.to_parquet(FEATURES_PATH)
    print("satır:", len(features), "| özellik:", features.shape[1] - 3)
