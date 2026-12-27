from collections import defaultdict, deque
from pathlib import Path

import pandas as pd

from src.data import load_data

FEATURES_PATH = Path(__file__).parent.parent / "data" / "features.parquet"
HOUR = 3600
DAY = 24 * HOUR
CHUNK = 500_000
INFO = ["transaction_id", "timestamp", "is_fraud", "merchant_state"]   # özellik değil, takip bilgisi


class CardHistory:
    """Tek bir kartın geçmişi. Hem eğitimde hem Kafka consumer'ında aynı sınıf kullanılır."""

    def __init__(self):
        self.last_time = None
        self.last_day = deque()   # son 24 saatteki (zaman, harcama) kayıtları
        self.count = 0
        self.total = 0.0
        self.merchants = set()
        self.mccs = set()
        self.states = set()

    def drop_old(self, time):
        while self.last_day and time - self.last_day[0][0] >= DAY:
            self.last_day.popleft()

    def features(self, time, amount, merchant_id, mcc, state):
        # Yalnızca önceki işlemler kullanılır, şu anki işlem geçmişe henüz eklenmemiştir
        self.drop_old(time)
        average = self.total / self.count if self.count else None
        return {
            "hours_since_last": (time - self.last_time) / HOUR if self.last_time is not None else None,
            "count_1h": sum(time - t < HOUR for t, _ in self.last_day),
            "count_24h": len(self.last_day),
            "spent_24h": sum(spent for _, spent in self.last_day),
            "amount_ratio": amount / average if average else None,
            "new_merchant": int(merchant_id not in self.merchants),
            "new_mcc": int(mcc not in self.mccs),
            # Online işlemde eyalet boştur, yeni yer sayılmaz
            "new_state": int(state != "" and state not in self.states),
        }

    def update(self, time, amount, merchant_id, mcc, state):
        spent = max(amount, 0)   # eksi tutar iadedir, harcama sayılmaz
        self.last_time = time
        self.drop_old(time)   # özellik istenmese de eski kayıtlar bellekte birikmesin
        self.last_day.append((time, spent))
        self.count += 1
        self.total += spent
        self.merchants.add(merchant_id)
        self.mccs.add(mcc)
        self.states.add(state)


class FeatureBuilder:
    """Bütün kartların geçmişini tutar. İşlemler zaman sırasıyla verilmelidir."""

    def __init__(self):
        self.cards = defaultdict(CardHistory)

    def process(self, tx):
        time = tx["timestamp"].timestamp()
        history = self.cards[tx["card_id"]]
        details = (time, tx["amount"], tx["merchant_id"], tx["mcc"], tx["merchant_state"])
        past = history.features(*details)
        history.update(*details)
        return {
            "amount": tx["amount"],
            "channel": tx["channel"],
            "mcc": tx["mcc"],
            "hour": tx["timestamp"].hour,
            "has_error": int(tx["errors"] != ""),
            "is_abroad": int(len(tx["merchant_state"]) > 2),   # eyaletler 2 harfli, yabancı ülkeler tam adıyla yazılı
            **past,
        }


def build_features(df):
    builder = FeatureBuilder()
    columns = list(df.columns)
    parts = []
    for start in range(0, len(df), CHUNK):   # parça parça: milyonlarca satır belleği doldurmasın
        chunk = df.iloc[start:start + CHUNK]
        rows = [builder.process(dict(zip(columns, values))) for values in chunk.itertuples(index=False, name=None)]
        parts.append(pd.DataFrame(rows, index=chunk.index))
    return pd.concat([df[INFO], pd.concat(parts)], axis=1)


if __name__ == "__main__":
    features = build_features(load_data())
    features.to_parquet(FEATURES_PATH)
    print("satır:", len(features), "| özellik:", features.shape[1] - len(INFO))
