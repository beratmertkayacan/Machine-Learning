"""Canlı sistem başlamadan önce kartların geçmişi hazırlanır, yoksa her işyeri 'yeni' görünürdü."""
import pickle
from pathlib import Path

import pandas as pd

from src.data import load_data
from src.features import FeatureBuilder

LIVE_START = pd.Timestamp("2019-10-01")   # bu tarihten sonrası canlıymış gibi oynatılır
HISTORY_PATH = Path(__file__).parent.parent / "data" / "card_history.pkl"
COLUMNS = ["timestamp", "card_id", "amount", "merchant_id", "mcc", "merchant_state"]


def add_past(builder, rows):
    """Geçmiş işlemleri kartlara ekler, karar vermez. Satırlar COLUMNS sırasında ve zamana göre sıralıdır."""
    for timestamp, card_id, *details in rows:
        builder.cards[card_id].update(pd.Timestamp(timestamp).timestamp(), *details)


def restore(conn):
    """Kart geçmişi = hazır dosya + o günden beri karar verilmiş işlemler."""
    with open(HISTORY_PATH, "rb") as file:
        builder = pickle.load(file)
    add_past(builder, conn.execute("""
        SELECT timestamp, card_id, amount::float8, merchant_id, mcc, merchant_state
        FROM decisions ORDER BY timestamp, transaction_id
    """))
    return builder


if __name__ == "__main__":
    df = load_data()
    df = df[df["timestamp"] < LIVE_START]
    builder = FeatureBuilder()
    add_past(builder, df[COLUMNS].itertuples(index=False, name=None))
    with open(HISTORY_PATH, "wb") as file:
        pickle.dump(builder, file)
    print(f"{len(builder.cards)} kartın {len(df)} işlemlik geçmişi kaydedildi: {HISTORY_PATH.name}")
