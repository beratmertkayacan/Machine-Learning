"""Producer ile consumer'ın ortak dili: hangi topic, mesajda ne var."""
import json
import os

import pandas as pd

BROKER = os.getenv("KAFKA_BROKER", "127.0.0.1:9092")
TOPIC = "transactions"
# is_fraud burada YOK: canlı işlemde sahte olup olmadığı henüz bilinmez
FIELDS = ["transaction_id", "timestamp", "card_id", "merchant_id", "amount", "channel", "merchant_state", "mcc", "errors"]


def encode(tx):
    return json.dumps({name: tx[name] for name in FIELDS}, default=str)   # default=str: tarih metne çevrilir


def decode(value):
    tx = json.loads(value)
    tx["timestamp"] = pd.Timestamp(tx["timestamp"])
    return tx
