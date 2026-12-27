"""Producer ile consumer'ın ortak dili: hangi topic, mesajda ne var."""
import json
import os

import pandas as pd

BROKER = os.getenv("KAFKA_BROKER", "127.0.0.1:9092")
TOPIC = "transactions"
# is_fraud burada YOK: canlı işlemde sahte olup olmadığı henüz bilinmez
FIELDS = {
    "transaction_id": int,
    "timestamp": str,
    "card_id": int,
    "merchant_id": int,
    "amount": (int, float),
    "channel": str,
    "merchant_state": str,
    "mcc": int,
    "errors": str,
}


def encode(tx):
    return json.dumps({name: tx[name] for name in FIELDS}, default=str)   # default=str: tarih metne çevrilir


def decode(value):
    """Mesajı işleme çevirir. Eksik ya da hatalı alan varsa ValueError verir."""
    tx = json.loads(value or "null")
    if not isinstance(tx, dict):
        raise ValueError("mesaj bir işlem değil")
    for name, expected in FIELDS.items():
        if not isinstance(tx.get(name), expected):
            raise ValueError(f"{name} eksik ya da hatalı")
        if "\x00" in str(tx[name]):   # PostgreSQL bu karakteri kabul etmez
            raise ValueError(f"{name} geçersiz karakter içeriyor")
    # Tabloya sığmayan değerler. NaN da bu karşılaştırmadan geçemez, geçseydi kartın ortalamasını kalıcı bozardı
    if not abs(tx["amount"]) < 1e10:
        raise ValueError("amount sınırların dışında")
    if max(tx["transaction_id"], tx["card_id"], tx["merchant_id"]) >= 2**63 or not 0 <= tx["mcc"] <= 9999:
        raise ValueError("numara sınırların dışında")
    tx["timestamp"] = pd.Timestamp(tx["timestamp"])
    if tx["timestamp"] is pd.NaT or tx["timestamp"].tz is not None:
        raise ValueError("timestamp boş ya da saat dilimli")
    return tx
