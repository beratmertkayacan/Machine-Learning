"""Geçmiş işlemleri canlıymış gibi sırayla Kafka'ya gönderir. Gerçekte bu işi bankanın ödeme sistemi yapar."""
import argparse
import time

import pandas as pd
from confluent_kafka import Producer

from src.data import load_data
from src.history import LIVE_START
from src.messages import BROKER, TOPIC, encode


def check_delivery(error, message):
    if error:
        raise RuntimeError(f"Mesaj gönderilemedi: {error}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=1, help="1 Ekim 2019'dan başlayarak kaç gün")
    parser.add_argument("--rate", type=int, default=100, help="saniyede kaç işlem")
    args = parser.parse_args()

    df = load_data()
    df = df[(df["timestamp"] >= LIVE_START) & (df["timestamp"] < LIVE_START + pd.Timedelta(days=args.days))]
    producer = Producer({"bootstrap.servers": BROKER, "enable.idempotence": True, "message.timeout.ms": 10_000})

    print(f"{len(df)} işlem gönderiliyor, saniyede {args.rate}")
    start = time.time()
    for i, tx in enumerate(df.to_dict("records")):
        wait = start + i / args.rate - time.time()
        if wait > 0:
            time.sleep(wait)
        # Anahtar kart numarası: bir kartın bütün işlemleri aynı partition'a, sırası bozulmadan gider
        producer.produce(TOPIC, key=str(tx["card_id"]), value=encode(tx), on_delivery=check_delivery)
        producer.poll(0)
    producer.flush()
    print(f"bitti, {time.time() - start:.0f} saniye")
