"""Kafka'dan işlemleri okur, karar verir ve PostgreSQL'e yazar. Ctrl+C ile durdurulur."""
import time

import pandas as pd
from confluent_kafka import Consumer, KafkaException

from src.dataset import NUMERIC
from src.db import connect
from src.decision import decide
from src.explain import reasons, shap_values
from src.history import restore
from src.messages import BROKER, TOPIC, decode
from src.models import risk_score
from src.tracking import champion_version, load_model

INSERT = """
    INSERT INTO decisions (transaction_id, timestamp, card_id, merchant_id, amount, channel, merchant_state, mcc,
                           risk, decision, reasons, model_version, latency_ms)
    VALUES (%(transaction_id)s, %(timestamp)s, %(card_id)s, %(merchant_id)s, %(amount)s, %(channel)s,
            %(merchant_state)s, %(mcc)s, %(risk)s, %(decision)s, %(reasons)s, %(model_version)s, %(latency_ms)s)
    ON CONFLICT (transaction_id) DO NOTHING
"""
REJECT = """
    INSERT INTO rejected_messages (partition_id, message_offset, value, error)
    VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING
"""


def score(builder, model, transactions):
    """Özellik -> risk -> karar -> neden. Her adımda eğitimdeki fonksiyonlar kullanılır."""
    # float: gruptaki bütün kartlar yeniyse sütun boş kalır, tipi yine de sayı olmalı
    X = pd.DataFrame([builder.process(tx) for tx in transactions]).astype({name: float for name in NUMERIC})
    X["risk"] = risk_score(model, X)
    X["decision"] = decide(X["risk"], X["amount"])
    X["reasons"] = ""
    touched = X[X["decision"] != "approve"]
    if len(touched):   # neden yalnızca müdahale edilen işlemde hesaplanır
        values = shap_values(model, touched)
        X.loc[touched.index, "reasons"] = [", ".join(reasons(row)) for _, row in values.iterrows()]
    return X[["risk", "decision", "reasons"]].to_dict("records")


def parse(messages):
    """Mesajları işlemlere çevirir. Bozuk mesaj sistemi durdurmaz, sebebiyle birlikte ayrılır."""
    transactions, rejected = [], []
    for message in messages:
        error = message.error()
        if error:
            if error.fatal():
                raise KafkaException(error)
            print("Kafka uyarısı, devam ediliyor:", error.str(), flush=True)   # bağlantı kendiliğinden toparlanır
            continue
        try:
            tx = decode(message.value())
        except ValueError as error:
            text = (message.value() or b"").decode(errors="replace").replace("\x00", "")
            rejected.append((message.partition(), message.offset(), text, str(error)))
        else:
            transactions.append({**tx, "sent_ms": message.timestamp()[1]})
    return transactions, rejected


def only_new(conn, transactions):
    """Daha önce karar verilmiş işlemleri ayıklar. Kafka aynı mesajı ikinci kez verebilir."""
    by_id = {}
    for tx in transactions:
        by_id.setdefault(tx["transaction_id"], tx)
    done = conn.execute("SELECT transaction_id FROM decisions WHERE transaction_id = ANY(%s)", [list(by_id)])
    for (transaction_id,) in done.fetchall():
        del by_id[transaction_id]
    return list(by_id.values())


class Detector:
    def __init__(self, conn):
        self.conn = conn
        self.model = load_model()
        self.version = champion_version()
        self.builder = None

    def on_assign(self, consumer, partitions):
        # Partition'lar yeniden dağıtılınca başka consumer'ın kartları buraya geçebilir, geçmiş baştan kurulur
        self.builder = restore(self.conn)
        print("sorumlu olunan partition'lar:", [p.partition for p in partitions], flush=True)

    def handle(self, messages):
        transactions, rejected = parse(messages)
        if rejected:
            with self.conn.transaction(), self.conn.cursor() as cursor:
                cursor.executemany(REJECT, rejected)
            print(f"{len(rejected)} bozuk mesaj ayrıldı:", rejected[0][3], flush=True)
        transactions = only_new(self.conn, transactions)
        if not transactions:
            return
        results = score(self.builder, self.model, transactions)
        now = time.time() * 1000
        rows = [{**tx, **result, "model_version": self.version, "latency_ms": now - tx["sent_ms"]}
                for tx, result in zip(transactions, results)]
        with self.conn.transaction(), self.conn.cursor() as cursor:
            cursor.executemany(INSERT, rows)
        for row in rows:
            if row["decision"] != "approve":
                print(f"{row['timestamp']}  kart {row['card_id']:<5} {row['amount']:>8.2f} $  "
                      f"risk {row['risk']:.2f}  {row['decision']:<9}  {row['reasons']}", flush=True)


if __name__ == "__main__":
    consumer = Consumer({
        "bootstrap.servers": BROKER,
        "group.id": "fraud-detector",
        "auto.offset.reset": "earliest",   # ilk çalışmada en baştan okunur
        "session.timeout.ms": 10_000,      # 10 sn ses çıkmayan consumer'ın işi diğerlerine verilir
        "enable.auto.commit": False,       # "okudum" bilgisi, karar kaydedildikten SONRA elle gönderilir
    })
    with connect() as conn:
        detector = Detector(conn)
        consumer.subscribe([TOPIC], on_assign=detector.on_assign)
        print(f"model sürüm {detector.version} hazır, işlem bekleniyor", flush=True)
        try:
            while True:
                messages = consumer.consume(500, timeout=0.05)
                if messages:
                    detector.handle(messages)
                    try:
                        consumer.commit(asynchronous=False)
                    except KafkaException as error:
                        # Örneğin bilgisayar uykudan uyandı. Kararlar kayıtlı, aynı mesajlar tekrar gelirse ayıklanır
                        print("okundu bilgisi gönderilemedi, devam ediliyor:", error, flush=True)
        except KeyboardInterrupt:
            print("durduruldu")
        finally:
            consumer.close()
