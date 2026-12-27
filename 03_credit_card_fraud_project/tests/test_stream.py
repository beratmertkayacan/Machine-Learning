import time

import numpy as np
import pandas as pd
import pytest
from confluent_kafka import KafkaError, KafkaException

from src.consumer import only_new, parse, score
from src.dataset import FEATURES_V2
from src.features import FeatureBuilder, build_features
from src.history import COLUMNS, add_past
from src.messages import decode, encode
from src.models import build_lightgbm, risk_score


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame({
        "transaction_id": range(n),
        "timestamp": pd.Timestamp("2019-10-01") + pd.to_timedelta(np.sort(rng.integers(0, 20000, n)), unit="min"),
        "card_id": rng.integers(1, 30, n),
        "merchant_id": rng.integers(1, 50, n),
        "amount": rng.uniform(-50, 500, n).round(2),
        "channel": rng.choice(["online", "swipe", "chip"], n),
        "merchant_state": rng.choice(["", "CA", "Italy"], n),
        "mcc": rng.integers(1, 20, n),
        "errors": rng.choice(["", "Bad PIN"], n),
    })
    # Risk kart geçmişine de bağlı olsun, yoksa geçmişteki bir hata sonuçta görünmez
    past = build_features(df.assign(is_fraud=0))
    df["is_fraud"] = ((df["amount"] > 400) | (past["hours_since_last"] > 24)).astype(int)
    return df


@pytest.fixture(scope="module")
def model(data):
    return build_lightgbm(FEATURES_V2, n_estimators=10).fit(build_features(data)[FEATURES_V2], data["is_fraud"])


def test_message_does_not_carry_the_label_and_survives_the_trip(data):
    tx = data.to_dict("records")[0]
    received = decode(encode(tx))
    assert "is_fraud" not in received
    assert received == {name: value for name, value in tx.items() if name != "is_fraud"}


def database_rows(df):
    # Veritabanı pandas değil düz datetime döner
    return [(row[0].to_pydatetime(), *row[1:]) for row in df[COLUMNS].itertuples(index=False, name=None)]


def test_restored_history_is_the_same_as_uninterrupted_history(data, monkeypatch):
    # Bilgisayarın saat dilimi geçmişi kaydırmamalı
    monkeypatch.setenv("TZ", "Europe/Istanbul")
    time.tzset()
    running, restored = FeatureBuilder(), FeatureBuilder()
    for tx in data.to_dict("records"):
        running.process(tx)
    add_past(restored, database_rows(data))
    assert {card: vars(h) for card, h in restored.cards.items()} == {card: vars(h) for card, h in running.cards.items()}
    monkeypatch.undo()
    time.tzset()


def test_live_scores_match_batch_scores_after_a_restart(data, model):
    # İlk 1000 işlem geçmişten kurulur, kalanı mesaj olarak küçük gruplar halinde gelir
    builder = FeatureBuilder()
    add_past(builder, database_rows(data[:1000]))
    live = [decode(encode(tx)) for tx in data[1000:].to_dict("records")]
    results = [result for i in range(0, len(live), 7) for result in score(builder, model, live[i:i + 7])]

    batch = risk_score(model, build_features(data))[1000:]
    assert np.abs(np.array([r["risk"] for r in results]) - batch).max() < 1e-12


def test_reasons_are_given_only_when_the_customer_is_affected(data, model):
    results = score(FeatureBuilder(), model, data.to_dict("records"))
    assert {r["decision"] for r in results} > {"approve"}
    assert all(r["reasons"] == "" for r in results if r["decision"] == "approve")
    assert all(r["reasons"] != "" for r in results if r["decision"] == "block")


def test_first_transaction_of_a_new_card_can_be_scored(data, model):
    # Geçmiş yok: süre ve oran boştur, yine de karar verilebilmeli
    assert 0 <= score(FeatureBuilder(), model, data.to_dict("records")[:1])[0]["risk"] <= 1


class FakeMessage:
    def __init__(self, value, error=None):
        self.text = value
        self.problem = error

    def error(self):
        return self.problem

    def value(self):
        return self.text

    def timestamp(self):
        return 1, 1000

    def partition(self):
        return 0

    def offset(self):
        return 7


def test_broken_messages_are_set_aside_without_losing_the_good_one(data):
    good = data.to_dict("records")[0]
    broken = [
        b"merhaba",                                        # JSON değil
        None,                                              # boş mesaj
        b"\xff\x00",                                       # metin bile değil
        b"5",                                              # JSON ama işlem değil
        encode({**good, "amount": None}).encode(),
        encode({**good, "amount": float("nan")}).encode(),
        encode({**good, "card_id": "12"}).encode(),
        encode({**good, "timestamp": "dün"}).encode(),
        encode({**good, "timestamp": ""}).encode(),
        encode({**good, "timestamp": "2019-10-01T10:00:00Z"}).encode(),
        encode({**good, "amount": 1e20}).encode(),
        encode({**good, "card_id": 2**70}).encode(),
        encode({**good, "mcc": 2**40}).encode(),
        encode({**good, "merchant_state": "C\x00A"}).encode(),
    ]
    transactions, rejected = parse([FakeMessage(value) for value in [*broken, encode(good).encode()]])
    assert [tx["transaction_id"] for tx in transactions] == [good["transaction_id"]]
    assert len(rejected) == len(broken)
    assert all("\x00" not in text for _, _, text, _ in rejected)   # PostgreSQL bu karakteri kabul etmez


def test_only_fatal_kafka_errors_stop_the_consumer(data):
    good = FakeMessage(encode(data.to_dict("records")[0]).encode())
    warning = FakeMessage(None, KafkaError(KafkaError._MAX_POLL_EXCEEDED))   # örneğin bilgisayar uyudu
    transactions, rejected = parse([warning, good])
    assert len(transactions) == 1 and rejected == []
    with pytest.raises(KafkaException):
        parse([FakeMessage(None, KafkaError(KafkaError._FATAL, "ölümcül", True))])


class FakeConnection:
    """decisions tablosunda yalnızca 1 numaralı işlem var."""
    def execute(self, query, params):
        self.found = [(i,) for i in params[0] if i == 1]
        return self

    def fetchall(self):
        return self.found


def test_repeated_messages_are_processed_once(data):
    rows = data.to_dict("records")
    assert [tx["transaction_id"] for tx in only_new(FakeConnection(), [rows[i] for i in (1, 2, 2, 3)])] == [2, 3]
