import json

import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.data import load_data
from src.train import MODEL_PATH, train


@pytest.fixture(scope="module")
def client():
    if not MODEL_PATH.exists():
        train()
    with TestClient(app) as c:   # with: sunucu açılışındaki model yükleme çalışsın
        yield c


@pytest.fixture   # her test taze bir kopya alır, testler birbirini bozmaz
def customer():
    X, _ = load_data()
    return json.loads(X.head(1).to_json(orient="records"))[0]


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_probability_and_decision(client, customer):
    response = client.post("/predict", json=customer)
    body = response.json()
    assert response.status_code == 200
    assert 0 <= body["churn_probability"] <= 1
    assert isinstance(body["call_customer"], bool)


def test_missing_field_is_rejected(client, customer):
    del customer["TotalCharges"]
    assert client.post("/predict", json=customer).status_code == 422


def test_garbage_number_is_rejected(client, customer):
    assert client.post("/predict", json={**customer, "TotalCharges": "abc"}).status_code == 422


def test_unknown_category_is_rejected(client, customer):
    assert client.post("/predict", json={**customer, "Contract": "Three year"}).status_code == 422


def test_negative_tenure_is_rejected(client, customer):
    assert client.post("/predict", json={**customer, "tenure": -5}).status_code == 422
