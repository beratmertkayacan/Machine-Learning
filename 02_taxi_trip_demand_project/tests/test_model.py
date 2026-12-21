import psycopg
import pytest

from src.data import FEATURES, TARGET, load_features, split_by_time
from src.metrics import wape
from src.train import baseline, build_lightgbm, predict


@pytest.fixture(scope="module")
def trained():
    try:
        train_part, valid, _ = split_by_time(load_features())
    except psycopg.OperationalError:
        pytest.skip("PostgreSQL çalışmıyor (docker compose up -d)")
    model = build_lightgbm().fit(train_part[FEATURES], train_part[TARGET])
    return model, valid


def test_predictions_are_not_negative(trained):
    model, valid = trained
    assert (predict(model, valid) >= 0).all()


def test_blend_beats_baseline_on_validation(trained):
    # Model eklemenin anlamı olması için basit 2 hafta ortalamasından iyi olmalı
    model, valid = trained
    assert wape(valid[TARGET], predict(model, valid)) < wape(valid[TARGET], baseline(valid))
