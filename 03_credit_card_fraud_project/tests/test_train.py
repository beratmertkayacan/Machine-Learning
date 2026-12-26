import mlflow
import numpy as np
import pandas as pd
import pytest

from src.dataset import FEATURES, TARGET
from src.train import run, score_model, undersample


@pytest.fixture
def data():
    # Tutarı 100'den büyük olanlar sahte: modelin kolayca öğrenebileceği yapay bir örüntü
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.uniform(0, 1, (4000, len(FEATURES))), columns=FEATURES)
    df["channel"] = rng.choice(["online", "swipe", "chip"], len(df))
    df[["mcc", "hour", "has_error", "new_merchant", "new_mcc"]] = rng.integers(0, 2, (len(df), 5))
    df["amount"] = rng.uniform(0, 110, len(df))
    df[TARGET] = (df["amount"] > 100).astype(int)
    return df


def test_undersample_keeps_every_fraud_and_requested_ratio(data):
    sample = undersample(data, 3)
    n_fraud = data[TARGET].sum()
    assert sample[TARGET].sum() == n_fraud
    assert len(sample) == n_fraud * 4


def test_predicted_vs_actual_shows_exaggerated_risk():
    y = np.array([1] + [0] * 1999)
    assert score_model(y, np.ones(2000), np.full(2000, 0.0005))["predicted_vs_actual"] == pytest.approx(1)
    assert score_model(y, np.ones(2000), np.full(2000, 0.0015))["predicted_vs_actual"] == pytest.approx(3)


def test_run_is_logged_and_saved_model_can_be_loaded(data, tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'test.db'}")
    mlflow.set_experiment(experiment_id=mlflow.create_experiment("test", artifact_location=(tmp_path / "models").as_uri()))
    train, valid = data.iloc[:2000], data.iloc[2000:]
    metrics = run("lightgbm_regularized", train, valid)

    logged = mlflow.search_runs().iloc[0]
    assert logged["params.reg_lambda"] == "10"
    assert logged["metrics.pr_auc"] == metrics["pr_auc"] > 0.9

    model = mlflow.sklearn.load_model(mlflow.search_logged_models(output_format="list")[0].model_uri)
    score = model.predict_proba(valid[FEATURES])[:, 1]
    assert score_model(valid[TARGET], valid["amount"], score) == pytest.approx(metrics)
