import numpy as np
import pandas as pd
import pytest

from src.dataset import FEATURES, FEATURES_V2
from src.explain import LABELS, reasons, shap_values
from src.models import build_lightgbm


def test_shap_values_add_up_to_model_score_and_find_the_cause():
    # Riski yalnızca tutar belirliyor, açıklama da tutarı göstermeli
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(0, 1, (2000, len(FEATURES))), columns=FEATURES)
    X["channel"] = rng.choice(["online", "swipe", "chip"], len(X))
    model = build_lightgbm(FEATURES, n_estimators=20).fit(X, (X["amount"] > 0.8).astype(int))

    values = shap_values(model, X)
    raw = model.predict_proba(X)[:, 1]
    log_odds = np.log(raw / (1 - raw))
    base = log_odds - values.sum(axis=1)
    assert base.std() == pytest.approx(0, abs=1e-6)   # skor = sabit başlangıç + özelliklerin etkisi
    assert reasons(values.loc[X["amount"].idxmax()], n=1) == ["tutar"]


def test_reasons_lists_only_risk_increasing_features_in_order():
    values = pd.Series({"amount": 0.5, "hour": -2.0, "new_merchant": 1.5, "mcc": 0.0})
    assert reasons(values) == ["kart için yeni işyeri", "tutar"]


def test_every_feature_has_a_label():
    assert set(LABELS) == set(FEATURES_V2)
