import numpy as np
import pandas as pd
import pytest

from src.dataset import FEATURES_V2, TARGET
from src.models import risk_score
from src.retrain import fit_window


@pytest.fixture
def data():
    # Eski dönemde yüksek tutar sahte, yeni dönemde ise düşük tutar sahte
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.uniform(0, 1, (12000, len(FEATURES_V2))), columns=FEATURES_V2)
    df["channel"] = "online"
    df["timestamp"] = [pd.Timestamp("2016-01-01")] * 4000 + [pd.Timestamp("2018-01-01")] * 4000 + [pd.Timestamp("2018-07-01")] * 4000
    old = df["timestamp"] == "2016-01-01"
    df[TARGET] = np.where(old, df["amount"] > 0.9, df["amount"] < 0.1).astype(int)
    # Bitiş tarihinden sonraki veri modele sızarsa sonuç bozulsun diye ters etiketlendi
    future = df["timestamp"] == "2018-07-01"
    df.loc[future, TARGET] = 1 - df.loc[future, TARGET]
    return df


def test_model_learns_only_from_the_window(data):
    model = fit_window(data, pd.Timestamp("2018-06-01"), FEATURES_V2, months=12)
    recent = data[data["timestamp"] == "2018-01-01"]
    risk = risk_score(model, recent)
    assert risk[recent["amount"] < 0.05].min() > 0.9
    assert risk[recent["amount"] > 0.5].max() < 0.1


def test_reduced_normals_do_not_exaggerate_risk(data):
    recent = data[data["timestamp"] == "2018-01-01"].copy()
    recent[TARGET] = np.random.default_rng(1).random(len(recent)) < 0.1   # öğrenilecek örüntü yok, ortalama risk %10
    model = fit_window(recent, pd.Timestamp("2018-06-01"), FEATURES_V2)
    # Ağırlık verilmeseydi ortalama risk 0.3 civarına çıkardı
    assert risk_score(model, recent).mean() == pytest.approx(recent[TARGET].mean(), abs=0.05)
