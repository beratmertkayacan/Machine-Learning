from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import FEATURES, TARGET, load_features, split_by_time

MODEL_PATH = Path(__file__).parent.parent / "models" / "model.joblib"
CHOSEN_MODEL = "lightgbm_poisson"   # Ocak ve Şubat doğrulamasında iki ayda da en iyi
BLEND_WEIGHT = 0.5                  # model ile 2 hafta ortalamasının eşit karışımı, ağırlık ayarlanmadı


def build_ridge():
    # Saat ve gün sayı gibi görünür ama kategoridir (23 ile 0 yan yana), bu yüzden one-hot
    prepare = ColumnTransformer(
        [
            ("calendar", OneHotEncoder(), ["hour_of_day", "day_of_week"]),
            ("lags", StandardScaler(), ["trips_lag_24", "trips_lag_168", "trips_lag_336", "avg_week_ending_24h_ago"]),
        ],
        remainder="passthrough",   # hafta sonu ve tatil bayrakları olduğu gibi geçer
    )
    return Pipeline([("prepare", prepare), ("model", Ridge(alpha=1.0))])


def build_lightgbm():
    # Poisson kaybı: hedef bir sayım (saatlik yolculuk), negatif olamaz
    return LGBMRegressor(
        objective="poisson",
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=50,
        random_state=42,
        verbose=-1,
    )


MODELS = {
    "ridge": build_ridge,
    "hgb": lambda: HistGradientBoostingRegressor(random_state=42),
    "lightgbm_poisson": build_lightgbm,
}


def build_lightgbm_p90():
    # Ortalama yerine %90'lık üst sınırı öğrenir: gerçek talep saatlerin yaklaşık %10'unda bunu aşar
    return LGBMRegressor(
        objective="quantile",
        alpha=0.9,
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=50,
        random_state=42,
        verbose=-1,
    )


def baseline(X):
    # Son 2 haftanın aynı saatinin ortalaması
    return (X["trips_lag_168"] + X["trips_lag_336"]) / 2


def predict(model, X, blend=True):
    # Yolculuk sayısı negatif olamaz, doğrusal model negatif tahmin edebilir
    pred = np.maximum(model.predict(X[FEATURES]), 0)
    if blend:
        # Model ile baseline farklı hatalar yapar, ortalamaları ikisinden de iyi sonuç verdi
        pred = BLEND_WEIGHT * pred + (1 - BLEND_WEIGHT) * baseline(X)
    return pred


def train(name=CHOSEN_MODEL):
    # Model seçildikten sonra doğrulama verisi de eğitime katılır, test'e dokunulmaz.
    # Ortalama ve p90 modeli tek dosyada saklanır, sürüm bilgisi tahmin tablosuna yazılır.
    train_part, valid_part, _ = split_by_time(load_features())
    data = pd.concat([train_part, valid_part])
    bundle = {
        "mean": MODELS[name]().fit(data[FEATURES], data[TARGET]),
        "p90": build_lightgbm_p90().fit(data[FEATURES], data[TARGET]),
        "version": f"{name}-blend-p90-trained-until-{data['pickup_hour'].max():%Y-%m-%d}",
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    return bundle


if __name__ == "__main__":
    bundle = train()
    print("Model kaydedildi:", MODEL_PATH, "| sürüm:", bundle["version"])
