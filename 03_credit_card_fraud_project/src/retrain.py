import sys

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.dataset import FEATURES_V2, TARGET, labeled
from src.decision import decide
from src.features import FEATURES_PATH
from src.models import build_lightgbm, risk_score
from src.monitor import saving
from src.tracking import MODEL_NAME, load_model, promote, start_tracking
from src.train import REGULARIZED

WINDOW_MONTHS = 24    # daha kısa pencere eski dolandırıcılık türlerini unutuyor
NORMAL_SHARE = 0.25   # hız için normal işlemlerin dörtte biri kullanılır

# Yeniden eğitim 1 Ocak 2019'da yapılıyormuş gibi. Etiketler 1 ay geç geldiği için bilinen son ay Kasım 2018'dir.
# Bilinen son 3 ay eğitime girmez, adayla mevcut modeli yarıştırmak için ayrılır.
COMPARE_START, COMPARE_END = pd.Timestamp("2018-09-01"), pd.Timestamp("2018-12-01")
LATER_START = pd.Timestamp("2019-01-01")


def fit_window(df, end, features, months=WINDOW_MONTHS):
    """end tarihinden önceki son aylarla model eğitir."""
    train = df[(df["timestamp"] >= end - pd.DateOffset(months=months)) & (df["timestamp"] < end)]
    fraud = train[train[TARGET] == 1]
    normal = train[train[TARGET] == 0].sample(frac=NORMAL_SHARE, random_state=42)
    data = pd.concat([fraud, normal])
    # Azaltılan normal işlemler 4 kat ağırlık alır, böylece riskler abartılmaz
    weight = np.where(data[TARGET] == 1, 1, 1 / NORMAL_SHARE)
    model = build_lightgbm(features, **REGULARIZED)
    return model.fit(data[features], data[TARGET], lgbmclassifier__sample_weight=weight)


def evaluate(model, df):
    risk = risk_score(model, df)
    decided = df.assign(decision=decide(risk, df["amount"]))
    fraud = decided[decided[TARGET] == 1]
    return {
        "pr_auc": average_precision_score(df[TARGET], risk),
        "saving": saving(decided),
        "stopped_fraud": int((fraud["decision"] != "approve").sum()),
        "total_fraud": len(fraud),
    }


if __name__ == "__main__":
    df = labeled(pd.read_parquet(FEATURES_PATH))
    recent = df[(df["timestamp"] >= COMPARE_START) & (df["timestamp"] < COMPARE_END)]
    later = df[df["timestamp"] >= LATER_START]
    champion = load_model()
    challenger = fit_window(df, COMPARE_START, FEATURES_V2)

    old, new = evaluate(champion, recent), evaluate(challenger, recent)
    print("Yarış (Eylül-Kasım 2018), kararı bu belirler:\n")
    print(pd.DataFrame({"champion": old, "aday": new}).T.round(3).to_string())
    print("\nSonrası (Ocak-Ekim 2019), yalnızca kontrol:\n")
    print(pd.DataFrame({"champion": evaluate(champion, later), "aday": evaluate(challenger, later)}).T.round(3).to_string())

    if new["saving"] <= old["saving"]:
        print("\nAday mevcut modeli geçemedi, değişiklik yapılmadı")
    elif "--promote" in sys.argv:
        start_tracking()
        with mlflow.start_run(run_name="retrain_2018_09"):
            mlflow.log_params({**REGULARIZED, "n_features": len(FEATURES_V2), "window_months": WINDOW_MONTHS, "train_end": str(COMPARE_START.date())})
            mlflow.log_metrics(new)
            info = mlflow.sklearn.log_model(challenger, name="retrain_2018_09", serialization_format="cloudpickle",
                                            pyfunc_predict_fn="predict_proba", registered_model_name=MODEL_NAME)
        promote(info.registered_model_version)
    else:
        print("\nAday daha iyi. Kaydedip canlıya almak için: python -m src.retrain --promote")
