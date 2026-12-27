import sys

import mlflow
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss

from src.dataset import FEATURES, TARGET, load_splits
from src.metrics import alarm_report, riskiest
from src.models import build_lightgbm, build_logistic
from src.tracking import MODEL_NAME, start_tracking

HISTORY = ["hours_since_last", "count_1h", "count_24h", "spent_24h", "amount_ratio", "new_merchant", "new_mcc"]
NO_HISTORY = [name for name in FEATURES if name not in HISTORY]

BASE = {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 100}
# Sahte işlem az olduğu için model birkaç örneğe bakıp aşırı emin olabiliyor.
# reg_lambda bunu frenler: skor yükseldi ve eğitimden eğitime oynaması azaldı.
REGULARIZED = {**BASE, "reg_lambda": 10}

# Her deneyde tek bir şey değiştirilir, böylece farkın nereden geldiği bilinir.
# normals_per_fraud: eğitimde her sahte işlem için tutulan normal işlem sayısı (yoksa hepsi)
EXPERIMENTS = {
    "logistic": {"model": "logistic"},
    "lightgbm_default": {"model": "lightgbm", "params": BASE},
    "lightgbm_regularized": {"model": "lightgbm", "params": REGULARIZED},
    "lightgbm_no_history": {"model": "lightgbm", "params": REGULARIZED, "features": NO_HISTORY},
    "lightgbm_weighted": {"model": "lightgbm", "params": {**REGULARIZED, "scale_pos_weight": 10}},
    "lightgbm_undersampled": {"model": "lightgbm", "params": REGULARIZED, "normals_per_fraud": 20},
}

CHOSEN = "lightgbm_regularized"   # doğrulamada en iyi sonucu veren deney


def undersample(train, normals_per_fraud):
    fraud = train[train[TARGET] == 1]
    normal = train[train[TARGET] == 0].sample(len(fraud) * normals_per_fraud, random_state=42)
    return pd.concat([fraud, normal])


def score_model(y, amount, score):
    report = alarm_report(y, amount, riskiest(score, 1000))
    return {
        "pr_auc": average_precision_score(y, score),
        "log_loss": log_loss(y, score),
        "precision_top1000": report["precision"],
        "recall_top1000": report["recall"],
        "amount_caught_top1000": report["yakalanan tutar"],
        # 1'e yakınsa olasılıklar gerçekçidir, 3 ise model riski ortalama 3 kat abartıyor demektir
        "predicted_vs_actual": score.mean() / y.mean(),
    }


def run(name, train, valid, register=False):
    config = EXPERIMENTS[name]
    features = config.get("features", FEATURES)
    params = config.get("params", {})
    normals = config.get("normals_per_fraud")

    with mlflow.start_run(run_name=name):
        mlflow.log_params({"model": config["model"], "n_features": len(features), "normals_per_fraud": normals, **params})
        model = build_logistic() if config["model"] == "logistic" else build_lightgbm(features, **params)
        data = undersample(train, normals) if normals else train
        model.fit(data[features], data[TARGET])

        metrics = score_model(valid[TARGET], valid["amount"], model.predict_proba(valid[features])[:, 1])
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name=name, serialization_format="cloudpickle", pyfunc_predict_fn="predict_proba",
                                 registered_model_name=MODEL_NAME if register else None)
    return metrics


if __name__ == "__main__":
    # --register: seçilen model Model Registry'ye yeni sürüm olarak eklenir
    register = "--register" in sys.argv
    names = [name for name in sys.argv[1:] if name != "--register"] or list(EXPERIMENTS)
    start_tracking()
    train, valid, _ = load_splits()   # test en sona kadar kullanılmaz
    results = {}
    for name in names:
        results[name] = run(name, train, valid, register and name == CHOSEN)
        print("bitti:", name)
    print(pd.DataFrame(results).T.sort_values("pr_auc", ascending=False).round(3).to_string())
