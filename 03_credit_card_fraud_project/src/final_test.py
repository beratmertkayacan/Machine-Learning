import sys

import mlflow
import pandas as pd
from sklearn.metrics import average_precision_score

from src.cost_report import strategies, summarize
from src.dataset import FEATURES, TARGET, load_splits
from src.decision import decide, total_cost
from src.models import build_logistic
from src.tracking import MODEL_NAME, load_model

# Kabul şartları test sonucu görülmeden yazıldı, sonuca bakılarak değiştirilmez.
# Doğrulamadaki değerler 0.16 ve 0.86 idi. Test daha az sahte işlem içerdiği için pay bırakıldı.
MIN_PR_AUC_GAIN = 0.05   # lojistik regresyona göre en az bu kadar iyi olmalı
MIN_SAVING = 0.75        # hepsini onaylamaya göre kaybın en az bu kadarını önlemeli


def check(df, risk, baseline_risk):
    y, amount = df[TARGET], df["amount"]
    pr_auc = average_precision_score(y, risk)
    baseline = average_precision_score(y, baseline_risk)
    nothing = total_cost(y, amount, ["approve"] * len(df))
    saving = 1 - total_cost(y, amount, decide(risk, amount)) / nothing
    accepted = pr_auc - baseline >= MIN_PR_AUC_GAIN and saving >= MIN_SAVING
    return {"pr_auc": pr_auc, "baseline_pr_auc": baseline, "saving": saving, "accepted": accepted}


if __name__ == "__main__":
    train, valid, test = load_splits()
    data, title = (valid, "DOĞRULAMA") if "--valid" in sys.argv else (test, "TEST (Ekim-Aralık 2016)")
    risk = load_model().predict_proba(data[FEATURES])[:, 1]
    baseline_risk = build_logistic().fit(train[FEATURES], train[TARGET]).predict_proba(data[FEATURES])[:, 1]

    print(f"{title}: {len(data)} işlem, {data[TARGET].sum()} sahte\n")
    print(pd.DataFrame({name: summarize(data, d) for name, d in strategies(data, risk).items()}).T.to_string())
    result = check(data, risk, baseline_risk)
    print(f"\nPR-AUC: {result['pr_auc']:.3f} | lojistik regresyon: {result['baseline_pr_auc']:.3f}")
    print(f"önlenen kayıp: %{result['saving'] * 100:.1f}")
    print("kabul şartları:", "SAĞLANDI" if result["accepted"] else "SAĞLANMADI")

    if "--promote" in sys.argv and result["accepted"] and data is test:
        client = mlflow.MlflowClient()
        version = max(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'"))
        client.set_registered_model_alias(MODEL_NAME, "champion", str(version))
        print(f"{MODEL_NAME} sürüm {version} artık champion")
