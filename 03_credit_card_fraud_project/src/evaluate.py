import pandas as pd
from sklearn.metrics import average_precision_score

from src.dataset import FEATURES, TARGET, load_splits
from src.metrics import alarm_report, riskiest
from src.models import build_logistic


def rules(df):
    """Veri keşfinden çıkan işaretler: önce tek tek, sonra birlikte."""
    online = df["channel"] == "online"
    new_merchant = df["new_merchant"] == 1
    recent = df["hours_since_last"] < 2
    return {
        "kural: online": online,
        "kural: yeni işyeri": new_merchant,
        "kural: son işlem < 2 saat": recent,
        "kural: online + yeni işyeri": online & new_merchant,
        "kural: online + yeni işyeri + < 2 saat": online & new_merchant & recent,
    }


if __name__ == "__main__":
    train, valid, _ = load_splits()   # test en sona kadar kullanılmaz
    y, amount = valid[TARGET], valid["amount"]

    rows = {name: alarm_report(y, amount, alarm) for name, alarm in rules(valid).items()}

    model = build_logistic().fit(train[FEATURES], train[TARGET])
    score = model.predict_proba(valid[FEATURES])[:, 1]
    # Adil karşılaştırma için model, iki kural kadar alarm verdiğinde de ölçülür
    for n in (rows["kural: online + yeni işyeri + < 2 saat"]["alarm"], 1000, rows["kural: online + yeni işyeri"]["alarm"]):
        rows[f"lojistik regresyon, en riskli {n}"] = alarm_report(y, amount, riskiest(score, n))

    print(f"DOĞRULAMA (Temmuz-Eylül 2016): {len(valid)} işlem, {y.sum()} sahte\n")
    print(pd.DataFrame(rows).T.astype({"alarm": int}).round(3).to_string())
    print(f"\nlojistik regresyon PR-AUC: {average_precision_score(y, score):.3f} (rastgele tahmin: {y.mean():.3f})")
