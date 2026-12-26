import pandas as pd
from sklearn.metrics import average_precision_score

from src.data import read_raw
from src.dataset import FEATURES, TARGET
from src.decision import decide, total_cost
from src.features import build_features
from src.tracking import load_model

HISTORY_START = "2017-10-01"   # eğitimdeki gibi ilk 3 ay yalnızca kart geçmişi için
START, END = "2018-01-01", "2019-01-01"


def quarter_report(df):
    fraud = df[df[TARGET] == 1]
    nothing = total_cost(df[TARGET], df["amount"], ["approve"] * len(df))
    return pd.Series({
        "sahte": len(fraud),
        "çipli sahte payı": round((fraud["channel"] == "chip").mean(), 2),
        "PR-AUC": round(average_precision_score(df[TARGET], df["risk"]), 3),
        "müdahale edilen sahte": int((fraud["decision"] != "approve").sum()),
        "önlenen kayıp (%)": round((1 - total_cost(df[TARGET], df["amount"], df["decision"]) / nothing) * 100, 1),
    })


if __name__ == "__main__":
    raw = read_raw()
    features = build_features(raw[(raw["timestamp"] >= HISTORY_START) & (raw["timestamp"] < END)].reset_index(drop=True))
    df = features[(features["timestamp"] >= START) & features[TARGET].notna()].copy()
    df["risk"] = load_model().predict_proba(df[FEATURES])[:, 1]
    df["decision"] = decide(df["risk"], df["amount"])
    quarter = df["timestamp"].dt.to_period("Q").astype(str)
    print("2016 ortasına kadar öğrenen model 2018'de:\n")
    print(pd.DataFrame({name: quarter_report(part) for name, part in df.groupby(quarter)}).T.to_string())
