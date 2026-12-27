"""Zaman ileri sarılarak dört bakım stratejisi karşılaştırılır. Etiketlerin 1 ay geç geldiği varsayılır."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.dataset import FEATURES, FEATURES_V2, TARGET, labeled
from src.decision import decide, total_cost
from src.features import FEATURES_PATH
from src.models import risk_score
from src.retrain import fit_window

FIRST_TRAIN_END = pd.Timestamp("2016-07-01")
LABEL_DELAY = pd.DateOffset(months=1)
CHART_PATH = Path(__file__).parent.parent / "reports" / "backtest.png"
STRATEGIES = {
    "model hiç değişmez": (FEATURES, False),
    "yalnızca yeni özellikler": (FEATURES_V2, False),
    "yalnızca yeniden eğitim": (FEATURES, True),
    "yeniden eğitim + yeni özellikler": (FEATURES_V2, True),
}

if __name__ == "__main__":
    df = labeled(pd.read_parquet(FEATURES_PATH))
    rows = []
    for name, (features, retrain) in STRATEGIES.items():
        model = None if retrain else fit_window(df, FIRST_TRAIN_END, features)
        for quarter in pd.period_range("2018Q1", "2019Q3", freq="Q"):
            if retrain:
                model = fit_window(df, quarter.start_time - LABEL_DELAY, features)
            part = df[(df["timestamp"] >= quarter.start_time) & (df["timestamp"] <= quarter.end_time)]
            decisions = decide(risk_score(model, part), part["amount"])
            rows.append({"strateji": name, "çeyrek": str(quarter),
                         "maliyet": total_cost(part[TARGET], part["amount"], decisions),
                         "müdahalesiz": total_cost(part[TARGET], part["amount"], ["approve"] * len(part))})
        print("bitti:", name)

    result = pd.DataFrame(rows)
    total = result.groupby("strateji")[["maliyet", "müdahalesiz"]].sum()
    table = result.assign(saving=1 - result["maliyet"] / result["müdahalesiz"]).pivot(index="strateji", columns="çeyrek", values="saving")
    table["toplam"] = 1 - total["maliyet"] / total["müdahalesiz"]
    print("\nÖnlenen kayıp (%):\n")
    print((table * 100).round(0).astype(int).loc[list(STRATEGIES)].to_string())

    plt.figure(figsize=(9, 4.5))
    for name, color in zip(STRATEGIES, ["gray", "orange", "blue", "green"]):
        plt.plot(table.columns[:-1], table.loc[name].iloc[:-1] * 100, marker="o", color=color, label=name)
    plt.ylabel("önlenen kayıp (%)")
    plt.title("Dolandırıcılığın şekli değiştikten sonra bakım stratejileri")
    plt.ylim(-10, 125)   # üstte açıklama kutusuna yer kalsın
    plt.legend(loc="upper center", ncol=2)
    plt.tight_layout()
    plt.savefig(CHART_PATH, dpi=120)
