from pathlib import Path

import numpy as np
import pandas as pd

LABELS = {
    "channel": "işlem kanalı",
    "mcc": "iş kolu",
    "hour": "saat",
    "amount": "tutar",
    "hours_since_last": "son işlemden geçen süre",
    "count_1h": "son 1 saatteki işlem sayısı",
    "count_24h": "son 24 saatteki işlem sayısı",
    "spent_24h": "son 24 saatteki harcama",
    "amount_ratio": "kartın ortalamasına oranı",
    "has_error": "işlem hatası",
    "is_abroad": "yurt dışı işlem",
    "new_state": "kart için yeni yer",
    "new_merchant": "kart için yeni işyeri",
    "new_mcc": "kart için yeni iş kolu",
}
CHART_PATH = Path(__file__).parent.parent / "reports" / "shap_importance.png"


def shap_values(model, X):
    """Her özelliğin riski ne kadar artırdığı (+) ya da azalttığı (-). LightGBM bunu kendi içinde hesaplar."""
    prepared = model[:-1].transform(X)
    # Son sütun başlangıç değeridir (ortalama risk), özelliklere ait değildir
    values = model[-1].booster_.predict(prepared, pred_contrib=True)[:, :-1]
    return pd.DataFrame(values, columns=prepared.columns, index=X.index)


def reasons(values, n=3):
    """Bir işlemin riskini en çok artıran n özellik."""
    top = values[values > 0].sort_values(ascending=False).head(n)
    return [LABELS[name] for name in top.index]


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    from src.dataset import FEATURES, TARGET, load_splits
    from src.tracking import FIRST_VERSION, load_model

    model = load_model(FIRST_VERSION)
    _, valid, _ = load_splits()
    risk = model.predict_proba(valid[FEATURES])[:, 1]

    # Bütün işlemlerin ortalaması alınırsa sıradan işlemler baskın çıkar, bu yüzden riskli bulunanlara bakılır
    risky = valid[risk > 0.05]
    values = shap_values(model, risky[FEATURES])
    importance = values.abs().mean().sort_values()
    print("Riskli bulunan", len(risky), "işlemde özelliklerin ortalama etkisi:\n")
    print(importance[::-1].round(2).rename(LABELS).to_string())

    CHART_PATH.parent.mkdir(exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.barh(importance.rename(LABELS).index, importance.values, color="blue")
    plt.xlabel("ortalama SHAP etkisi (mutlak değer)")
    plt.title("Riskli bulunan işlemlerde özelliklerin etkisi")
    plt.tight_layout()
    plt.savefig(CHART_PATH, dpi=120)

    print("\nEn riskli 3 sahte işlem ve nedenleri:")
    top = pd.Series(risk, index=valid.index)[valid[TARGET] == 1].nlargest(3)
    for index, value in top.items():
        row = valid.loc[index]
        print(f"  {row['timestamp']}  {row['amount']:.2f} $  risk {value:.3f}  ->  {', '.join(reasons(values.loc[index]))}")
