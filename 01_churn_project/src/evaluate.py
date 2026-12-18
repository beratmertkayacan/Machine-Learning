from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import cross_val_predict, cross_validate

from src.data import load_data, split
from src.train import build_model

REPORT_PATH = Path(__file__).parent.parent / "reports" / "evaluation.png"

# VARSAYIM: Gerçek şirkette bu üç sayı şu kaynaklardan gelir:
CONTACT_COST = 50       # çağrı merkezi ve indirim maliyeti (finans / operasyon)
ACCEPT_RATE = 0.3       # aranan churner'ın ikna olma ihtimali (geçmiş kampanya sonucu ya da A/B testi)
RETENTION_MONTHS = 12   # kurtarılan müşterinin ortalama kaç ay daha kalacağı (CLV / survival analizi)


def customer_value(X):
    # Müşterinin değeri veriden gelir: kendi aylık ücreti x kalacağı ay sayısı
    return X["MonthlyCharges"].to_numpy() * RETENTION_MONTHS


def profit(y_true, called, value, accept=ACCEPT_RATE, cost=CONTACT_COST):
    saved = (accept * value[called & (y_true == 1)]).sum()   # aranan ve gerçekten gidecek olanlardan kurtulanlar
    return saved - called.sum() * cost


def expected_value_rule(proba, value, accept=ACCEPT_RATE, cost=CONTACT_COST):
    # Müşteriyi ara, eğer beklenen kazanç arama maliyetinden büyükse. Tek bir eşik yok, her müşteriye ayrı karar.
    return proba * accept * value > cost


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = split(X, y)

    # 1) "Kimse gitmez" diyen model: accuracy iyi görünür, recall sıfırdır
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    pred = dummy.predict(X_test)
    print(f"Baseline (kimse gitmez): accuracy={(pred == y_test).mean():.3f}  recall={recall_score(y_test, pred):.3f}\n")

    # 2) Modelleri sadece eğitim verisi üzerinde, 5 katlı çapraz doğrulamayla kıyasla
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=42),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=42),
    }
    print(f"{'Model':22s} {'ROC-AUC':>8s} {'PR-AUC':>8s}")
    cv_pr = {}
    for name, clf in candidates.items():
        scores = cross_validate(build_model(X, clf), X_train, y_train, cv=5,
                                scoring=["roc_auc", "average_precision"])
        cv_pr[name] = scores["test_average_precision"].mean()
        print(f"{name:22s} {scores['test_roc_auc'].mean():8.3f} {cv_pr[name]:8.3f}")

    best_name = max(cv_pr, key=cv_pr.get)
    print(f"\nSeçilen model (CV PR-AUC): {best_name}")
    model = build_model(X, candidates[best_name])

    # 3) Sabit eşik seçeneği: eşik eğitim verisindeki "görülmemiş" tahminlerle seçilir, test setine dokunulmaz
    oof = cross_val_predict(model, X_train, y_train, cv=5, method="predict_proba")[:, 1]
    grid = np.arange(0.05, 0.96, 0.01)
    train_profits = [profit(y_train.to_numpy(), oof >= t, customer_value(X_train)) for t in grid]
    threshold = grid[np.argmax(train_profits)]

    # 4) Test seti: tek ölçüm
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    y_true, value = y_test.to_numpy(), customer_value(X_test)

    print(f"\nTest seti (ROC-AUC={roc_auc_score(y_true, proba):.3f}, PR-AUC={average_precision_score(y_true, proba):.3f})")
    print(f"{'Strateji':28s} {'Aranan':>7s} {'Precision':>10s} {'Recall':>7s} {'Kâr':>8s}")
    strategies = {
        "Herkesi ara": np.ones(len(y_true), dtype=bool),
        "Eşik 0.50": proba >= 0.5,
        f"Eşik {threshold:.2f} (kâr için seçildi)": proba >= threshold,
        "Müşteri başına beklenen kâr": expected_value_rule(proba, value),
    }
    for name, called in strategies.items():
        print(f"{name:28s} {called.sum():7d} {precision_score(y_true, called, zero_division=0):10.3f} "
              f"{recall_score(y_true, called):7.3f} {profit(y_true, called, value):8.0f}")

    # 5) "100 kişiyi arayabiliyoruz": en riskli 100 müşterinin kaçı gerçekten gidiyor?
    top100 = np.argsort(proba)[::-1][:100]
    print(f"\nEn riskli 100 müşteriden {y_true[top100].sum()} tanesi gerçekten gitti (rastgele 100 kişide ~{100 * y_true.mean():.0f} beklenir)")

    # 6) Duyarlılık: ikna ihtimali ve arama maliyeti varsayım olduğu için, değişirse kâr ne olur?
    print("\nBeklenen-kâr stratejisinin kârı (satır: arama maliyeti, sütun: ikna ihtimali)")
    accepts = [0.1, 0.2, 0.3, 0.5]
    print(f"{'':10s}" + "".join(f"{a:>9.0%}" for a in accepts))
    for cost in [25, 50, 100]:
        row = [profit(y_true, expected_value_rule(proba, value, a, cost), value, a, cost) for a in accepts]
        print(f"{cost:10d}" + "".join(f"{r:9.0f}" for r in row))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(grid, [profit(y_true, proba >= t, value) for t in grid], color="blue", label="sabit eşik")
    axes[0].axhline(profit(y_true, strategies["Müşteri başına beklenen kâr"], value), color="green", linestyle="--", label="müşteri başına beklenen kâr")
    axes[0].axvline(threshold, color="red", linestyle=":", label=f"seçilen eşik {threshold:.2f}")
    axes[0].set_xlabel("eşik")
    axes[0].set_ylabel("kâr")
    axes[0].legend()
    axes[1].plot(grid, [precision_score(y_true, proba >= t, zero_division=0) for t in grid], color="blue", label="precision")
    axes[1].plot(grid, [recall_score(y_true, proba >= t) for t in grid], color="red", label="recall")
    axes[1].axvline(threshold, color="black", linestyle=":")
    axes[1].set_xlabel("eşik")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(REPORT_PATH, dpi=120)
