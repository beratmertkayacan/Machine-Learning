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

# VARSAYIM: Gerçek şirkette bu sayıları finans ve pazarlama verir, buradakiler örnek.
CONTACT_COST = 50      # bir müşteriyi arayıp indirim sunmanın maliyeti
SAVE_VALUE = 500       # kaybedilecek bir müşterinin şirkete değeri
ACCEPT_RATE = 0.3      # aranan gerçek churner'ın kalmaya ikna olma ihtimali


def profit(y_true, proba, threshold):
    called = proba >= threshold
    saved = (called & (y_true == 1)).sum() * ACCEPT_RATE * SAVE_VALUE
    return saved - called.sum() * CONTACT_COST


def best_threshold(y_true, proba):
    thresholds = np.arange(0.05, 0.96, 0.01)
    return thresholds[np.argmax([profit(y_true, proba, t) for t in thresholds])], thresholds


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

    # 3) Eşiği eğitim verisindeki "görülmemiş" tahminlerle seç, test setine dokunma
    oof = cross_val_predict(model, X_train, y_train, cv=5, method="predict_proba")[:, 1]
    threshold, grid = best_threshold(y_train.to_numpy(), oof)
    print(f"Kâr getiren eşik: {threshold:.2f}  (varsayılan 0.50)")

    # 4) Test seti: tek ölçüm
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    y_true = y_test.to_numpy()

    print(f"\nTest seti (ROC-AUC={roc_auc_score(y_true, proba):.3f}, PR-AUC={average_precision_score(y_true, proba):.3f})")
    print(f"{'Eşik':>6s} {'Aranan':>7s} {'Precision':>10s} {'Recall':>7s} {'Kâr':>8s}")
    for t in [0.5, threshold]:
        pred = proba >= t
        print(f"{t:6.2f} {pred.sum():7d} {precision_score(y_true, pred):10.3f} {recall_score(y_true, pred):7.3f} {profit(y_true, proba, t):8.0f}")
    print(f"Herkesi arasak kâr: {profit(y_true, proba, 0.0):.0f}")

    # 5) "100 kişiyi arayabiliyoruz": en riskli 100 müşterinin kaçı gerçekten gidiyor?
    top100 = np.argsort(proba)[::-1][:100]
    print(f"\nEn riskli 100 müşteriden {y_true[top100].sum()} tanesi gerçekten gitti (rastgele 100 kişide ~{100 * y_true.mean():.0f} beklenir)")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(grid, [profit(y_true, proba, t) for t in grid], color="blue")
    axes[0].axvline(threshold, color="red", linestyle="--", label=f"seçilen eşik {threshold:.2f}")
    axes[0].set_xlabel("eşik")
    axes[0].set_ylabel("kâr")
    axes[0].legend()
    precisions = [precision_score(y_true, proba >= t, zero_division=0) for t in grid]
    recalls = [recall_score(y_true, proba >= t) for t in grid]
    axes[1].plot(grid, precisions, color="blue", label="precision")
    axes[1].plot(grid, recalls, color="red", label="recall")
    axes[1].axvline(threshold, color="black", linestyle="--")
    axes[1].set_xlabel("eşik")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(REPORT_PATH, dpi=120)
