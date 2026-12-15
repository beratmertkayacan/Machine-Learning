# Hafta 12 - Ensemble yöntemleri
# Tek bir karar ağacı ile voting, bagging, random forest, boosting ve stacking
# aynı veride, aynı 5-fold cross validation ile karşılaştırıldı.
# Çalıştırma: bu klasörün içinde `python ensemble_methods.py`

import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)

# voting ve stacking için birbirinden farklı üç temel model
log_reg = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression())])
knn = Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier())])
tree = DecisionTreeClassifier(max_depth=5, random_state=0)
base_models = [("log_reg", log_reg), ("knn", knn), ("tree", tree)]

models = [
    ("Decision Tree", tree),
    ("Hard Voting", VotingClassifier(base_models, voting="hard")),
    ("Soft Voting", VotingClassifier(base_models, voting="soft")),
    ("Bagging", BaggingClassifier(tree, n_estimators=100, random_state=0)),
    ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=0)),
    ("AdaBoost", AdaBoostClassifier(n_estimators=100, random_state=0)),
    ("Gradient Boosting", GradientBoostingClassifier(random_state=0)),
    ("Stacking", StackingClassifier(base_models, final_estimator=LogisticRegression())),
]

names = []
scores = []
for name, model in models:
    score = cross_val_score(model, X, y, cv=5).mean()
    names.append(name)
    scores.append(score)
    print(f"{name:18s} {score:.3f}")

# out-of-bag: her ağacın eğitimde görmediği örneklerle, ayrı test seti olmadan ölçüm
forest = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=0).fit(X, y)
print(f"\nRandom Forest out-of-bag doğruluğu: {forest.oob_score_:.3f}")

colors = ["red"] + ["blue"] * (len(names) - 1)  # tek ağaç kırmızı, ensemble'lar mavi
plt.figure(figsize=(8, 4.5))
plt.barh(names, scores, color=colors)
plt.xlim(0.88, 1.0)
plt.xlabel("5-fold CV doğruluğu")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("outputs/ensemble_methods.png", dpi=120)
