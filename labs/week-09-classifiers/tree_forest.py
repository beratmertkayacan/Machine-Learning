# Hafta 9 - Decision Tree ve Random Forest
#   1. ağaç derinliği arttıkça overfitting oluyor mu
#   2. gini ile entropy arasında fark var mı
#   3. Random Forest tek ağaçtan daha iyi mi
# Çalıştırma: bu klasörün içinde `python tree_forest.py`

import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.25, random_state=0, stratify=data.target
)

# 1) derinliğe göre eğitim doğruluğu ve 5-fold CV doğruluğu
depths = range(1, 16)
train_scores = []
cv_scores = []
for depth in depths:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=0)
    cv_scores.append(cross_val_score(tree, X_train, y_train, cv=5).mean())
    tree.fit(X_train, y_train)
    train_scores.append(tree.score(X_train, y_train))
    print(f"derinlik={depth:2d}  train={train_scores[-1]:.3f}  cv={cv_scores[-1]:.3f}")

best_depth = depths[cv_scores.index(max(cv_scores))]
print("CV'ye göre en iyi derinlik:", best_depth)

# 2) gini ve entropy
print()
for criterion in ["gini", "entropy"]:
    tree = DecisionTreeClassifier(criterion=criterion, max_depth=best_depth, random_state=0)
    score = cross_val_score(tree, X_train, y_train, cv=5).mean()
    print(f"{criterion:8s} cv={score:.3f}")

# 3) tek ağaç ve random forest
tree = DecisionTreeClassifier(max_depth=best_depth, random_state=0)
forest = RandomForestClassifier(n_estimators=100, random_state=0)
tree_cv = cross_val_score(tree, X_train, y_train, cv=5).mean()
forest_cv = cross_val_score(forest, X_train, y_train, cv=5).mean()
tree.fit(X_train, y_train)
forest.fit(X_train, y_train)
print(f"\nDecision Tree  cv={tree_cv:.3f}  test={tree.score(X_test, y_test):.3f}")
print(f"Random Forest  cv={forest_cv:.3f}  test={forest.score(X_test, y_test):.3f}")

plt.figure(figsize=(13, 4.5))
plt.subplot(1, 2, 1)
plt.plot(depths, train_scores, marker="o", color="blue", label="train")
plt.plot(depths, cv_scores, marker="o", color="red", label="cv")
plt.xlabel("max_depth")
plt.ylabel("doğruluk")
plt.legend()

# random forest'a göre en önemli 10 özellik
order = forest.feature_importances_.argsort()[-10:]
plt.subplot(1, 2, 2)
plt.barh(data.feature_names[order], forest.feature_importances_[order], color="green")
plt.title("En önemli 10 özellik (Random Forest)")

plt.tight_layout()
plt.savefig("outputs/tree_forest.png", dpi=120)
