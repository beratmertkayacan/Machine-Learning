# Hafta 7 - Gerçek veride SVM: ölçekleme ve GridSearchCV
# breast_cancer verisinde (569 hasta, 30 özellik) tümörün iyi huylu mu kötü huylu mu olduğu tahmin edildi.
# Çalıştırma: bu klasörün içinde `python svm_grid_search.py`

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.25, random_state=0, stratify=data.target
)

# 1) ölçeklemeden
svm = SVC(kernel="rbf").fit(X_train, y_train)
print("Ölçeksiz SVM test doğruluğu:", round(svm.score(X_test, y_test), 3))

# 2) ölçekleyerek (scaler sadece eğitim verisinden öğreniyor)
pipe = Pipeline([("scaler", StandardScaler()), ("svm", SVC(kernel="rbf"))])
pipe.fit(X_train, y_train)
print("Ölçekli SVM test doğruluğu :", round(pipe.score(X_test, y_test), 3))

# 3) en iyi kernel, C ve gamma için grid search ("svm__" pipeline'daki adımın adı)
param_grid = {
    "svm__kernel": ["linear", "rbf"],
    "svm__C": [0.1, 1, 10, 100],
    "svm__gamma": ["scale", 0.001, 0.01, 0.1],
}
grid = GridSearchCV(pipe, param_grid, cv=5)
grid.fit(X_train, y_train)

print("\nEn iyi parametreler:", grid.best_params_)
print("CV doğruluğu       :", round(grid.best_score_, 3))
print("Test doğruluğu     :", round(grid.score(X_test, y_test), 3))

# en iyi 5 deneme
results = pd.DataFrame(grid.cv_results_)
print("\nEn iyi 5 deneme:")
print(results.sort_values("rank_test_score")[["params", "mean_test_score"]].head(5).to_string(index=False))

y_pred = grid.predict(X_test)
print("\n", classification_report(y_test, y_pred, target_names=data.target_names))

ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=data.target_names, cmap="Blues")
plt.title("Test seti confusion matrix")
plt.savefig("outputs/svm_grid_search.png", dpi=120)
