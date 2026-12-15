# Hafta 7 - SVM kernel karşılaştırması
# Doğrusal ayrılamayan "moons" verisinde linear, poly ve rbf kernel denendi.
# Çalıştırma: bu klasörün içinde `python svm_kernels.py`

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

X, y = make_moons(n_samples=300, noise=0.25, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# karar bölgesini boyamak için grafiğin üzerine sık bir nokta ağı
xx, yy = np.meshgrid(np.linspace(-2, 3, 300), np.linspace(-1.5, 2, 300))
grid = np.c_[xx.ravel(), yy.ravel()]

plt.figure(figsize=(15, 4.5))
for i, kernel in enumerate(["linear", "poly", "rbf"]):
    model = SVC(kernel=kernel, degree=3, coef0=1, C=1)  # degree ve coef0 sadece poly için
    model.fit(X_train, y_train)

    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    print(f"{kernel:6s} train={train_acc:.3f}  test={test_acc:.3f}  support vector={model.n_support_.sum()}")

    zz = model.predict(grid).reshape(xx.shape)
    plt.subplot(1, 3, i + 1)
    plt.contourf(xx, yy, zz, alpha=0.3, cmap="coolwarm")
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolors="black")
    plt.title(f"{kernel} (test={test_acc:.2f})")

plt.savefig("outputs/svm_kernels.png", dpi=120)
