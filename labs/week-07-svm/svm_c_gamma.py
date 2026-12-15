# Hafta 7 - SVM'de C ve gamma etkisi (rbf kernel)
#   C     : hataya verilen ceza. Büyük C sınırı noktalara yaklaştırır.
#   gamma : bir noktanın etki alanı. Büyük gamma çok kıvrımlı sınır çıkarır.
# İkisi de büyükse model ezberlemeye (overfitting) başlar.
# Çalıştırma: bu klasörün içinde `python svm_c_gamma.py`

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

X, y = make_moons(n_samples=200, noise=0.3, random_state=1)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1, stratify=y
)

xx, yy = np.meshgrid(np.linspace(-2, 3, 250), np.linspace(-1.5, 2, 250))
grid = np.c_[xx.ravel(), yy.ravel()]

plt.figure(figsize=(12, 11))
plot_no = 1
for C in [0.1, 1, 100]:
    for gamma in [0.1, 1, 50]:
        model = SVC(kernel="rbf", C=C, gamma=gamma).fit(X_train, y_train)
        train_acc = model.score(X_train, y_train)
        test_acc = model.score(X_test, y_test)
        print(f"C={C:<5} gamma={gamma:<4} train={train_acc:.3f}  test={test_acc:.3f}")

        zz = model.predict(grid).reshape(xx.shape)
        plt.subplot(3, 3, plot_no)
        plt.contourf(xx, yy, zz, alpha=0.3, cmap="coolwarm")
        plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap="coolwarm", edgecolors="black")
        plt.title(f"C={C}, gamma={gamma}\ntrain={train_acc:.2f} test={test_acc:.2f}")
        plot_no += 1

plt.tight_layout()
plt.savefig("outputs/svm_c_gamma.png", dpi=110)
