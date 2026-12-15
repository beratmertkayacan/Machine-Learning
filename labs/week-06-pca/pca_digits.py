# Hafta 6 - PCA ile rakam (digits) verisini sıkıştırma
# Her rakam 8x8 = 64 piksel. Denenenler:
#   1. kaç bileşen varyansın ne kadarını açıklıyor
#   2. bileşen sayısı azalınca sınıflandırma doğruluğu ne oluyor
#   3. az bileşenle geri oluşturulan rakam nasıl görünüyor
# Çalıştırma: bu klasörün içinde `python pca_digits.py`

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

digits = load_digits()
X, y = digits.data, digits.target
print("Veri şekli:", X.shape)

# 1) tüm bileşenlerle PCA, kümülatif açıklanan varyans
pca = PCA().fit(X)
cumulative = np.cumsum(pca.explained_variance_ratio_)
n_95 = np.argmax(cumulative >= 0.95) + 1
print(f"Varyansın %95'i için {n_95} bileşen gerekiyor (toplam 64)")

# 2) farklı bileşen sayılarıyla doğruluk (5-fold CV)
components = [2, 5, 10, 20, 40]
accuracies = []
for n in components:
    X_reduced = PCA(n_components=n).fit_transform(X)
    acc = cross_val_score(LogisticRegression(max_iter=2000), X_reduced, y, cv=5).mean()
    accuracies.append(acc)
    print(f"{n} bileşen -> doğruluk {acc:.3f}")

full_acc = cross_val_score(LogisticRegression(max_iter=2000), X, y, cv=5).mean()
print(f"PCA yok (64 piksel) -> doğruluk {full_acc:.3f}")

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(range(1, 65), cumulative, color="blue")
plt.axhline(0.95, color="red", linestyle="--")
plt.xlabel("Bileşen sayısı")
plt.ylabel("Kümülatif açıklanan varyans")

plt.subplot(1, 2, 2)
plt.plot(components, accuracies, marker="o", color="green")
plt.axhline(full_acc, color="red", linestyle="--", label="64 piksel")
plt.xlabel("Bileşen sayısı")
plt.ylabel("Doğruluk")
plt.legend()
plt.savefig("outputs/pca_variance_accuracy.png", dpi=120)

# 3) ilk rakamı farklı bileşen sayılarıyla geri oluştur
sample = X[0]
plt.figure(figsize=(12, 2.5))
plt.subplot(1, 6, 1)
plt.imshow(sample.reshape(8, 8), cmap="gray")
plt.title("orijinal")
plt.axis("off")

for i, n in enumerate(components):
    p = PCA(n_components=n).fit(X)
    restored = p.inverse_transform(p.transform([sample]))
    plt.subplot(1, 6, i + 2)
    plt.imshow(restored.reshape(8, 8), cmap="gray")
    plt.title(f"{n} bileşen")
    plt.axis("off")
plt.savefig("outputs/pca_reconstruction.png", dpi=120)
