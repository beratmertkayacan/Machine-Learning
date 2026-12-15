# Hafta 4 - K-Means'i NumPy ile sıfırdan yazma
#
# Adımlar:
#   1. k tane başlangıç merkezi seç
#   2. her noktayı en yakın merkeze ata
#   3. her kümenin merkezini üyelerinin ortalaması yap
#   4. merkezler değişmeyene kadar 2. ve 3. adımı tekrarla
# Çalıştırma: bu klasörün içinde `python kmeans_scratch.py`

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs


def kmeans(X, k, max_iter=100, seed=0):
    rng = np.random.default_rng(seed)

    # başlangıç merkezleri: veriden rastgele k nokta
    centers = X[rng.choice(len(X), size=k, replace=False)]

    for i in range(max_iter):
        # her nokta ile her merkez arasındaki mesafe (n x k)
        distances = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        labels = distances.argmin(axis=1)

        # merkezleri kümelerinin ortalamasına taşı
        new_centers = centers.copy()
        for j in range(k):
            members = X[labels == j]
            if len(members) > 0:
                new_centers[j] = members.mean(axis=0)
            else:
                # boş küme: merkeze hiç nokta düşmediyse en uzak nokta yeni merkez olsun
                new_centers[j] = X[distances.min(axis=1).argmax()]

        # merkezler değişmiyorsa dur
        if np.allclose(new_centers, centers):
            break
        centers = new_centers

    # inertia: noktaların kendi merkezine uzaklığının kareleri toplamı
    inertia = ((X - centers[labels]) ** 2).sum()
    return labels, centers, inertia


X, _ = make_blobs(n_samples=400, centers=4, cluster_std=1.0, random_state=7)

# sonuç başlangıç merkezlerine bağlı, o yüzden farklı seed'lerle denenip en iyisi alındı
best = None
for seed in range(10):
    result = kmeans(X, 4, seed=seed)
    print(f"seed={seed}  inertia={result[2]:.1f}")
    if best is None or result[2] < best[2]:
        best = result
labels, centers, inertia = best

# kontrol için sklearn'in sonucu
sk = KMeans(n_clusters=4, n_init=10, random_state=0).fit(X)
print(f"\nKendi K-Means inertia: {inertia:.1f}")
print(f"sklearn inertia      : {sk.inertia_:.1f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].scatter(X[:, 0], X[:, 1], c=labels, s=18)
axes[0].scatter(centers[:, 0], centers[:, 1], c="red", marker="X", s=150)
axes[0].set_title(f"Kendi K-Means (inertia={inertia:.0f})")

axes[1].scatter(X[:, 0], X[:, 1], c=sk.labels_, s=18)
axes[1].scatter(sk.cluster_centers_[:, 0], sk.cluster_centers_[:, 1], c="red", marker="X", s=150)
axes[1].set_title(f"sklearn KMeans (inertia={sk.inertia_:.0f})")

plt.savefig("outputs/kmeans_scratch.png", dpi=120)
