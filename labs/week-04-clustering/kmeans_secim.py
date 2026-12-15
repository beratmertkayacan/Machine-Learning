# Hafta 4 - K seçimi (elbow, silhouette) ve K-Means++
# Çalıştırma: bu klasörün içinde `python kmeans_secim.py`

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

X, _ = make_blobs(n_samples=500, centers=5, cluster_std=0.9, random_state=3)
X = StandardScaler().fit_transform(X)  # K-Means mesafeye bakar, o yüzden ölçeklendi

# 1) farklı K değerleri için inertia (elbow) ve silhouette
k_values = range(2, 11)
inertias = []
silhouettes = []
for k in k_values:
    model = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    inertias.append(model.inertia_)
    silhouettes.append(silhouette_score(X, model.labels_))

best_k = list(k_values)[np.argmax(silhouettes)]
print("Silhouette'e göre en iyi K:", best_k)

# 2) random başlangıç ile k-means++ başlangıcı, 30 farklı seed ile
# n_init=1: sadece başlangıç yönteminin etkisini görmek için
random_inertias = []
random_iters = []
pp_inertias = []
pp_iters = []
for seed in range(30):
    m = KMeans(n_clusters=5, init="random", n_init=1, random_state=seed).fit(X)
    random_inertias.append(m.inertia_)
    random_iters.append(m.n_iter_)

    m = KMeans(n_clusters=5, init="k-means++", n_init=1, random_state=seed).fit(X)
    pp_inertias.append(m.inertia_)
    pp_iters.append(m.n_iter_)

print(f"random    -> ortalama inertia={np.mean(random_inertias):.2f}, iterasyon={np.mean(random_iters):.1f}")
print(f"k-means++ -> ortalama inertia={np.mean(pp_inertias):.2f}, iterasyon={np.mean(pp_iters):.1f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].plot(k_values, inertias, marker="o", color="blue")
axes[0].set_title("Elbow")
axes[0].set_xlabel("K")
axes[0].set_ylabel("inertia")

axes[1].plot(k_values, silhouettes, marker="o", color="green")
axes[1].axvline(best_k, color="red", linestyle="--")
axes[1].set_title("Silhouette")
axes[1].set_xlabel("K")

axes[2].boxplot([random_inertias, pp_inertias], tick_labels=["random", "k-means++"])
axes[2].set_title("30 denemede inertia (K=5)")

plt.savefig("outputs/kmeans_secim.png", dpi=120)
