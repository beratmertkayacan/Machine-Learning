# Hafta 10 - Logistic regression'ı NumPy ile yazma ve vektörizasyon
#   1. tahminler önce for döngüsüyle, sonra tek matris çarpımıyla hesaplanıp süreleri ölçüldü
#   2. vektörize haliyle gradient descent ile model eğitildi ve sklearn ile karşılaştırıldı
# Çalıştırma: bu klasörün içinde `python logistic_regression_numpy.py`

import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.25, random_state=0, stratify=data.target
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

m, n = X_train.shape   # m: örnek sayısı, n: özellik sayısı
w = np.zeros(n)
b = 0

# 1) for döngüsü ve vektörizasyon
start = time.time()
for repeat in range(100):
    preds_loop = []
    for i in range(m):
        z = b
        for j in range(n):
            z += w[j] * X_train[i, j]
        preds_loop.append(sigmoid(z))
loop_time = time.time() - start

start = time.time()
for repeat in range(100):
    preds_vec = sigmoid(X_train @ w + b)
vec_time = time.time() - start

print("Sonuçlar aynı mı:", np.allclose(preds_loop, preds_vec))
print(f"for döngüsü : {loop_time:.3f} sn")
print(f"vektörize   : {vec_time:.4f} sn  (yaklaşık {loop_time / vec_time:.0f} kat hızlı)")

# 2) gradient descent ile eğitim
learning_rate = 0.1
losses = []
for epoch in range(1000):
    p = sigmoid(X_train @ w + b)

    # binary cross entropy (log içine 0 girmesin diye çok küçük bir sayı eklendi)
    loss = -np.mean(y_train * np.log(p + 1e-9) + (1 - y_train) * np.log(1 - p + 1e-9))
    losses.append(loss)

    dw = X_train.T @ (p - y_train) / m
    db = np.mean(p - y_train)
    w = w - learning_rate * dw
    b = b - learning_rate * db

y_pred = sigmoid(X_test @ w + b) >= 0.5
print(f"\nNumPy modeli test doğruluğu  : {np.mean(y_pred == y_test):.3f}")

sk = LogisticRegression().fit(X_train, y_train)
print(f"sklearn modeli test doğruluğu: {sk.score(X_test, y_test):.3f}")

plt.plot(losses, color="red")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.title("Eğitim boyunca loss")
plt.savefig("outputs/logistic_loss.png", dpi=120)
