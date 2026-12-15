# Hafta 8 - Lineer, polinom ve SVR regresyonunun karşılaştırılması
# Gürültülü bir sinüs eğrisi üzerinde:
#   1. polinom derecesi arttıkça eğitim ve test hatası nasıl değişiyor (overfitting)
#   2. lineer, polinom ve SVR aynı test setinde nasıl sonuç veriyor
# Çalıştırma: bu klasörün içinde `python regression_compare.py`

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

rng = np.random.default_rng(0)
X = np.sort(rng.uniform(0, 5, 60)).reshape(-1, 1)
y = np.sin(X).ravel() + rng.normal(0, 0.25, 60)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
X_line = np.linspace(0, 5, 300).reshape(-1, 1)  # eğriyi düzgün çizmek için


def rmse(model, X, y):
    return np.sqrt(mean_squared_error(y, model.predict(X)))


def poly_model(degree):
    # yüksek derecede özellikler çok büyüdüğü için ölçekleme eklendi
    return Pipeline([
        ("poly", PolynomialFeatures(degree=degree)),
        ("scaler", StandardScaler()),
        ("linear", LinearRegression()),
    ])


# 1) polinom derecesi ve overfitting
degrees = range(1, 16)
train_errors = []
test_errors = []
for d in degrees:
    model = poly_model(d).fit(X_train, y_train)
    train_errors.append(rmse(model, X_train, y_train))
    test_errors.append(rmse(model, X_test, y_test))
    print(f"derece={d:2d}  train RMSE={train_errors[-1]:.3f}  test RMSE={test_errors[-1]:.3f}")

# not: derece test hatasına bakarak seçildi, gerçek bir projede bunun için ayrı bir validation seti ya da CV gerekir
best_degree = list(degrees)[np.argmin(test_errors)]
print("Test hatasına göre en iyi derece:", best_degree)

plt.figure(figsize=(14, 4))
plt.subplot(1, 4, 1)
plt.plot(degrees, train_errors, marker="o", color="blue", label="train")
plt.plot(degrees, test_errors, marker="o", color="red", label="test")
plt.xlabel("polinom derecesi")
plt.ylabel("RMSE")
plt.ylim(0, 1)
plt.legend()

for i, d in enumerate([1, best_degree, 15]):
    model = poly_model(d).fit(X_train, y_train)
    plt.subplot(1, 4, i + 2)
    plt.scatter(X_train, y_train, color="blue", s=15)
    plt.scatter(X_test, y_test, color="green", s=15)
    plt.plot(X_line, model.predict(X_line), color="red")
    plt.ylim(-2, 2)
    plt.title(f"derece {d}")
plt.savefig("outputs/polynomial_degree.png", dpi=120)

# 2) üç yöntemin karşılaştırması
linear = LinearRegression().fit(X_train, y_train)
poly = poly_model(best_degree).fit(X_train, y_train)
svr = SVR(kernel="rbf", C=10, epsilon=0.1).fit(X_train, y_train)

print("\nTest RMSE karşılaştırması")
print(f"Lineer          : {rmse(linear, X_test, y_test):.3f}")
print(f"Polinom (d={best_degree})   : {rmse(poly, X_test, y_test):.3f}")
print(f"SVR (rbf)       : {rmse(svr, X_test, y_test):.3f}")

plt.figure(figsize=(7, 4.5))
plt.scatter(X_train, y_train, color="blue", s=15, label="eğitim")
plt.scatter(X_test, y_test, color="green", s=15, label="test")
plt.plot(X_line, linear.predict(X_line), color="orange", label="lineer")
plt.plot(X_line, poly.predict(X_line), color="red", label=f"polinom (d={best_degree})")
plt.plot(X_line, svr.predict(X_line), color="black", label="SVR")
plt.ylim(-2, 2)
plt.legend()
plt.savefig("outputs/regression_compare.png", dpi=120)
