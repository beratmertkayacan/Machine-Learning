from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]


def build_preprocessor(X):
    categorical = [col for col in X.columns if col not in NUMERIC]
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        # Eğitimde görülmeyen bir kategori gelirse hata vermesin, tüm sütunları 0 olsun
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])


if __name__ == "__main__":
    from sklearn.model_selection import train_test_split

    from src.data import load_data

    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    pre = build_preprocessor(X)
    train_out = pre.fit_transform(X_train)   # fit sadece eğitimde
    test_out = pre.transform(X_test)         # testte sadece transform

    print("Ham sütun:", X.shape[1], "-> model girdisi:", train_out.shape[1])
    print("Eğitim, ölçeklenen 3 sütunun ortalaması:", train_out[:, :3].mean(axis=0).round(3))
    print("Test,   ölçeklenen 3 sütunun ortalaması:", test_out[:, :3].mean(axis=0).round(3))
    print("İlk 8 yeni sütun:", list(pre.get_feature_names_out()[:8]))

    unseen = X_test.head(1).assign(Contract="Three year")
    print("Bilinmeyen kategori hata vermedi, şekil:", pre.transform(unseen).shape)
