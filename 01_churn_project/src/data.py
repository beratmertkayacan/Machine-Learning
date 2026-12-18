from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).parent.parent / "data" / "telco_churn.csv"
TARGET = "Churn"


def clean(df):
    df = df.copy()
    # Sadece boşlar 0 olur (yeni müşteriler). "abc" gibi bir değer gelirse astype hata verir, sessizce 0 olmaz.
    df["TotalCharges"] = df["TotalCharges"].replace(r"^\s*$", "0", regex=True).astype(float)
    return df.drop(columns="customerID", errors="ignore")


def load_data(path=DATA_PATH):
    df = clean(pd.read_csv(path))

    if not df[TARGET].isin(["Yes", "No"]).all():
        raise ValueError(f"{TARGET} sütununda Yes/No dışında değer var")
    if df.isna().any().any():
        raise ValueError(f"Eksik değer var:\n{df.isna().sum()[df.isna().any()]}")

    X = df.drop(columns=TARGET)
    y = (df[TARGET] == "Yes").astype(int)
    return X, y


def split(X, y):
    # Eğitim ve değerlendirme aynı bölmeyi kullanmalı, o yüzden random_state sabit
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


if __name__ == "__main__":
    X, y = load_data()
    print("X:", X.shape)
    print("y:", y.shape, f"churn oranı: {y.mean():.3f}")
    print("TotalCharges tipi:", X["TotalCharges"].dtype)
