import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
CLEAN_PATH = DATA_DIR / "transactions.parquet"

# Projede kullanılan dönem (bitiş günü hariç). Model 2015-2016 ile kurulur, 2017-2019 izleme ve yeniden eğitim içindir.
START = "2015-01-01"
END = "2019-11-01"

# Ham sütun adı -> projedeki adı. Listede olmayan sütunlar okunmaz.
COLUMNS = {
    "id": "transaction_id",
    "date": "timestamp",
    "card_id": "card_id",
    "merchant_id": "merchant_id",
    "amount": "amount",
    "use_chip": "channel",
    "merchant_state": "merchant_state",
    "mcc": "mcc",
    "errors": "errors",
}


def clean(transactions, labels):
    df = transactions[list(COLUMNS)].rename(columns=COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["amount"] = df["amount"].str.replace("$", "").astype(float)   # "$-77.00" -> -77.0 (eksi: iade)
    df["channel"] = df["channel"].str.replace(" Transaction", "").str.lower()
    # Boş değerlerin anlamı var: eyalet yoksa işlem online, hata yoksa işlem sorunsuz
    df["merchant_state"] = df["merchant_state"].fillna("")
    df["errors"] = df["errors"].fillna("")
    # Etiketi olmayan işlemlerde is_fraud boş kalır. Silinmezler, çünkü kartın geçmişinin parçasıdırlar.
    df["is_fraud"] = df["transaction_id"].map(labels).map({"Yes": 1, "No": 0})
    return df.sort_values(["timestamp", "transaction_id"], ignore_index=True)


def validate(df):
    if df["transaction_id"].duplicated().any():
        raise ValueError("Aynı işlem numarası birden fazla kez var")
    if df.drop(columns="is_fraud").isna().any().any():
        raise ValueError("Beklenmeyen eksik değer var")
    if not df["channel"].isin(["swipe", "chip", "online"]).all():
        raise ValueError("Bilinmeyen işlem kanalı var")
    if df["is_fraud"].isna().all():
        raise ValueError("Hiç etiket eşleşmedi")


def read_raw():
    transactions = pd.read_csv(RAW_DIR / "transactions_data.csv", usecols=list(COLUMNS), engine="pyarrow")
    with open(RAW_DIR / "train_fraud_labels.json") as file:
        labels = json.load(file)["target"]
    return clean(transactions, {int(key): value for key, value in labels.items()})


def load_data(path=CLEAN_PATH):
    return pd.read_parquet(path)


if __name__ == "__main__":
    df = read_raw()
    df = df[(df["timestamp"] >= START) & (df["timestamp"] < END)].reset_index(drop=True)
    validate(df)
    df.to_parquet(CLEAN_PATH)

    labeled = df["is_fraud"].dropna()
    print("işlem:", len(df), "| kart:", df["card_id"].nunique())
    print("etiketli işlem:", len(labeled), "| sahte:", int(labeled.sum()), f"(%{labeled.mean() * 100:.3f})")
    print("kaydedildi:", CLEAN_PATH.name)
