import pandas as pd

from src.features import FEATURES_PATH

TARGET = "is_fraud"
CATEGORICAL = ["channel", "mcc", "hour"]
NUMERIC = ["amount", "hours_since_last", "count_1h", "count_24h", "spent_24h", "amount_ratio"]
BINARY = ["has_error", "new_merchant", "new_mcc"]
FEATURES = CATEGORICAL + NUMERIC + BINARY            # ilk modelin 12 özelliği
FEATURES_V2 = FEATURES + ["is_abroad", "new_state"]   # drift incelemesinden sonra eklenen yer bilgisi

TRAIN_START = "2015-04-01"   # öncesi yalnızca kart geçmişi için kullanılır
VALID_START = "2016-07-01"
TEST_START = "2016-10-01"
TEST_END = "2017-01-01"


def labeled(df):
    # Özellikler etiketsiz işlemlerle de hesaplandı, ama eğitim ve ölçüm yalnızca etiketlilerle yapılır
    return df[df[TARGET].notna()].astype({TARGET: int})


def split_by_time(df):
    df = labeled(df)
    train = df[(df["timestamp"] >= TRAIN_START) & (df["timestamp"] < VALID_START)]
    valid = df[(df["timestamp"] >= VALID_START) & (df["timestamp"] < TEST_START)]
    test = df[(df["timestamp"] >= TEST_START) & (df["timestamp"] < TEST_END)]
    return train, valid, test


def load_splits():
    return split_by_time(pd.read_parquet(FEATURES_PATH))
