import numpy as np
from lightgbm import LGBMClassifier
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from src.dataset import BINARY, CATEGORICAL, NUMERIC


def log_scale(x):
    # Tutar ve süreler çok çarpık dağılır, logaritma büyük değerlerin etkisini azaltır
    return np.log1p(np.clip(x, 0, None))


def build_logistic():
    numeric = make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(log_scale), StandardScaler())
    preprocess = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore", min_frequency=100), CATEGORICAL),
        (numeric, NUMERIC),
        ("passthrough", BINARY),
    )
    return make_pipeline(preprocess, LogisticRegression(max_iter=500))


def build_lightgbm(features, **params):
    # Ağaç modeli ölçekleme ve boş değer doldurma istemez, yalnızca metin sütunu sayıya çevrilir
    preprocess = make_column_transformer(
        (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), ["channel"]),
        ("passthrough", [name for name in features if name != "channel"]),
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    return make_pipeline(preprocess, LGBMClassifier(**params, random_state=42, verbose=-1))


def risk_score(model, df):
    # Model hangi özelliklerle eğitildiyse yalnızca onlar verilir, sürümler farklı özellik kullanabilir
    return model.predict_proba(df[list(model.feature_names_in_)])[:, 1]
