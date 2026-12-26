import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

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
