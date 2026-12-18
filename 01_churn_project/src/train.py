from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data import load_data, split
from src.features import build_preprocessor

MODEL_PATH = Path(__file__).parent.parent / "models" / "model.joblib"


def build_model(X, classifier=None):
    return Pipeline([
        ("preprocess", build_preprocessor(X)),
        ("classifier", LogisticRegression(max_iter=1000) if classifier is None else classifier),
    ])


def train():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split(X, y)

    model = build_model(X)
    model.fit(X_train, y_train)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print("Model kaydedildi:", MODEL_PATH.name, f"({MODEL_PATH.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    train()
