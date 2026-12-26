import logging
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")   # kullanım istatistiği dışarı gönderilmez

import mlflow

logging.getLogger("mlflow").setLevel(logging.ERROR)   # bilgi mesajları çıktıyı doldurmasın

PROJECT_DIR = Path(__file__).parent.parent
EXPERIMENT = "credit-card-fraud"
MODEL_NAME = "fraud-model"   # arayüzde Register model ile verilen ad


def start_tracking():
    # Ayarlar ve skorlar mlflow.db dosyasına, modeller mlartifacts/ klasörüne yazılır
    mlflow.set_tracking_uri(f"sqlite:///{PROJECT_DIR / 'mlflow.db'}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(PROJECT_DIR / "mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)


def load_model():
    """Model Registry'deki en son sürümü yükler."""
    start_tracking()
    return mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/latest")
