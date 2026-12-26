import logging
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")   # kullanım istatistiği dışarı gönderilmez

import mlflow

logging.getLogger("mlflow").setLevel(logging.ERROR)   # bilgi mesajları çıktıyı doldurmasın

PROJECT_DIR = Path(__file__).parent.parent
EXPERIMENT = "credit-card-fraud"


def start_tracking():
    # Ayarlar ve skorlar mlflow.db dosyasına, modeller mlartifacts/ klasörüne yazılır
    mlflow.set_tracking_uri(f"sqlite:///{PROJECT_DIR / 'mlflow.db'}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(PROJECT_DIR / "mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)
