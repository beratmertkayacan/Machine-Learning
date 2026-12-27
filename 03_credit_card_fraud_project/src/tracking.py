import logging
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")   # kullanım istatistiği dışarı gönderilmez

import mlflow

logging.getLogger("mlflow").setLevel(logging.ERROR)   # bilgi mesajları çıktıyı doldurmasın

PROJECT_DIR = Path(__file__).parent.parent
EXPERIMENT = "credit-card-fraud"
MODEL_NAME = "fraud-model"   # arayüzde Register model ile verilen ad
FIRST_VERSION = 1            # 2015-2016 ile kurulan ilk model


def start_tracking():
    # Ayarlar ve skorlar mlflow.db dosyasına, modeller mlartifacts/ klasörüne yazılır
    mlflow.set_tracking_uri(f"sqlite:///{PROJECT_DIR / 'mlflow.db'}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(PROJECT_DIR / "mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)


def load_model(version=None):
    """version verilmezse canlıda kullanılan (champion) sürüm yüklenir."""
    start_tracking()
    return mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}" if version else f"models:/{MODEL_NAME}@champion")


def promote(version):
    """champion etiketini bu sürüme taşır. Eski sürüm silinmez, etiket geri alınarak ona dönülebilir."""
    mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", str(version))
    print(f"{MODEL_NAME} sürüm {version} artık champion")


def champion_version():
    return int(mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion").version)
