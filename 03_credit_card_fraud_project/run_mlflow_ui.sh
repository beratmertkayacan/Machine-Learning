#!/bin/sh
# MLflow arayüzünü açar: http://localhost:5001 (macOS'ta 5000 portunu AirPlay kullanır)
cd "$(dirname "$0")" || exit 1
MLFLOW_DISABLE_TELEMETRY=true .venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
