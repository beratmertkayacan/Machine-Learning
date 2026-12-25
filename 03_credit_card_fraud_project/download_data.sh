#!/bin/sh
# Kaggle'daki veri setini data/raw/ klasörüne indirir (açılmış hali yaklaşık 1.4 GB). Kaggle hesabı gerekmez.
# Sadece iki dosya açılır. Kart numarası ve CVV içeren cards_data.csv bilerek alınmaz.
cd "$(dirname "$0")" || exit 1
mkdir -p data/raw
curl -fL -o data/raw/dataset.zip https://www.kaggle.com/api/v1/datasets/download/computingvictor/transactions-fraud-datasets || exit 1
unzip -o data/raw/dataset.zip transactions_data.csv train_fraud_labels.json -d data/raw && rm data/raw/dataset.zip
