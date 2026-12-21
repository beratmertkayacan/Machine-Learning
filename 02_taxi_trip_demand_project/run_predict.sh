#!/bin/sh
# cron'un her gece çağırdığı sarmalayıcı.
# cron çok az ortam değişkeniyle çalışır (venv aktif değildir, PATH kısadır, klasör ev dizinidir).
# Bu yüzden proje klasörüne geçilir, venv'deki python tam yoluyla çağrılır, çıktı log dosyasına eklenir.
# Kullanım: ./run_predict.sh                (yarın)
#           ./run_predict.sh 2024-03-15     (belirli bir gün)
cd "$(dirname "$0")" || exit 1
mkdir -p logs
.venv/bin/python -m src.predict "$@" >> logs/predict.log 2>&1
