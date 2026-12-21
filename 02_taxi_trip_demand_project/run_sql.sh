#!/bin/sh
# SQL dosyasını çalışan veritabanında çalıştırır. Veri aralığı tek yerden, ortam değişkeniyle verilir.
# Kullanım: ./run_sql.sh sql/transform/01_clean_trips.sql
# Farklı aralık:  START_DATE=2024-01-01 END_DATE=2024-04-01 ./run_sql.sh sql/transform/01_clean_trips.sql
START_DATE=${START_DATE:-2023-10-01}   # bu gün dahil
END_DATE=${END_DATE:-2024-04-01}       # bu gün hariç
docker exec -i taxi-db psql -U taxi -d taxi -v ON_ERROR_STOP=1 -v start_date="$START_DATE" -v end_date="$END_DATE" < "$1"
