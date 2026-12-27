import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

# .env dosyası proje klasöründedir, script nereden çalıştırılırsa çalıştırılsın aynı dosya okunur
load_dotenv(Path(__file__).parent.parent / ".env")


def connect():
    return psycopg.connect(
        host="127.0.0.1",
        port=os.getenv("DB_PORT", "5434"),
        dbname="fraud",
        user="fraud",
        password=os.environ["POSTGRES_PASSWORD"],
        autocommit=True,
    )
