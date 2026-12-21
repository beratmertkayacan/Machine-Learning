import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

# .env dosyası proje klasöründedir, script nereden çalıştırılırsa çalıştırılsın aynı dosya okunur
load_dotenv(Path(__file__).parent.parent / ".env")


def connect():
    return psycopg.connect(
        host="localhost",
        port=os.getenv("DB_PORT", "5433"),
        dbname="taxi",
        user="taxi",
        password=os.environ["POSTGRES_PASSWORD"],
    )
