import io
import os
from pathlib import Path

import psycopg
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
from dotenv import load_dotenv

load_dotenv()
DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).parent.parent / "data"))
CONNINFO = (
    f"host=localhost port={os.getenv('DB_PORT', '5433')} dbname=taxi user=taxi "
    f"password={os.environ['POSTGRES_PASSWORD']}"
)


def load_zones(conn):
    with conn.cursor() as cur:
        cur.execute("TRUNCATE raw.taxi_zones")
        with cur.copy("COPY raw.taxi_zones FROM STDIN (FORMAT csv, HEADER true)") as copy:
            copy.write((DATA_DIR / "taxi_zone_lookup.csv").read_bytes())
    conn.commit()


def load_trips(conn, path):
    parquet = pq.ParquetFile(path)
    columns = [name.lower() for name in parquet.schema_arrow.names] + ["source_file"]
    with conn.cursor() as cur:
        # Aynı dosya tekrar yüklenirse çift kayıt oluşmasın
        cur.execute("DELETE FROM raw.yellow_trips WHERE source_file = %s", (path.name,))
        with cur.copy(f"COPY raw.yellow_trips ({', '.join(columns)}) FROM STDIN (FORMAT csv)") as copy:
            for batch in parquet.iter_batches(batch_size=200_000):
                table = pa.Table.from_batches([batch])
                table = table.append_column("source_file", pa.array([path.name] * len(table)))
                buffer = io.BytesIO()
                pacsv.write_csv(table, buffer, pacsv.WriteOptions(include_header=False))
                copy.write(buffer.getvalue())
    conn.commit()


if __name__ == "__main__":
    with psycopg.connect(CONNINFO) as conn:
        load_zones(conn)
        for path in sorted(DATA_DIR.glob("yellow_tripdata_*.parquet")):
            load_trips(conn, path)
            print("Yüklendi:", path.name)
        with conn.cursor() as cur:
            cur.execute("SELECT source_file, count(*) FROM raw.yellow_trips GROUP BY 1 ORDER BY 1")
            for name, count in cur.fetchall():
                print(f"  {name}: {count:,} satır")
