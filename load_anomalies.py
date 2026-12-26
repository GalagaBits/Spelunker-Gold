"""Load the anomaly catalogs, from the written rules and both neural networks, into PostgreSQL.

Run:  python load_anomalies.py     Running it again replaces the catalogs.
"""

from pathlib import Path

import psycopg

from db import DATABASE_URL, ML_CATALOGS

HERE = Path(__file__).parent
DATA = HERE / "anomaly_site" / "data"


def copy_csv(conn, table, path):
    with path.open() as file:
        columns = file.readline().strip()
        with conn.cursor().copy(f"COPY {table} ({columns}) FROM STDIN WITH (FORMAT csv)") as copy:
            copy.write(file.read())


with psycopg.connect(DATABASE_URL) as conn:
    conn.execute((HERE / "anomaly_schema.sql").read_text())
    conn.execute("DELETE FROM anomaly")
    conn.execute("DELETE FROM anomaly_type")
    copy_csv(conn, "anomaly_type", DATA / "anomaly_types.csv")
    copy_csv(conn, "anomaly", DATA / "anomalies.csv")
    for table, (_, site) in ML_CATALOGS.items():
        if (site / "anomalies.csv").exists():
            conn.execute(f"DELETE FROM {table}")
            copy_csv(conn, table, site / "anomalies.csv")
    for table in ("anomaly", *ML_CATALOGS):
        print(f"{table}: {conn.execute(f'SELECT count(*) FROM {table}').fetchone()[0]:,} anomalies")
