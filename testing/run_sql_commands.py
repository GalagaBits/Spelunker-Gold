import pandas as pd
import psycopg

URL = "postgresql://spelunker:spelunker@localhost:5432/spelunker_gold"

def query(sql, params=None):
    """Run a SQL query and return the result as a pandas DataFrame."""
    with psycopg.connect(URL) as conn:
        cur = conn.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])

print(query("SELECT * FROM guide_star_file"))