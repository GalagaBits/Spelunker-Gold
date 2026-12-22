# Spelunker Gold
Exploring and detecting anomalies on the JWST using guide star data.

## Setup

Requires Python 3.11 and Docker (for PostgreSQL).

```bash
conda create -n spelunker-gold python=3.11
conda activate spelunker-gold
pip install -r requirements.txt
```

## Quickstart

Downloads the guide star data for JWST program 1534 into `spelunker_outputs/`
and prints the number of frames:

```bash
python quickstart.py
```

## Build the database

```bash
docker compose up -d        # PostgreSQL on localhost:5432
python load_database.py     # creates the tables from schema.sql and fills them
```

`load_database.py` takes `--pid` (default 1534) and `--obs` to load one
observation. Running it again replaces that program's rows. To use another
server, set `DATABASE_URL`, e.g.
`postgresql://user:password@host:5432/dbname`.

Inspect the result:

```bash
docker compose exec db psql -U spelunker spelunker_gold \
  -c "SELECT file_name, count(*) FROM gaussian_fit JOIN guide_star_file USING (file_id) GROUP BY 1;"
```
