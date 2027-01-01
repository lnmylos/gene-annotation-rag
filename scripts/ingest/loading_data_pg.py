"""Moving SQLite Database to PostgresSQL using DuckDB as bridge.
Ingestion of previous files"""

import os
import duckdb
from pathlib import Path
from dotenv import load_dotenv

# DuckDB will be used to move the data from SQLite to Postgres as well as ingest the files
# from the previous article to a database.

load_dotenv()
pg = (
    f"host=localhost port=5432 dbname={os.environ['POSTGRES_DB']} "
    f"user={os.environ['POSTGRES_USER']} password={os.environ['POSTGRES_PASSWORD']}"
)


con = duckdb.connect()  # in-memory. Only bridge between both databases
for ext in ("sqlite", "postgres"):
    con.install_extension(ext)
    con.load_extension(ext)

###### TRANSFERING FILES FROM SQLite to Postgres #####

# Attaching databases in memory
con.execute("ATTACH 'data/abstracts.sqlite' AS src (TYPE sqlite)")
con.execute(f"ATTACH '{pg}' AS pg (TYPE postgres)")

# Create database schema
con.execute("CREATE SCHEMA IF NOT EXISTS pg.raw")
con.execute("CREATE OR REPLACE TABLE pg.raw.abstracts AS SELECT * FROM src.abstracts")

# Check nb of rows
print(con.execute("SELECT count(*) FROM pg.raw.abstracts").fetchone())

# DuckDB can't add the primary key, so send that SQL straight to Postgres
con.execute(
    "CALL postgres_execute('pg', 'ALTER TABLE raw.abstracts ADD PRIMARY KEY (pubmed_id)')"
)


#### LOADING THE CSVs ###

BASE_DIR = Path(__file__).resolve().parents[2]
TIMELINE = BASE_DIR / "data" / "gene_timeline.csv"
METADATA_GENE2PUBMED = BASE_DIR / "data" / "gene2pubmed_metadata.csv"
SELECTED_GENE2PUBMED = BASE_DIR / "data" / "selected_gene2pubmed.csv"

## timeline
con.execute(f"""CREATE OR REPLACE TABLE pg.raw.genes_timelines AS
                    SELECT *, now() AS loaded_at FROM read_csv('{TIMELINE}')""")

print(con.execute("SELECT count(*) FROM pg.raw.genes_timelines").fetchone())

## metadata
con.execute(
    f"""CREATE OR REPLACE TABLE pg.raw.gene2pubmed_metadata AS
                    SELECT *, now() AS loaded_at FROM read_csv('{METADATA_GENE2PUBMED}')"""
)

print(con.execute("SELECT count(*) FROM pg.raw.gene2pubmed_metadata").fetchone())

## selected genes
con.execute(
    f"""CREATE OR REPLACE TABLE pg.raw.gene2pubmed_selected
                    AS SELECT *, now() AS loaded_at FROM read_csv('{SELECTED_GENE2PUBMED}')"""
)

print(con.execute("SELECT count(*) FROM pg.raw.gene2pubmed_selected").fetchone())
