"""Embeddings of titles+abstract using the MedCPT model"""

import os, sys, time
from pathlib import Path
import psycopg, torch
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from transformers import AutoTokenizer, AutoModel

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None
BATCH = 32  # nb of abstracts per batch
MODEL = "ncbi/MedCPT-Article-Encoder"
torch.set_num_threads(4)

conn = psycopg.connect(
    host="localhost",
    port=5432,
    dbname=os.environ["POSTGRES_DB"],
    user=os.environ["POSTGRES_USER"],
    password=os.environ["POSTGRES_PASSWORD"],
)

conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
register_vector(conn)

## Create table for the embeddings
conn.execute("""
    CREATE TABLE IF NOT EXISTS analytics.embeddings_medcpt (
        pubmed_id bigint PRIMARY KEY,
        model_name text NOT NULL,
        embedding vector(768) NOT NULL)""")
conn.commit()

## All papers not embedded yet
rows = conn.execute(
    """
    SELECT DISTINCT c.pubmed_id::bigint AS pmid,
                    c.title,
                    c.abstract
    FROM analytics.analytics__consolidated c
    WHERE NOT EXISTS (
                    SELECT 1
                    FROM analytics.embeddings_medcpt e
                    WHERE e.pubmed_id = c.pubmed_id::bigint
                )
    ORDER BY pmid
    LIMIT %s""",
    (LIMIT,),
).fetchall()
rows.sort(key=lambda r: len(r[1] or "") + len(r[2] or ""))
print(f"{len(rows)} papers to embed")

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL).eval()

start = time.time()

for i in range(0, len(rows), BATCH):
    chunk = rows[i : i + BATCH]
    with torch.no_grad():
        enc = tok(
            [[t, a] for _, t, a in chunk],
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt",
        )
        vecs = model(**enc).last_hidden_state[:, 0, :].numpy()
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO analytics.embeddings_medcpt VALUES (%s, %s, %s) "
            "ON CONFLICT (pubmed_id) DO NOTHING",
            [(r[0], MODEL, v) for r, v in zip(chunk, vecs)],
        )
    conn.commit()
    done = i + len(chunk)
    rate = done / (time.time() - start) * 60
    print(
        f"{done}/{len(rows)}  {rate:.0f}/min  "
        f"eta {(len(rows) - done) / rate / 60:.1f} h",
        flush=True,
    )

print("building HNSW index...")
conn.execute("""CREATE INDEX IF NOT EXISTS embeddings_medcpt_hnsw
    ON analytics.embeddings_medcpt USING hnsw (embedding vector_cosine_ops)""")
conn.commit()
print(f"done in {(time.time() - start) / 3600:.1f} h")
