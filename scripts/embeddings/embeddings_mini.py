"""Embeddings of titles+abstract using the all-MiniLM-L6-v2 model"""

import os
from pathlib import Path

import psycopg
import torch
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH = 256


def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


model = SentenceTransformer(MODEL_NAME, device=get_device())
dim = model.get_sentence_embedding_dimension()

conn = psycopg.connect(
    host="localhost",
    port=5432,
    dbname=os.environ["POSTGRES_DB"],
    user=os.environ["POSTGRES_USER"],
    password=os.environ["POSTGRES_PASSWORD"],
)
conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
register_vector(conn)

conn.execute(f"""
    CREATE TABLE IF NOT EXISTS analytics.embeddings (
        pubmed_id  text,
        model_name text,
        embedding  vector({dim}),
        PRIMARY KEY (pubmed_id, model_name)
    )""")

# Only rows not embedded yet with this model, so re-runs are cheap
rows = conn.execute(
    """
    SELECT distinct a.pubmed_id,
    coalesce(a.title,'') || '. ' || coalesce(a.abstract,'')
    FROM analytics.analytics__consolidated a
    LEFT JOIN analytics.embeddings e
      ON e.pubmed_id = a.pubmed_id::text AND e.model_name = %s
    WHERE e.pubmed_id IS NULL AND a.abstract IS NOT NULL
""",
    (MODEL_NAME,),
).fetchall()
print(f"{len(rows):,} abstracts to embed")

for i in range(0, len(rows), BATCH):
    chunk = rows[i : i + BATCH]
    vecs = model.encode([t for _, t in chunk], normalize_embeddings=True)
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO analytics.embeddings VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
            [(str(pid), MODEL_NAME, v) for (pid, _), v in zip(chunk, vecs)],
        )
    conn.commit()
    print(f"{min(i + BATCH, len(rows)):,}/{len(rows):,}")

conn.execute("""CREATE INDEX IF NOT EXISTS embeddings_hnsw
    ON analytics.embeddings USING hnsw (embedding vector_cosine_ops)""")
conn.commit()
print("Done")
