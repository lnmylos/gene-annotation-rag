import os
from pathlib import Path

import psycopg
import torch
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

conn = psycopg.connect(
    host="localhost", port=5432,
    dbname=os.environ["POSTGRES_DB"],
    user=os.environ["POSTGRES_USER"],
    password=os.environ["POSTGRES_PASSWORD"],
)
conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
register_vector(conn)


model = SentenceTransformer("all-MiniLM-L6-v2")  # same model as the embeddings

def query(question, k=5):
    q = model.encode(question, normalize_embeddings=True)
    rows = conn.execute("""
        WITH top AS (
            SELECT pubmed_id, embedding <=> %s AS dist
            FROM analytics.embeddings
            ORDER BY embedding <=> %s
            LIMIT %s
        )
        SELECT DISTINCT ON (t.pubmed_id) t.pubmed_id,
            c.title,
            --c.abstract,
            t.dist
        FROM top t
        JOIN analytics.analytics__consolidated c
          ON c.pubmed_id::bigint = t.pubmed_id::bigint
        ORDER BY t.pubmed_id, t.dist""", (q, q, k)).fetchall()
    #rows.sort(key=lambda r: r[3])  # closest first
    rows.sort(key=lambda r: r[2])  # closest first
    context = "\n\n".join(f"[PMID {r[0]}] {r[1]}\n{r[2]}" for r in rows)

    #return context, [(r[0], round(r[3], 3)) for r in rows]
    return context, [(r[0], round(r[2], 3)) for r in rows]

context, hits = query("role of TET2 in cancer", k=5)
print(hits)
print(context)


