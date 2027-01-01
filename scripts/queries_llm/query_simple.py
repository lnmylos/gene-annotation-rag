"""Simple query to retrieve papers"""

import os
from pathlib import Path
import pandas as pd
import psycopg
import torch
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

load_dotenv(Path(__file__).resolve().parent / ".env")

# model name -> embeddings table
MODELS = {
    "1": ("all-MiniLM-L6-v2", "analytics.embeddings"),
    "2": ("ncbi/MedCPT-Query-Encoder", "analytics.embeddings_medcpt"),
}


def load_encoder(model_name):
    if model_name == "all-MiniLM-L6-v2":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        return lambda text: model.encode(text, normalize_embeddings=True)

    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModel.from_pretrained(model_name, local_files_only=True).eval()

    def encode(text):
        with torch.no_grad():
            enc = tok(
                [text],
                truncation=True,
                padding=True,
                max_length=64,
                return_tensors="pt",
            )
            return model(**enc).last_hidden_state[:, 0, :][0].numpy()

    return encode


def search(conn, table, vector, n):
    return conn.execute(
        f"""
        WITH top AS (
            SELECT pubmed_id, embedding <=> %s AS dist
            FROM {table}
            ORDER BY embedding <=> %s
            LIMIT %s
        )
        SELECT t.pubmed_id, p.title, p.abstract, t.dist
        FROM top t
        JOIN LATERAL (
            SELECT title, abstract
            FROM analytics.analytics__consolidated c
            WHERE c.pubmed_id = t.pubmed_id::bigint
            LIMIT 1
        ) p ON true
        ORDER BY t.dist
        """,
        (vector, vector, n),
    ).fetchall()


def main():
    print("Choose a model:")
    for key, (name, _) in MODELS.items():
        print(f"  {key}) {name}")
    model_name, table = MODELS[input("> ").strip()]
    question = input("Question: ").strip()
    n = int(input("Number of results: ").strip())
    with_abstract = input("Include abstract? (y/N): ").strip().lower() == "y"

    conn = psycopg.connect(
        host="localhost",
        port=5432,
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    )
    register_vector(conn)

    rows = []
    vector = load_encoder(model_name)(question)
    for pmid, title, abstract, dist in search(conn, table, vector, n):
        print(f"\n[PMID {pmid}] ({dist:.3f}) {title}")
        rows += [{"pmid": pmid, "dist": dist, "title": title}]

        if with_abstract:
            print(abstract)
    df = pd.DataFrame(rows)
    df.to_csv(f"""{question}_{model_name[:3]}.csv""")


if __name__ == "__main__":
    main()
