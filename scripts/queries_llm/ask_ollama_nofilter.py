"""Query to retrieve the papers and script to ask Ollama a question.
Simple Query without filters"""

import os
import re
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # before importing transformers

from dotenv import load_dotenv
import ollama
import psycopg
import torch
from pgvector.psycopg import register_vector
from transformers import AutoModel, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

ENCODER = "ncbi/MedCPT-Query-Encoder"  # questions use the "QUERY encoder"
# MEDCPT have two encoders, to embed the info and to make questions
LLM = "mistral"

TABLE = "analytics.embeddings_medcpt"

# Query to select the papers
SQL = f"""
WITH top AS (
    SELECT pubmed_id, embedding <=> %s AS dist
    FROM {TABLE}
    ORDER BY embedding <=> %s
    LIMIT %s
)
SELECT
    t.pubmed_id,
    p.title,
    p.abstract,
    t.dist
FROM top t
JOIN LATERAL (
    SELECT title, abstract
    FROM analytics.analytics__consolidated c
    WHERE c.pubmed_id = t.pubmed_id::bigint
    LIMIT 1
) p ON true
ORDER BY t.dist
"""

PROMPT = """You are helping a researcher.
Answer the question using ONLY the abstracts below.
- Cite the source after each statement, like [PMID 12345678].
- Only cite PMIDs from the abstracts below.
- If the abstracts do not answer the question, say so.
- Answer in 5 sentences or fewer.

Question: {question}

Abstracts:
{context}
"""


def embed_query(text):
    tokenizer = AutoTokenizer.from_pretrained(ENCODER)
    model = AutoModel.from_pretrained(ENCODER).eval()
    with torch.no_grad():
        enc = tokenizer(text, truncation=True, max_length=64, return_tensors="pt")
        return model(**enc).last_hidden_state[0, 0, :].numpy()


def search(conn, question, k=5):
    vector = embed_query(question)
    return conn.execute(SQL, (vector, vector, k)).fetchall()


def build_prompt(question, hits):
    context = "\n\n".join(
        f"[PMID {pmid}] {title}\n{abstract}" for pmid, title, abstract, dist in hits
    )
    return PROMPT.format(question=question, context=context)


def generate(prompt):
    answer = ""
    for part in ollama.generate(
        model=LLM,
        prompt=prompt,
        stream=True,
        options={"temperature": 0, "num_ctx": 8192},
    ):
        print(part["response"], end="", flush=True)
        answer += part["response"]
    print()
    return answer


def check_citations(answer, hits):
    retrieved = {str(hit[0]) for hit in hits}
    cited = set(re.findall(r"\b\d{7,8}\b", answer))
    print(f"\nCited {len(cited & retrieved)} of {len(retrieved)} retrieved papers")
    if cited - retrieved:
        print("WARNING, PMIDs not in the results:", sorted(cited - retrieved))


def main():
    question = (
        " ".join(sys.argv[1:])
        or "What is the role of TET2 in myelodysplastic syndromes?"
    )

    with psycopg.connect(
        host="localhost",
        port=5432,
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    ) as conn:
        register_vector(conn)
        hits = search(conn, question)

    print(f"\nQuestion: {question}\n")
    for pmid, title, abstract, dist in hits:
        print(f"[PMID {pmid}] ({dist:.3f}) {title}")

    print("\n--- Mistral ---")
    check_citations(generate(build_prompt(question, hits)), hits)


if __name__ == "__main__":
    main()
