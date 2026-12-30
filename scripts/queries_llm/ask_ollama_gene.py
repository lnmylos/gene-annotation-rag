"""Ask a question about one gene: filter papers by gene symbol, rank them with
MedCPT, and let Mistral answer from the top abstracts.

    python ask_ollama_gene.py TET2 "What is the role of TET2 in myelodysplastic syndromes?"
    python ask_ollama_gene.py TET2 "..." --no-llm    # only show the papers
"""

import argparse
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # before importing transformers.

from dotenv import load_dotenv
import ollama
import psycopg
import torch
from pgvector.psycopg import register_vector
from transformers import AutoModel, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

ENCODER = "ncbi/MedCPT-Query-Encoder"  # questions use the QUERY encoder
LLM = "mistral"

# Exact search: the gene filter leaves few papers, so no HNSW index is needed.
SQL = """
WITH gene_papers AS MATERIALIZED (
    SELECT DISTINCT ON (c.pubmed_id)
        c.pubmed_id, c.title, c.abstract, e.embedding
    FROM analytics.analytics__consolidated c
    JOIN analytics.embeddings_medcpt e ON e.pubmed_id = c.pubmed_id
    WHERE c.symbol = %(gene)s
    ORDER BY c.pubmed_id
)
SELECT pubmed_id, title, abstract,
       embedding <=> %(query_vec)s::vector AS dist
FROM gene_papers
ORDER BY dist
LIMIT %(k)s;
"""

PROMPT = """You are helping a researcher. Answer the question using ONLY the abstracts below.
- Every sentence must end with the PMID of the abstract it comes from, like [PMID 12345678].
- Only cite PMIDs from the abstracts below.
- Focus on the disease or method in the question. If a number refers to another disease, do not use it.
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


def search(conn, question, gene, k=5):
    params = {"gene": gene, "query_vec": embed_query(question), "k": k}
    return conn.execute(SQL, params).fetchall()


def build_prompt(question, hits):
    context = "\n\n".join(f"[PMID {pmid}] {title}\n{abstract}"
                          for pmid, title, abstract, dist in hits)
    return PROMPT.format(question=question, context=context)


def generate(prompt):
    answer = ""
    for part in ollama.generate(model=LLM, prompt=prompt, stream=True,
                                options={"temperature": 0, "num_ctx": 8192}):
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


def parse_args():
    parser = argparse.ArgumentParser(description="Ask a question about one gene.")
    parser.add_argument("gene", help="gene symbol, e.g. TET2")
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=5, help="number of papers (default 5)")
    parser.add_argument("--no-llm", action="store_true", help="only show the papers")
    return parser.parse_args()


def main():
    args = parse_args()
    gene = args.gene.upper()

    with psycopg.connect(host="localhost", port=5432,
                         dbname=os.environ["POSTGRES_DB"],
                         user=os.environ["POSTGRES_USER"],
                         password=os.environ["POSTGRES_PASSWORD"]) as conn:
        register_vector(conn)
        hits = search(conn, args.question, gene, args.k)

    if not hits:
        sys.exit(f"No papers found for gene symbol {gene}")

    print(f"\nQuestion: {args.question}\nGene filter: {gene}\n")
    for pmid, title, abstract, dist in hits:
        print(f"[PMID {pmid}] ({dist:.3f}) {title}")

    if args.no_llm:
        return

    print("\n--- Mistral ---")
    check_citations(generate(build_prompt(args.question, hits)), hits)


if __name__ == "__main__":
    main()
