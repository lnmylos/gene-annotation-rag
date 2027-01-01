"""Run the 10 evaluation questions with the gene filter, for MiniLM and MedCPT,
and save the results in results/gene_filter/:

    papers.csv: top papers per question, with an empty relevance column
    <question>__<model>.txt: the Mistral answer and its papers

    python run_gene_rag.py --no-llm          # only the papers (fast)
    python run_gene_rag.py                   # papers + answers (slow)
    python run_gene_rag.py --models medcpt   # one model only

Ask other questions instead (saved in results/<name>/):

    python run_gene_rag.py --name specific --ask TET2 "Question 1" --ask DNMT3A "Question 2"

Safe to stop and re-run: saved papers and answers are kept and skipped, so your
labels are never overwritten. Delete a file to create it again.
"""

import argparse
import csv
import os
import re
from functools import lru_cache

# ask_ollama_gene also loads .env and sets HF_HUB_OFFLINE
from ask_ollama_gene import BASE_DIR, build_prompt, embed_query, generate

import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

RESULTS_DIR = BASE_DIR / "results"

PAPERS_COLUMNS = [
    "model",
    "gene",
    "question",
    "rank",
    "pmid",
    "dist",
    "title",
    "abstract",
    "relevance",
]

QUESTIONS = [
    ("ASXL1", "What is the role of ASXL1 in chronic myelomonocytic leukemia"),
    ("TET2", "What is the role of TET2 in myelodysplastic syndromes?"),
    ("RUNX1", "What is the role of RUNX1 in familial platelet disorder"),
    ("JAK2", "What is the role of JAK2 in polycythemia vera"),
    ("IDH2", "What is the role of IDH2 in AML metabolism"),
    ("IDH1", "What is the role of IDH1 in glioma"),
    ("DNMT3A", "What is the role of DNMT3A in acute myeloid leukemia"),
    ("CEBPA", "What is the role of CEBPA in AML prognosis"),
    ("TET2", "Studies using single-cell RNA-seq in TET2-mutant hematopoiesis"),
    ("DNMT3A", "Studies using CRISPR screens in DNMT3A-mutant AML"),
]


@lru_cache
def minilm():
    return SentenceTransformer("all-MiniLM-L6-v2")


# analytics.embeddings stores pubmed_id as text, embeddings_medcpt as bigint
MODELS = {
    "minilm": {
        "embed": lambda text: minilm().encode(text),
        "table": "analytics.embeddings",
        "column": "embedding",
        "join": "e.pubmed_id = c.pubmed_id::text",
    },
    "medcpt": {
        "embed": embed_query,
        "table": "analytics.embeddings_medcpt",
        "column": "embedding",
        "join": "e.pubmed_id = c.pubmed_id",
    },
}

SQL = """
WITH gene_papers AS MATERIALIZED (
    SELECT DISTINCT ON (c.pubmed_id)
        c.pubmed_id, c.title, c.abstract, e.{column} AS emb
    FROM analytics.analytics__consolidated c
    JOIN {table} e ON {join}
    WHERE c.symbol = %(gene)s
    ORDER BY c.pubmed_id
)
SELECT pubmed_id, title, abstract,
       emb <=> %(query_vec)s::vector AS dist
FROM gene_papers
ORDER BY dist
LIMIT %(k)s;
"""


def search(conn, model, gene, question, k):
    config = MODELS[model]
    sql = SQL.format(
        table=config["table"], column=config["column"], join=config["join"]
    )
    params = {"gene": gene, "query_vec": config["embed"](question), "k": k}
    return conn.execute(sql, params).fetchall()


def already_saved(path):
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8-sig") as f:
        return {(row["model"], row["question"]) for row in csv.DictReader(f)}


def append_rows(path, columns, rows):
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8-sig" if is_new else "utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


def paper_rows(model, gene, question, hits):
    return [
        {
            "model": model,
            "gene": gene,
            "question": question,
            "rank": rank,
            "pmid": pmid,
            "dist": round(float(dist), 4),
            "title": title,
            "abstract": abstract,
            "relevance": "",
        }
        for rank, (pmid, title, abstract, dist) in enumerate(hits, start=1)
    ]


def answer_path(out_dir, model, question):
    name = re.sub(r"[^A-Za-z0-9]+", "_", question).strip("_")
    return out_dir / f"{name}__{model}.txt"


def answer_text(model, gene, question, hits, answer):
    retrieved = [str(hit[0]) for hit in hits]
    cited = set(re.findall(r"\b\d{7,8}\b", answer))
    invented = sorted(cited - set(retrieved))
    papers = "\n".join(
        f"{rank}. [PMID {pmid}] ({dist:.3f}) {title}"
        for rank, (pmid, title, abstract, dist) in enumerate(hits, start=1)
    )
    return (
        f"Question: {question}\nModel: {model}\nGene filter: {gene}\n\n"
        f"ANSWER\n{answer.strip()}\n\n"
        f"PAPERS\n{papers}\n\n"
        f"CITATIONS\nCited {len(cited & set(retrieved))} of {len(retrieved)} retrieved papers\n"
        f"Cited but not retrieved: {', '.join(invented) or 'none'}\n"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the evaluation questions with the gene filter."
    )
    parser.add_argument(
        "--models", nargs="+", choices=list(MODELS), default=list(MODELS)
    )
    parser.add_argument(
        "-k", type=int, default=5, help="papers per question (default 5)"
    )
    parser.add_argument("--no-llm", action="store_true", help="only save the papers")
    parser.add_argument(
        "--ask",
        nargs=2,
        action="append",
        metavar=("GENE", "QUESTION"),
        help="ask this instead of the 10 questions (can be repeated)",
    )
    parser.add_argument(
        "--name", help="folder in results/ (default gene_filter, or custom with --ask)"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    questions = (
        [(gene.upper(), question) for gene, question in args.ask]
        if args.ask
        else QUESTIONS
    )
    out_dir = RESULTS_DIR / (args.name or ("custom" if args.ask else "gene_filter"))
    papers_csv = out_dir / "papers.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    papers_done = already_saved(papers_csv)

    # search first and close the connection, because Mistral takes minutes per answer
    results = []
    with psycopg.connect(
        host="localhost",
        port=5432,
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    ) as conn:
        register_vector(conn)
        for model in args.models:
            for gene, question in questions:
                hits = search(conn, model, gene, question, args.k)
                print(f"{model:7} {gene:7} {len(hits)} papers", flush=True)
                results.append((model, gene, question, hits))
                if (model, question) not in papers_done:
                    append_rows(
                        papers_csv,
                        PAPERS_COLUMNS,
                        paper_rows(model, gene, question, hits),
                    )
    print(f"Papers saved in {papers_csv}")

    if args.no_llm:
        return

    for i, (model, gene, question, hits) in enumerate(results, start=1):
        path = answer_path(out_dir, model, question)
        if path.exists() or not hits:
            continue
        print(f"\n--- {i}/{len(results)} {model}: {question}", flush=True)
        answer = generate(build_prompt(question, hits))
        path.write_text(
            answer_text(model, gene, question, hits, answer), encoding="utf-8"
        )
    print(f"\nAnswers saved in {out_dir}")


if __name__ == "__main__":
    main()
