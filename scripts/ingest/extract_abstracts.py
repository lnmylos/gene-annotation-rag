"""
Extraction of abstracts for the PubMed IDs in selected_gene2pubmed.csv using
NCBI E-utilities (efetch).
"""

import argparse
import os
import sqlite3
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
import requests

load_dotenv()
BASE_DIR = Path(__file__).resolve().parents[2]
INPUT_FILE = BASE_DIR / "data" / "selected_gene2pubmed.csv"
OUTPUT_DB = BASE_DIR / "data" / "abstracts.sqlite"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
TOOL = "gene-annotation-timeline"  # referencing previous project

EMAIL = os.environ.get("EMAIL")
API_KEY = os.environ.get("API_KEY")

BATCH_SIZE = 200
# NCBI limit: 3 requests/s without an API key, 10 with one.
MIN_INTERVAL = 0.15
MAX_ATTEMPTS = 6
RETRY_STATUS = {429, 500, 502, 503, 504}


def chunk_list(lst, n):
    """Chunking function for a list"""
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


def request_batch(session, pmids):
    """
    POST one efetch request, retrying temporary failures with exponential backoff.
    Returns: the parsed XML root
    """
    data = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
        "tool": TOOL,
    }
    if EMAIL:
        data["email"] = EMAIL
    if API_KEY:
        data["api_key"] = API_KEY

    for attempt in range(1, MAX_ATTEMPTS + 1):
        wait = 5 * 2 ** (attempt - 1)
        try:
            response = session.post(EFETCH_URL, data=data, timeout=60)
            if response.status_code in RETRY_STATUS:
                retry_after = response.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    wait = max(wait, int(retry_after))
                error = f"HTTP {response.status_code}"
            else:
                response.raise_for_status()  # other errors are not retried
                root = ET.fromstring(response.content)
                if root.tag == "PubmedArticleSet":
                    return root
                error = f"unexpected XML root <{root.tag}>"
        except (
            requests.ConnectionError,
            requests.Timeout,
            requests.exceptions.ChunkedEncodingError,
            ET.ParseError,
        ) as exc:
            error = type(exc).__name__

        if attempt < MAX_ATTEMPTS:
            print(f"  attempt {attempt} failed ({error}), retrying in {wait}s")
            time.sleep(wait)

    raise RuntimeError(f"Batch failed after {MAX_ATTEMPTS} attempts: {error}")


def parse_abstracts(root):
    """
    Returns: dict of pubmed_id -> abstract text ("" if the record has none)
    """
    # PubMed returns journal articles and books under different tags
    record_types = (
        ("PubmedArticle/MedlineCitation", "Article/Abstract/AbstractText"),
        ("PubmedBookArticle/BookDocument", "Abstract/AbstractText"),
    )

    results = {}
    for record_path, abstract_path in record_types:
        for record in root.findall(record_path):
            parts = []
            for node in record.findall(abstract_path):
                text = "".join(node.itertext()).strip()
                label = node.get("Label")
                if text:
                    parts.append(f"{label}: {text}" if label else text)
            results[record.findtext("PMID")] = "\n".join(parts)

    return results


def open_db(path):
    """Open the output SQLite database, creating the table on the first run."""
    conn = sqlite3.connect(path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS abstracts (
            pubmed_id  INTEGER PRIMARY KEY,
            abstract   TEXT,
            status     TEXT NOT NULL,  -- ok | no_abstract | not_returned
            fetched_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """)
    return conn


def save_batch(conn, pmids, results):
    """Store every requested ID, so empty or missing ones are not refetched."""
    rows = []
    for pmid in pmids:
        if pmid not in results:
            rows.append((int(pmid), None, "not_returned"))
        elif not results[pmid]:
            rows.append((int(pmid), None, "no_abstract"))
        else:
            rows.append((int(pmid), results[pmid], "ok"))

    with conn:  # one transaction: the whole batch is saved, or none of it
        conn.executemany(
            "INSERT OR REPLACE INTO abstracts (pubmed_id, abstract, status) "
            "VALUES (?, ?, ?)",
            rows,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="max number of batches (for testing)")
    args = parser.parse_args()

    ids = pd.read_csv(INPUT_FILE, usecols=["pubmed_id"])["pubmed_id"].unique()

    conn = open_db(OUTPUT_DB)
    done = {row[0] for row in conn.execute("SELECT pubmed_id FROM abstracts")}
    to_fetch = [str(pmid) for pmid in ids if pmid not in done]
    batches = list(chunk_list(to_fetch, BATCH_SIZE))[: args.limit]
    print(f"{len(ids)} IDs, {len(done)} stored, {len(batches)} batches to run")

    start = time.monotonic()
    try:
        with requests.Session() as session:
            for i, batch in enumerate(batches, 1):
                request_start = time.monotonic()
                root = request_batch(session, batch)
                save_batch(conn, batch, parse_abstracts(root))

                if i % 25 == 0 or i == len(batches):
                    elapsed = time.monotonic() - start
                    eta = elapsed / i * (len(batches) - i)
                    print(f"batch {i}/{len(batches)}, ETA {eta / 60:.0f} min")

                # polite delay and counting the time the request already took
                time.sleep(max(0, MIN_INTERVAL - (time.monotonic() - request_start)))
    except KeyboardInterrupt:
        print("\nStopped. Run again to resume.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
