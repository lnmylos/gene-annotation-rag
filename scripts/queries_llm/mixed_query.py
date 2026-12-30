import torch
from transformers import AutoTokenizer, AutoModel

PERIODS = {"1970s": (1970, 1979), "1980s": (1980, 1989), "1990s": (1990, 1999),
           "2000-2004": (2000, 2004), "2005-2009": (2005, 2009),
           "2010-2014": (2010, 2014), "2015-2019": (2015, 2019),
           "2020-2024": (2020, 2024)}

# MedCPT: questions use the QUERY encoder
qtok = AutoTokenizer.from_pretrained("ncbi/MedCPT-Query-Encoder")
qmod = AutoModel.from_pretrained("ncbi/MedCPT-Query-Encoder").eval()

def embed_query(text):
    with torch.no_grad():
        enc = qtok(text, truncation=True, max_length=64, return_tensors="pt")
        return qmod(**enc).last_hidden_state[0, 0, :].numpy()

SQL = """
SELECT p.pubmed_id, p.year, p.title, p.abstract,
       e.embedding <=> %(qvec)s AS dist
FROM analytics.embeddings_medcpt e
JOIN analytics.analytics__papers p USING (pubmed_id)
WHERE p.year BETWEEN %(y0)s AND %(y1)s
  AND (%(method)s::text IS NULL OR p.abstract ~* %(method)s)
ORDER BY dist
LIMIT %(k)s"""

def search_by_period(question, periods, method=None, k=5):
    qvec = embed_query(question)
    conn.execute("SET hnsw.iterative_scan = relaxed_order")
    return {name: conn.execute(SQL, {"qvec": qvec, "y0": y0, "y1": y1,
                                     "method": method, "k": k}).fetchall()
            for name, (y0, y1) in periods.items()}

hits = search_by_period("gene expression profiling in myelodysplastic syndromes",
                        {p: PERIODS[p] for p in ["2000-2004", "2015-2019"]})


import ollama
context = "\n\n".join(f"[{period}] PMID {r[0]} ({r[1]}): {r[2]}. {r[3]}"
                      for period, rows in hits.items() for r in rows)
prompt = (f"Using only these abstracts, compare how this topic was studied in each "
          f"period and which methods were used. Cite PMIDs.\n\n{context}")
print(ollama.generate(model="mistral", prompt=prompt)["response"])
