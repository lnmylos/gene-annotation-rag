# gene-annotation-rag

## Objective

This repo continues the work done in [gene-annotation-timeline](https://lnmylos.github.io/posts/gene-anotation-time-line/). To improve the quality of the analysis and to structure the data more formally, I built a RAG pipeline over about 775,000 PubMed abstracts and ran a series of analyses driven by semi-structured questions.
I compared two embedding models: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), a small general-purpose model, and [MedCPT](https://huggingface.co/collections/ncbi/medcpt), which is based on [PubMedBERT](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext).

To test the capabilities of this data model, the queries to the RAG database were sent to [Mistral 7B](https://ollama.com/library/mistral), running locally with [Ollama](https://ollama.com).

The article that accompanies this repository can be found [here](https://lnmylos.github.io/posts/gene-annotation-rag/).

## Pipeline

### Data pipeline: metadata and abstracts
The first step fo the work is the formalization, organizatin and cleaning of the data from the first article.
Once the initial data was uploaded to a database, a selection of pubmed_id was done to start the abstract retrieval. In the first article, analysis were limited tot he title, limiting a lot the amount of information that can be obtained from a paper.


```mermaid
flowchart LR
    subgraph S1["1. Curated files<br/>from the gene-timelines project"]
        direction TB
        meta["gene2pubmed metadata"] --> sel["selected gene2pubmed"]
        tl["gene timelines"]
    end

    subgraph S2["2. Raw data load<br/>DuckDB into Postgres"]
        raw[("Postgres<br/>raw tables<br/><br/>4 tables")]
    end

    subgraph S3["3. Abstract fetching<br/>PubMed API"]
        direction TB
        ncbi(["NCBI E-utilities"]) -->|title + abstract| sqlite[("abstracts.sqlite")]
    end

    subgraph S4["4. Abstracts load<br/>DuckDB into Postgres"]
        abs[("Postgres<br/>Abstracts tables<br/><br/>1 table")]
    end

    subgraph S5["5. Transformation<br/>dbt, schema analytics"]
        direction TB
        inter["intermediate models<br/>drop NULL abstracts<br/>drop some gene types<br/>keep ≥ 50 words"]
        cons[("analytics__consolidated<br/>1.97M gene x paper pairs")]
        papers[("analytics__papers<br/>775,676 papers<br/>one row per paper")]
        inter --> cons
        inter --> papers
        cons -. same PMIDs .-> papers
    end

    S1 -->|"metadata, IDs, timelines"| S2
    S2 -->|PMIDs| S3
    S3 --> S4
    S4 --> S5

    classDef process fill:#F5E8F7,stroke:#6A0066,color:#1F2937
    classDef table fill:#E4F2F1,stroke:#0E8A86,color:#1F2937
    classDef external fill:#F7F6D2,stroke:#A3A02A,color:#1F2937
    classDef key fill:#6A0066,stroke:#6A0066,color:#FFFFFF
    class meta,sel,tl,inter process
    class raw,sqlite,abs,cons table
    class ncbi external
    class papers key
```
Once the abstracts were retrieved, the embedding of the title + abstracts was done using the [pgvector](https://github.com/pgvector/pgvector), an extension for storing and searching vectors, with an HNSW index.

The database can now be queried using natual language questions and also strutured data.
The output of these quesries can be passed to a LLM as context and ask either the same question or a summary of the retrieved data.

### Search: answers with cited PMIDs

```mermaid
flowchart LR
    papers[("analytics__papers<br/>775,676 papers<br/>title + abstract")]

    subgraph S6["6. Embeddings<br/>sentence-transformers, stored in pgvector"]
        direction TB
        mini["all-MiniLM-L6-v2<br/>384 dims & general"]
        medcpt["MedCPT Article Encoder<br/>768 dims & biomedical"]
        pgv[("pgvector<br/>embeddings<br/><br/>one table per model<br/>HNSW cosine index")]
        mini --> pgv
        medcpt --> pgv
    end

    subgraph S7["7. RAG query<br/>retrieve, then generate"]
        direction LR
        q(["User question"]) -->|embedded with the same model| topk["Top-k retrieval<br/>cosine distance"]
        topk --> llm(["Mistral<br/>local, via Ollama"])
        llm --> ans["Answer<br/>+ cited PMIDs"]
    end

    papers --> mini
    papers --> medcpt
    pgv -->|nearest| topk
    papers -. join title, abstract .-> topk

    classDef process fill:#F5E8F7,stroke:#6A0066,color:#1F2937
    classDef table fill:#E4F2F1,stroke:#0E8A86,color:#1F2937
    classDef external fill:#F7F6D2,stroke:#A3A02A,color:#1F2937
    classDef key fill:#6A0066,stroke:#6A0066,color:#FFFFFF
    class mini,medcpt,topk process
    class pgv table
    class q,llm external
    class papers,ans key
```

## Layout

The repository is organized as follow:

```text
gene-annotation-rag/
├── docker-compose.yml          # Postgres 16 + pgvector, Adminer
├── requirements.txt
├── db/
│   ├── init/                   # SQL run on first start (enables pgvector)
│   └── some_checks/            # sanity-check queries
├── dbt_genes_rag/              # dbt project: raw -> int__* -> analytics__*
│   ├── models/
│   └── tests/generic/          # custom min_word_count test
├── scripts/
│   ├── ingest/
│   │   ├── extract_abstracts.py    # PubMed abstracts via NCBI E-utilities
│   │   └── loading_data_pg.py      # SQLite + CSVs -> Postgres (DuckDB)
│   ├── embeddings/
│   │   ├── embeddings_mini.py      # all-MiniLM-L6-v2
│   │   └── embeddings_medcpt.py    # MedCPT Article Encoder
│   ├── queries_llm/
│   │   ├── ask_ollama_gene.py      # one question, filtered by gene, answered by Mistral
│   │   ├── ask_ollama_nofilter.py  # same, searching all papers (no gene filter)
│   │   ├── run_gene_rag.py         # the evaluation questions, both models
│   │   └── query_simple.py         # retrieval only, top papers to CSV
│   └── process/
│       ├── relevance.xlsx              # manual relevance labels
│       ├── chart_style.py              # shared chart style
│       ├── plot_precision.py           # precision top 10 by model (violin)
│       ├── build_precision_dumbbell.py # correct papers per question and model
│       └── build_overlap_venn.py       # papers shared by the two models
└── results/                    # generated output (git-ignored), see results/README.md
```

## Setup

You will need a Postgres database with the [pgvector](https://github.com/pgvector/pgvector) extension.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
docker compose up -d      # Postgres on 127.0.0.1:5432, Adminer on :8080
ollama pull mistral       # answer generation
```

Create a `.env` file in the repo root with `POSTGRES_USER`, `POSTGRES_PASSWORD` and
`POSTGRES_DB`, `EMAIL` and `API_KEY` for NCBI are optional.

## How to run

The input files should go in `data/` (git-ignored): `gene_timeline.csv`,
`gene2pubmed_metadata.csv` and `selected_gene2pubmed.csv`.

```bash
python scripts/ingest/extract_abstracts.py
python scripts/ingest/loading_data_pg.py
cd dbt_genes_rag && dbt deps && dbt run && dbt test && cd ..
python scripts/embeddings/embeddings_mini.py
python scripts/embeddings/embeddings_medcpt.py # it can takes up to two weeks on very small machines

# one question
python scripts/queries_llm/ask_ollama_gene.py TET2 "What is the role of TET2 in myelodysplastic syndromes?"

# the evaluation questions, both models
python scripts/queries_llm/run_gene_rag.py
```

dbt expects a profile named `dbt_genes_rag` (schema `analytics`), configured in your own `~/.dbt/profiles.yml`.

## Results

See [`results/README.md`](results/README.md) for which script produced each folder.
[TODO: how the relevance labels were made and where the article's figures come from.]
