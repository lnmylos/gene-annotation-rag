# results

```text
results/
├── without_gene_filter/    # query_simple.py: first runs, no gene filter
│   ├── <question>__minilm.csv      # top-10 papers per question and model
│   └── <question>__medcpt.csv
├── gene_filter/            # run_gene_rag.py: the 10 evaluation questions, with gene filter
│   ├── papers.csv
│   └── answers_llm/
│       ├── <question>__minilm.txt  # Mistral answers
│       └── <question>__medcpt.txt
├── specific_question/      # run_gene_rag.py --ask: extra more specific questions
│   ├── papers.csv
│   ├── <question>__minilm.txt
│   └── <question>__medcpt.txt
└── plots/                  # build_precision_dumbbell.py, build_overlap_venn.py
    ├── precision_dumbbell.png
    └── overlap_venn.png
```
