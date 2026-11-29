SELECT tax_id, gene_id, pubmed_id
FROM {{ source("raw", "gene2pubmed_selected") }}
WHERE
    tax_id = 9606
    AND gene_id is not NULL
    AND pubmed_id is not NULL
