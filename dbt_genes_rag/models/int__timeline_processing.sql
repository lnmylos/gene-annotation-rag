SELECT
    tax_id,
    gene_id,
    symbol,
    type_of_gene
FROM {{ source("raw", "genes_timelines") }}
WHERE
    tax_id = 9606
    AND gene_id is not NULL
    AND symbol is not NULL
    AND type_of_gene not in ('biological-region', 'other', 'unknown')
    AND type_of_gene is not NULL
