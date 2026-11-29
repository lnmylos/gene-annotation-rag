{{ config(materialized='table') }}
SELECT
    sel.tax_id,
    sel.gene_id,
    tml.symbol,
    tml.type_of_gene,
    abs.pubmed_id,
    met.title,
    abs.abstract,
    met.source,
    CASE WHEN met.pubdate ~ '^\d{4}'
         THEN CAST(SUBSTR(met.pubdate, 1, 4) AS INTEGER) END AS yr_publication
FROM {{ ref('int__selected_processing') }} sel
INNER JOIN {{ ref('int__abstract_processing') }} abs ON sel.pubmed_id = abs.pubmed_id
INNER JOIN {{ ref('int__timeline_processing') }} tml ON sel.gene_id = tml.gene_id
INNER JOIN {{ ref('int__metadata_processing') }} met ON sel.pubmed_id = met.pubmed_id
