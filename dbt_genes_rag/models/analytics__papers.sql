SELECT
    DISTINCT pubmed_id,
    title,
    "source",
    pubdate,
    authors
FROM {{ ref("int__metadata_processing") }}
