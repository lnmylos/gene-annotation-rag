SELECT
    pubmed_id,
    title,
    "source",
    pubdate,
    authors
FROM {{ source("raw", "gene2pubmed_metadata") }}
WHERE
    pubmed_id is not NULL
    AND title is not NULL
    AND "source" is not NULL
    AND pubdate is not NULL
    AND authors is not NULL
