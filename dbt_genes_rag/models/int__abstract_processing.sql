SELECT pubmed_id, abstract
FROM {{ source("raw", "abstracts") }}
WHERE
    pubmed_id is not NULL
    AND status = 'ok'
    AND array_length(
        regexp_split_to_array(abstract, '\s+'),
        1
    ) > 50
