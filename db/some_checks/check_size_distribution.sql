SELECT width_bucket(
        array_length(
            regexp_split_to_array(abstract, '\s+'), 1
        ), 0, 300, 30
    ) AS bucket, count(*)
FROM raw.abstracts
GROUP BY
    1
ORDER BY 1;
