SELECT
    upper(symbol) AS gene,
    count(DISTINCT pubmed_id) AS papers_all_species
FROM analytics.analytics__consolidated
WHERE upper(symbol) IN ('ASXL1', 'TET2', 'RUNX1', 'JAK2',
                        'IDH1', 'IDH2', 'DNMT3A', 'CEBPA')
GROUP BY 1
ORDER BY 2 DESC;
