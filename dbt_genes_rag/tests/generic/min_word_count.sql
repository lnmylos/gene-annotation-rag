{% test min_word_count(model, column_name, min_words=50) %}
select *
from {{ model }}
where array_length(regexp_split_to_array(trim({{ column_name }}), '\s+'), 1) < {{ min_words }}
{% endtest %}
