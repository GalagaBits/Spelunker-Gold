-- Writes your labels as CSV for ml/train_on_labels.py. JOIN pairs every answer with its event.
COPY (
    SELECT task_id, t.source, t.found_as, t.file_name, t.start_utc, t.end_utc, l.answer
    FROM label_task t
    JOIN label l USING (task_id)
    ORDER BY task_id
) TO STDOUT WITH (FORMAT csv, HEADER);
