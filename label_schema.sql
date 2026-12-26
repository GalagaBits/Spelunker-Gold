-- Hand labels, for measuring how accurate both anomaly catalogs are on real data.
-- Filled by ml/choose_labels.py (label_task) and the labelling page (label).

-- One row per stretch of data to look at. All are from the network's test programs.
CREATE TABLE IF NOT EXISTS label_task (
    task_id    integer PRIMARY KEY,
    source     text NOT NULL CHECK (source IN ('network', 'rules', 'quiet')),
    found_as   text NOT NULL,          -- what the source called it, e.g. 'blur' or 'settling'
    out_of     integer,                -- how many of these the source found in the test programs
    file_name  text NOT NULL,          -- joins to guide_star_file and both catalogs
    start_utc  timestamp NOT NULL,
    end_utc    timestamp NOT NULL
);

-- Your answer. A task has no row here until you label it.
CREATE TABLE IF NOT EXISTS label (
    task_id     integer PRIMARY KEY REFERENCES label_task (task_id),
    answer      text NOT NULL CHECK (answer IN ('shaking', 'blur', 'movement', 'shape change', 'pixel flash',
                                                'lost star', 'other', 'not an anomaly', 'unsure')),
    labelled_at timestamptz NOT NULL DEFAULT now()
);
