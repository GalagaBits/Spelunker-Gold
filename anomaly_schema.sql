-- Anomaly catalog tables. Loaded by load_anomalies.py.
CREATE TABLE IF NOT EXISTS anomaly_type (
    type_key           text PRIMARY KEY,
    name               text NOT NULL,
    category           text NOT NULL,
    summary            text,
    gaussian_signature text,          -- how the Gaussian-fit parameters behave
    likely_cause       text,
    confidence         text
);

-- One row per anomaly. Changes are measured against the level just before it:
-- positions in pixels, the others as a fraction (-0.8 = 80% lower).
CREATE TABLE IF NOT EXISTS anomaly (
    anomaly_id              integer PRIMARY KEY,
    type_key                text NOT NULL REFERENCES anomaly_type (type_key),
    visit                   text NOT NULL,
    program                 integer,
    file_name               text,
    guide_star_id           text,
    detector                text,
    instruments             text,       -- instruments with science exposures in this visit
    start_utc               timestamp NOT NULL,
    end_utc                 timestamp NOT NULL,
    duration_s              double precision,
    peak_dx                 double precision,
    peak_dy                 double precision,
    net_dx                  double precision,   -- lasting shift, after minus before
    net_dy                  double precision,
    min_amplitude_change    double precision,
    peak_width_x_change     double precision,
    peak_width_y_change     double precision,
    diagonal_stretch_change double precision,
    background_change       double precision,   -- as a fraction of the star's amplitude
    ring_freq_x             double precision,   -- strongest frequency, Hz
    ring_freq_y             double precision,
    likely_cause            text,
    exposure_context        text,
    pixel                   integer             -- 8 * row + column, -1 if not one pixel
);
CREATE INDEX IF NOT EXISTS anomaly_type_idx ON anomaly (type_key);
CREATE INDEX IF NOT EXISTS anomaly_visit_idx ON anomaly (visit);
CREATE INDEX IF NOT EXISTS anomaly_start_idx ON anomaly (start_utc);

-- Anomalies found by the neural network (ml/catalog.py).
CREATE TABLE IF NOT EXISTS ml_anomaly (
    anomaly_id  integer PRIMARY KEY,
    kind        text NOT NULL,
    confidence  real NOT NULL,          -- 0 to 1
    visit       text NOT NULL,
    program     integer,
    file_name   text NOT NULL,
    start_utc   timestamp NOT NULL,
    end_utc     timestamp NOT NULL
);
CREATE INDEX IF NOT EXISTS ml_anomaly_program_idx ON ml_anomaly (program);

-- The same, from the network that was also trained on your labels (ml/train_on_labels.py).
-- LIKE copies the columns, primary key and index of ml_anomaly.
CREATE TABLE IF NOT EXISTS ml_anomaly_labels (LIKE ml_anomaly INCLUDING ALL);
