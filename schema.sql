-- Spelunker Gold database structure.
-- Safe to run more than once: existing tables are left alone.

-- One row per FGS guide star FITS file downloaded from MAST.
CREATE TABLE IF NOT EXISTS guide_star_file (
    file_id         integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    program_id      integer          NOT NULL,
    obs_num         integer          NOT NULL,
    visit           integer          NOT NULL,
    file_name       text             NOT NULL UNIQUE,
    guide_star_id   text,
    gaia_source_id  bigint,
    start_mjd       double precision,
    end_mjd         double precision
);

-- One row per frame: the 2D Gaussian fit to the guide star in that frame.
CREATE TABLE IF NOT EXISTS gaussian_fit (
    fit_id       bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    file_id      integer NOT NULL REFERENCES guide_star_file (file_id) ON DELETE CASCADE,
    frame_index  integer NOT NULL,           -- frame position within its file
    time_mjd     double precision NOT NULL,
    amplitude    double precision,
    x_centroid   double precision,
    y_centroid   double precision,
    x_stddev     double precision,
    y_stddev     double precision,
    theta        double precision,
    background   double precision,
    UNIQUE (file_id, frame_index)
);

CREATE INDEX IF NOT EXISTS gaussian_fit_time_idx ON gaussian_fit (time_mjd);

-- 1-sigma uncertainty of each fit parameter, from the fit's covariance matrix.
-- Added with ALTER so a database made before these columns existed gets them too.
ALTER TABLE gaussian_fit
    ADD COLUMN IF NOT EXISTS amplitude_err   double precision,
    ADD COLUMN IF NOT EXISTS x_centroid_err  double precision,
    ADD COLUMN IF NOT EXISTS y_centroid_err  double precision,
    ADD COLUMN IF NOT EXISTS x_stddev_err    double precision,
    ADD COLUMN IF NOT EXISTS y_stddev_err    double precision,
    ADD COLUMN IF NOT EXISTS theta_err       double precision,
    ADD COLUMN IF NOT EXISTS background_err  double precision;

-- One row per frame: optimized aperture photometry from Spelunker's
-- optimize_photometry(). Joins to gaussian_fit on (file_id, frame_index).
CREATE TABLE IF NOT EXISTS photometry (
    file_id      integer NOT NULL REFERENCES guide_star_file (file_id) ON DELETE CASCADE,
    frame_index  integer NOT NULL,
    time_mjd     double precision NOT NULL,
    flux         double precision,
    PRIMARY KEY (file_id, frame_index)
);
