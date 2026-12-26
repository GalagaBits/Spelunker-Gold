-- Gaussian fits of every program, stored compactly: one row per file, with one array
-- element per frame. Loaded by load_fits.py. Lives in the "fits" tablespace, on the
-- external drive (see docker-compose.yml). NaN = the fit failed or has no error.
CREATE TABLE IF NOT EXISTS fit_series (
    file_id         integer PRIMARY KEY REFERENCES guide_star_file (file_id) ON DELETE CASCADE,
    frame_count     integer NOT NULL,
    amplitude       real[], x_centroid     real[], y_centroid     real[],
    x_stddev        real[], y_stddev       real[], theta          real[], background     real[],
    amplitude_err   real[], x_centroid_err real[], y_centroid_err real[],
    x_stddev_err    real[], y_stddev_err   real[], theta_err      real[], background_err real[]
) TABLESPACE fits;

-- Every fit in the database, one row per frame, whichever table it is stored in.
-- Always filter by program_id or file_id: there are about 180 million rows.
CREATE OR REPLACE VIEW frame_fit AS
SELECT f.program_id, f.obs_num, f.visit, g.file_id, g.frame_index, g.time_mjd,
       g.amplitude, g.x_centroid, g.y_centroid, g.x_stddev, g.y_stddev, g.theta, g.background,
       g.amplitude_err, g.x_centroid_err, g.y_centroid_err, g.x_stddev_err, g.y_stddev_err,
       g.theta_err, g.background_err
FROM gaussian_fit g JOIN guide_star_file f USING (file_id)
UNION ALL
SELECT f.program_id, f.obs_num, f.visit, s.file_id, (u.n - 1)::integer,
       f.start_mjd + (f.end_mjd - f.start_mjd) * (u.n - 1) / greatest(s.frame_count - 1, 1),
       nullif(u.amplitude, 'NaN'), nullif(u.x_centroid, 'NaN'), nullif(u.y_centroid, 'NaN'),
       nullif(u.x_stddev, 'NaN'), nullif(u.y_stddev, 'NaN'), nullif(u.theta, 'NaN'), nullif(u.background, 'NaN'),
       nullif(u.amplitude_err, 'NaN'), nullif(u.x_centroid_err, 'NaN'), nullif(u.y_centroid_err, 'NaN'),
       nullif(u.x_stddev_err, 'NaN'), nullif(u.y_stddev_err, 'NaN'), nullif(u.theta_err, 'NaN'),
       nullif(u.background_err, 'NaN')
FROM fit_series s JOIN guide_star_file f USING (file_id)
CROSS JOIN LATERAL unnest(
    s.amplitude, s.x_centroid, s.y_centroid, s.x_stddev, s.y_stddev, s.theta, s.background,
    s.amplitude_err, s.x_centroid_err, s.y_centroid_err, s.x_stddev_err, s.y_stddev_err,
    s.theta_err, s.background_err
) WITH ORDINALITY AS u (
    amplitude, x_centroid, y_centroid, x_stddev, y_stddev, theta, background,
    amplitude_err, x_centroid_err, y_centroid_err, x_stddev_err, y_stddev_err,
    theta_err, background_err, n);
