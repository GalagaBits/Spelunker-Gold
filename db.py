"""Read guide star data from the Spelunker Gold PostgreSQL database."""

import os

import pandas as pd
import psycopg

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://spelunker:spelunker@localhost:5432/spelunker_gold"
)

# Every time series that can be plotted: name -> (SQL for one frame, axis label).
SERIES = {
    "amplitude":   ("g.amplitude",  "Amplitude (counts)"),
    "x_centroid":  ("g.x_centroid", "X centroid (pixels)"),
    "y_centroid":  ("g.y_centroid", "Y centroid (pixels)"),
    "x_stddev":    ("g.x_stddev",   "X std dev (pixels)"),
    "y_stddev":    ("g.y_stddev",   "Y std dev (pixels)"),
    "theta":       ("g.theta",      "Theta (radians)"),
    "background":  ("g.background", "Background (counts)"),
    "flux":        ("p.flux",       "Optimized flux (counts)"),

    # Derived from the fit. The fitter can swap which axis it calls x and y (and
    # return negative widths), so the larger and smaller width are steadier.
    "major_width": ("greatest(abs(g.x_stddev), abs(g.y_stddev))", "Major width (pixels)"),
    "minor_width": ("least(abs(g.x_stddev), abs(g.y_stddev))",    "Minor width (pixels)"),
    # Jitter = sqrt(x_scatter² + y_scatter²), where the scatter is the centroid's
    # standard deviation over about one second (16 frames) around each frame.
    "jitter": ("sqrt(var_samp(g.x_centroid) OVER one_second + var_samp(g.y_centroid) OVER one_second)",
               "Jitter (pixels)"),
}

# 1-sigma uncertainty of a series for one frame, from the Gaussian fit, where there is one.
# Major/minor width take the error of whichever axis they came from. Flux and jitter have none.
SERIES_ERRORS = {
    "amplitude":   "g.amplitude_err",
    "x_centroid":  "g.x_centroid_err",
    "y_centroid":  "g.y_centroid_err",
    "x_stddev":    "g.x_stddev_err",
    "y_stddev":    "g.y_stddev_err",
    "theta":       "g.theta_err",
    "background":  "g.background_err",
    "major_width": "CASE WHEN abs(g.x_stddev) >= abs(g.y_stddev) THEN g.x_stddev_err ELSE g.y_stddev_err END",
    "minor_width": "CASE WHEN abs(g.x_stddev) >= abs(g.y_stddev) THEN g.y_stddev_err ELSE g.x_stddev_err END",
}

# The rolling window used by "jitter": 16 frames (~1 s), never crossing into another file.
ONE_SECOND_WINDOW = "PARTITION BY g.file_id ORDER BY g.frame_index ROWS BETWEEN 8 PRECEDING AND 7 FOLLOWING"

# Bin sizes to try, smallest first, when binning is "auto".
AUTO_BIN_SECONDS = [1, 5, 10, 30, 60, 300, 900]
MAX_POINTS = 20_000


def query(sql, params=None):
    """Run a SQL query and return the result as a pandas DataFrame."""
    with psycopg.connect(DATABASE_URL) as conn:
        cursor = conn.execute(sql, params)
        column_names = [column.name for column in cursor.description]
        return pd.DataFrame(cursor.fetchall(), columns=column_names)


def program_ids():
    """All program IDs in the database."""
    return query("SELECT DISTINCT program_id FROM guide_star_file ORDER BY 1")["program_id"].tolist()


def observations_and_visits(program_id):
    """The (obs_num, visit) pairs that exist for one program."""
    return query(
        "SELECT DISTINCT obs_num, visit FROM guide_star_file "
        "WHERE program_id = %s ORDER BY obs_num, visit",
        (program_id,),
    )


def _filter(program_id, obs_nums, visits):
    """WHERE clause and parameters for a program, optionally limited to some obs/visits."""
    where = "f.program_id = %(program_id)s"
    if obs_nums:
        where += " AND f.obs_num = ANY(%(obs_nums)s)"
    if visits:
        where += " AND f.visit = ANY(%(visits)s)"
    params = {"program_id": program_id, "obs_nums": obs_nums, "visits": visits}
    return where, params


def auto_bin_seconds(program_id, obs_nums=None, visits=None):
    """Smallest bin size that keeps the plot under MAX_POINTS points (None = no binning)."""
    where, params = _filter(program_id, obs_nums, visits)
    summary = query(
        f"""
        SELECT sum(frame_count) AS frames, sum(end_mjd - start_mjd) * 86400 AS seconds
        FROM guide_star_file f
        JOIN (SELECT file_id, count(*) AS frame_count FROM gaussian_fit GROUP BY file_id) counts
            ON counts.file_id = f.file_id
        WHERE {where}
        """,
        params,
    )
    frame_count = summary["frames"][0] or 0
    observed_seconds = summary["seconds"][0] or 0

    if frame_count <= MAX_POINTS:
        return None
    for bin_seconds in AUTO_BIN_SECONDS:
        if observed_seconds / bin_seconds <= MAX_POINTS:
            return bin_seconds
    return AUTO_BIN_SECONDS[-1]


def time_series(series_names, program_id, obs_nums=None, visits=None, bin_seconds=None):
    """Time series for the chosen parameters, one row per frame or per time bin.

    Returns columns: file_id, obs_num, time_mjd, one column per series name, and
    "<name>_err" (its 1-sigma uncertainty) for series that have one.
    Each bin holds the median of its frames, so a few failed fits don't skew it.
    Bins never span two files, so gaps between files stay visible.
    """
    where, params = _filter(program_id, obs_nums, visits)
    with_errors = [name for name in series_names if name in SERIES_ERRORS]

    # Step 1: one row per frame, with each chosen series (and its error) computed.
    frame_columns = ["g.file_id", "f.obs_num", "g.time_mjd"]
    frame_columns += [f"{SERIES[name][0]} AS {name}" for name in series_names]
    frame_columns += [f"{SERIES_ERRORS[name]} AS {name}_err" for name in with_errors]
    frames = f"""
        SELECT {", ".join(frame_columns)}
        FROM gaussian_fit g
        JOIN guide_star_file f ON f.file_id = g.file_id
        LEFT JOIN photometry p ON p.file_id = g.file_id AND p.frame_index = g.frame_index
        WHERE {where}
        WINDOW one_second AS ({ONE_SECOND_WINDOW})
    """

    # Step 2: keep every frame, or take the median in each time bin.
    if bin_seconds is None:
        sql = f"SELECT * FROM ({frames}) frames ORDER BY time_mjd"
    else:
        medians = [
            f"percentile_cont(0.5) WITHIN GROUP (ORDER BY {name}) AS {name}"
            for name in series_names
        ]
        # Error of a bin's median: 1.2533 / sqrt(sum of 1/error²). That is the error
        # of the weighted mean, times 1.2533 because a median is a bit noisier.
        median_errors = [
            f"1.2533 / sqrt(sum(1 / nullif({name}_err, 0)^2)) AS {name}_err"
            for name in with_errors
        ]
        params["bin_days"] = bin_seconds / 86400
        sql = f"""
            SELECT {", ".join(["file_id", "obs_num", "avg(time_mjd) AS time_mjd", *medians, *median_errors])}
            FROM ({frames}) frames
            GROUP BY file_id, obs_num, floor(time_mjd / %(bin_days)s)
            ORDER BY time_mjd
        """

    data = query(sql, params)
    return data.astype({name: float for name in [*series_names, *(f"{n}_err" for n in with_errors)]})
