"""Read guide star data from the Spelunker Gold PostgreSQL database."""

import os

import pandas as pd
import psycopg

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://spelunker:spelunker@localhost:5432/spelunker_gold"
)

# Every time series that can be plotted: name -> (SQL column, axis label).
SERIES = {
    "amplitude":  ("g.amplitude",  "Amplitude (counts)"),
    "x_centroid": ("g.x_centroid", "X centroid (pixels)"),
    "y_centroid": ("g.y_centroid", "Y centroid (pixels)"),
    "x_stddev":   ("g.x_stddev",   "X std dev (pixels)"),
    "y_stddev":   ("g.y_stddev",   "Y std dev (pixels)"),
    "theta":      ("g.theta",      "Theta (radians)"),
    "background": ("g.background", "Background (counts)"),
    "flux":       ("p.flux",       "Optimized flux (counts)"),
}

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

    Returns columns: file_id, time_mjd, and one column per series name.
    Bins never span two files, so gaps between files stay visible.
    """
    where, params = _filter(program_id, obs_nums, visits)
    tables = """
        FROM gaussian_fit g
        JOIN guide_star_file f ON f.file_id = g.file_id
        LEFT JOIN photometry p ON p.file_id = g.file_id AND p.frame_index = g.frame_index
    """

    if bin_seconds is None:
        columns = ", ".join(f"{SERIES[name][0]} AS {name}" for name in series_names)
        sql = f"""
            SELECT g.file_id, g.time_mjd, {columns}
            {tables}
            WHERE {where}
            ORDER BY g.time_mjd
        """
    else:
        columns = ", ".join(f"avg({SERIES[name][0]}) AS {name}" for name in series_names)
        params["bin_days"] = bin_seconds / 86400
        sql = f"""
            SELECT g.file_id, avg(g.time_mjd) AS time_mjd, {columns}
            {tables}
            WHERE {where}
            GROUP BY g.file_id, floor(g.time_mjd / %(bin_days)s)
            ORDER BY time_mjd
        """

    data = query(sql, params)
    return data.astype({name: float for name in series_names})
