"""Read guide star data from the Spelunker Gold PostgreSQL database."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://spelunker:spelunker@localhost:5432/spelunker_gold"
)

# The neural networks' catalogs, written by ml/catalog.py: table -> (name, website folder).
ML_SITE = Path(os.environ.get("ML_SITE", "/Volumes/GalagaResearch/Developer/spelunker_gold_ml/site"))
ML_CATALOGS = {"ml_anomaly": ("Simulated training", ML_SITE),
               "ml_anomaly_labels": ("Trained on my labels", ML_SITE.with_name(ML_SITE.name + "_labels"))}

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



def _centroid_variance_term(axis):
    """sum((x - mean)² * x_err²) over the jitter window, for x_centroid or y_centroid.

    Expanded into plain sums, because SQL can't use the window's mean inside a sum.
    """
    x, err = f"g.{axis}", f"g.{axis}_err"
    return (f"(sum({x}^2 * {err}^2) OVER one_second"
            f" - 2 * avg({x}) OVER one_second * sum({x} * {err}^2) OVER one_second"
            f" + (avg({x}) OVER one_second)^2 * sum({err}^2) OVER one_second)")


# Jitter's 1-sigma error, propagated from the centroid errors of the n frames in its window:
#   jitter² = [sum((x - mean_x)²) + sum((y - mean_y)²)] / (n - 1)
#   d(jitter)/dx = (x - mean_x) / ((n - 1) * jitter), and the same for y, so
#   jitter_err² = [sum((x - mean_x)² x_err²) + sum((y - mean_y)² y_err²)] / ((n - 1) * jitter)²
# NULL (unknown) if any fitted frame in the window has no error, rather than too small.
JITTER_ERROR = f"""
    CASE WHEN count(g.x_centroid) OVER one_second = count(g.x_centroid_err) OVER one_second
          AND count(g.y_centroid) OVER one_second = count(g.y_centroid_err) OVER one_second
    THEN sqrt(greatest({_centroid_variance_term("x_centroid")} + {_centroid_variance_term("y_centroid")}, 0))
         / nullif((count(g.x_centroid) OVER one_second - 1) * {SERIES["jitter"][0]}, 0)
    END"""

# 1-sigma uncertainty of a series for one frame, from the Gaussian fit, where there is one.
# Major/minor width take the error of whichever axis they came from. Flux has none.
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
    "jitter":      JITTER_ERROR,
}

# The rolling window used by "jitter": 16 frames (~1 s), never crossing into another file.
ONE_SECOND_WINDOW = "PARTITION BY g.file_id ORDER BY g.frame_index ROWS BETWEEN 8 PRECEDING AND 7 FOLLOWING"

JITTER_WINDOW_FRAMES = 16

# Bin sizes to try, smallest first, when binning is "auto".
AUTO_BIN_SECONDS = [1, 5, 10, 30, 60, 300, 900]
MAX_POINTS = 20_000


def query(sql, params=None):
    """Run a SQL query and return the result as a pandas DataFrame."""
    with psycopg.connect(DATABASE_URL) as conn:
        cursor = conn.execute(sql, params)
        column_names = [column.name for column in cursor.description]
        return pd.DataFrame(cursor.fetchall(), columns=column_names)


def data_version():
    """Changes whenever files are loaded or reloaded (they always get new IDs)."""
    row = query("SELECT max(file_id) AS newest, count(*) AS files FROM guide_star_file").iloc[0]
    return row["newest"], row["files"]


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


def ml_anomalies(table, program_id, obs_nums=None, visits=None):
    """Anomalies in one of the ML_CATALOGS tables, in time order."""
    where, params = _filter(program_id, obs_nums, visits)
    return query(f"""
        SELECT a.kind, a.confidence, extract(epoch FROM a.start_utc)::float8 / 86400 + 40587 AS start_mjd,
               extract(epoch FROM a.end_utc)::float8 / 86400 + 40587 AS end_mjd
        FROM {table} a JOIN guide_star_file f USING (file_name) WHERE {where} ORDER BY start_mjd""", params)


def labels():
    """Your hand labels so far: {task number: answer}."""
    return dict(query("SELECT task_id, answer FROM label").to_numpy().tolist())


def save_label(task_id, answer):
    """Save one hand label. Labelling the same task again replaces the answer."""
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("""
            INSERT INTO label (task_id, answer) VALUES (%s, %s)
            ON CONFLICT (task_id) DO UPDATE SET answer = excluded.answer, labelled_at = now()""", (task_id, answer))


def stored_as_arrays(program_id):
    """True if the program was loaded by load_fits.py (fit_series), not load_database.py."""
    return not query(
        "SELECT EXISTS (SELECT 1 FROM gaussian_fit JOIN guide_star_file USING (file_id)"
        " WHERE program_id = %s) AS found", (program_id,))["found"][0]


def auto_bin_seconds(program_id, obs_nums=None, visits=None):
    """Smallest bin size that keeps the plot under MAX_POINTS points (None = no binning)."""
    where, params = _filter(program_id, obs_nums, visits)
    if stored_as_arrays(program_id):
        counts = "fit_series"
    else:
        counts = "(SELECT file_id, count(*) AS frame_count FROM gaussian_fit GROUP BY file_id)"
    summary = query(
        f"""
        SELECT sum(frame_count) AS frames, sum(end_mjd - start_mjd) * 86400 AS seconds
        FROM guide_star_file f
        JOIN {counts} counts ON counts.file_id = f.file_id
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
    if stored_as_arrays(program_id):
        return _time_series_from_arrays(series_names, program_id, obs_nums, visits, bin_seconds)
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
        # Neighbouring jitter values share frames, so 16 of them count as one measurement.
        frames_shared = {"jitter": JITTER_WINDOW_FRAMES}
        median_errors = [
            f"1.2533 / sqrt(sum(1 / nullif({name}_err, 0)^2) / {frames_shared.get(name, 1)}) AS {name}_err"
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


# ---------- Programs stored as arrays (fit_series) ----------
# The same calculations as the SQL above, in numpy: these programs have up to
# 11 million frames, too many to unpack into rows and sort in the database.

FIT_COLUMNS = ["amplitude", "x_centroid", "y_centroid", "x_stddev", "y_stddev", "theta", "background"]


def _window_sum(values):
    """Sum over 8 frames before to 7 after each frame, cut off at the file's ends."""
    n = len(values)
    total = np.concatenate([[0.0], np.cumsum(values)])
    frame = np.arange(n)
    return total[np.minimum(frame + 8, n)] - total[np.maximum(frame - 8, 0)]


def _jitter(columns):
    """Rolling jitter of one file and its propagated error (see JITTER_ERROR)."""
    variance = error_sum = 0.0
    errors_known = True
    for axis in ("x_centroid", "y_centroid"):
        x, err = columns[axis], columns[f"{axis}_err"]
        fitted, has_error = np.isfinite(x), np.isfinite(err)
        n = _window_sum(fitted)
        middle = np.median(x[fitted]) if fitted.any() else 0.0  # keeps the sums accurate
        x = np.where(fitted, x - middle, 0)
        weight = np.where(has_error, err, 0) ** 2
        mean = _window_sum(x) / n
        variance = variance + np.where(n > 1, (_window_sum(x**2) - n * mean**2) / (n - 1), np.nan)
        error_sum = error_sum + (_window_sum(x**2 * weight) - 2 * mean * _window_sum(x * weight)
                                 + mean**2 * _window_sum(weight))
        errors_known = errors_known & (n == _window_sum(has_error))
    jitter = np.sqrt(np.maximum(variance, 0))
    error = np.sqrt(np.maximum(error_sum, 0)) / ((n - 1) * jitter)
    return jitter, np.where(errors_known & np.isfinite(error), error, np.nan)


def _derive(name, columns):
    """One series and its error (or None) for every frame of a file."""
    if name == "jitter":
        return _jitter(columns)
    if name in ("major_width", "minor_width"):
        x, y = np.abs(columns["x_stddev"]), np.abs(columns["y_stddev"])
        take_x = (x >= y) == (name == "major_width")
        return np.where(take_x, x, y), np.where(take_x, columns["x_stddev_err"], columns["y_stddev_err"])
    if name in FIT_COLUMNS:
        return columns[name], columns[f"{name}_err"]
    return np.full(len(columns["time_mjd"]), np.nan), None  # flux: not measured for these programs


def _columns_needed(series_names):
    needed = set()
    for name in series_names:
        needed |= {"jitter": {"x_centroid", "y_centroid"}, "major_width": {"x_stddev", "y_stddev"},
                   "minor_width": {"x_stddev", "y_stddev"}}.get(name, {name} & set(FIT_COLUMNS))
    return [column for name in FIT_COLUMNS if name in needed for column in (name, f"{name}_err")]


def _per_bin(values, size):
    """Values as a (bins, frames) table padded with NaN, given each bin's frame count."""
    table = np.full((len(size), size.max()), np.nan)
    table[np.arange(size.max()) < size[:, None]] = values
    return table


def _median(table):
    """Median of each row, ignoring NaN."""
    table = np.sort(table, axis=1)  # NaN goes last
    n = np.isfinite(table).sum(1)
    row = np.arange(len(table))
    middle = (table[row, np.maximum(n - 1, 0) // 2] + table[row, np.minimum(n // 2, table.shape[1] - 1)]) / 2
    return np.where(n > 0, middle, np.nan)


def _time_series_from_arrays(series_names, program_id, obs_nums, visits, bin_seconds):
    where, params = _filter(program_id, obs_nums, visits)
    stored = _columns_needed(series_names)
    arrays = "".join(f", array_send(s.{column})" for column in stored)
    pieces = []
    with psycopg.connect(DATABASE_URL) as conn, conn.cursor("files", binary=True) as cursor:
        cursor.itersize = 20
        cursor.execute(
            f"SELECT f.file_id, f.obs_num, f.start_mjd, f.end_mjd, s.frame_count{arrays}"
            f" FROM fit_series s JOIN guide_star_file f USING (file_id) WHERE {where} ORDER BY f.start_mjd",
            params)
        for file_id, obs_num, start, end, frame_count, *raw in cursor:
            # array_send gives a 20-byte header, then a length and a value per frame.
            columns = {name: np.frombuffer(data, [("size", ">i4"), ("value", ">f4")], offset=20)["value"].astype(float)
                       for name, data in zip(stored, raw)}
            time = columns["time_mjd"] = np.linspace(start, end, frame_count)
            if bin_seconds is not None:
                bins = np.floor(time / (bin_seconds / 86400))
                first = np.flatnonzero(np.diff(bins, prepend=-1))
                size = np.diff(first, append=frame_count)
                time = np.add.reduceat(time - start, first) / size + start
            piece = {"file_id": np.full(len(time), file_id, np.int32),
                     "obs_num": np.full(len(time), obs_num, np.int32), "time_mjd": time}
            errors = {}
            with np.errstate(all="ignore"):
                for name in series_names:
                    values, error = _derive(name, columns)
                    if bin_seconds is not None:
                        values = _median(_per_bin(values, size))
                        if error is not None:
                            weights = np.where(error > 0, 1 / error**2, 0)
                            shared = JITTER_WINDOW_FRAMES if name == "jitter" else 1
                            error = 1.2533 / np.sqrt(np.add.reduceat(weights, first) / shared)
                            error[~np.isfinite(error)] = np.nan
                    # The fits are stored with 4 to 7 digits, so float32 is enough here.
                    piece[name] = values.astype(np.float32)
                    if error is not None:
                        errors[f"{name}_err"] = error.astype(np.float32)
            pieces.append(pd.DataFrame({**piece, **errors}))
    if not pieces:
        return pd.DataFrame(columns=["file_id", "obs_num", "time_mjd", *series_names])
    return pd.concat(pieces, ignore_index=True)
