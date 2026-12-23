"""Download a JWST program's guide star data with Spelunker, fit a 2D Gaussian
to every frame (with 1-sigma uncertainties), measure optimized photometry, and
store it all in PostgreSQL.

Usage:
    python load_database.py                 # program 1534, all observations
    python load_database.py --pid 1534 --obs 2

The database is chosen with the DATABASE_URL environment variable.
"""

import argparse
import math
import os
from pathlib import Path

import numpy as np
import psycopg
import spelunker

DEFAULT_URL = "postgresql://spelunker:spelunker@localhost:5432/spelunker_gold"
SCHEMA_FILE = Path(__file__).with_name("schema.sql")

# Spelunker's fit column names -> our database column names.
FIT_COLUMNS = {
    "amplitude": "amplitude",
    "x_mean": "x_centroid",
    "y_mean": "y_centroid",
    "x_stddev": "x_stddev",
    "y_stddev": "y_stddev",
    "theta": "theta",
    "offset": "background",
}
# Each parameter's 1-sigma uncertainty: Spelunker's "<name>_err" -> "<column>_err".
ERROR_COLUMNS = {f"{name}_err": f"{column}_err" for name, column in FIT_COLUMNS.items()}


def to_bigint(value):
    """Convert a catalog value such as a Gaia ID to int, or None if it is missing."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def to_float(value):
    """Convert to float, storing failed fits (NaN) as NULL."""
    value = float(value)
    return None if math.isnan(value) else value


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pid", type=int, default=1534, help="JWST program ID")
    parser.add_argument("--obs", default="None", help="only this observation number")
    args = parser.parse_args()

    # 1. Download the guide star data, fit every frame, and measure photometry.
    spk = spelunker.load(pid=args.pid, obs_num=args.obs)
    print(f"Loaded {len(spk.fg_array)} frames from {len(spk.fg_table)} files.")

    fits = spk.gauss2d_fit(ncpus=os.cpu_count(), return_errors=True)
    spk.optimize_photometry()  # replaces spk.fg_flux with the optimized flux
    frame_times = np.asarray(spk.fg_time, dtype=float)
    frame_fluxes = np.asarray(spk.fg_flux, dtype=float)

    # Spelunker joins all files into one time series, so match each frame
    # back to its file by time: a frame belongs to the last file started before it.
    files = spk.fg_datamodel  # same order as spk.fg_table, sorted by start time
    file_start_times = np.array([f.meta.guidestar.data_start for f in files])
    file_of_frame = np.searchsorted(file_start_times, frame_times, side="right") - 1
    file_of_frame = np.clip(file_of_frame, 0, len(files) - 1)

    with psycopg.connect(os.environ.get("DATABASE_URL", DEFAULT_URL)) as conn:
        # 2. Create the tables.
        conn.execute(SCHEMA_FILE.read_text())

        # Re-running replaces this program's rows instead of duplicating them.
        conn.execute("DELETE FROM guide_star_file WHERE program_id = %s", (args.pid,))

        # 3. One row per file.
        file_ids = []
        for row, model in zip(spk.fg_table, files):
            file_id = conn.execute(
                """
                INSERT INTO guide_star_file (program_id, obs_num, visit, file_name,
                    guide_star_id, gaia_source_id, start_mjd, end_mjd)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING file_id
                """,
                (
                    args.pid,
                    int(row["obs_num"]),
                    int(row["visit"]),
                    str(row["filenames"]),
                    str(row["gs_id"]),
                    to_bigint(row["GAIAdr3sourceID"]),
                    float(model.meta.guidestar.data_start),
                    float(model.meta.guidestar.data_end),
                ),
            ).fetchone()[0]
            file_ids.append(file_id)

        # 4. Number each frame within its file.
        frame_rows = []  # (file_id, frame_index) for every frame, in time order
        frames_seen_per_file = [0] * len(files)
        for file_position in file_of_frame:
            frame_rows.append((
                file_ids[file_position],
                frames_seen_per_file[file_position],
            ))
            frames_seen_per_file[file_position] += 1

        # 5. One fit row and one photometry row per frame, streamed with COPY
        #    because there can be millions.
        fit_columns = ", ".join([*FIT_COLUMNS.values(), *ERROR_COLUMNS.values()])
        with conn.cursor().copy(
            f"COPY gaussian_fit (file_id, frame_index, time_mjd, {fit_columns}) FROM STDIN"
        ) as copy:
            for (file_id, frame_index), time_mjd, fit in zip(frame_rows, frame_times, fits):
                fit_values = [to_float(fit[name]) for name in [*FIT_COLUMNS, *ERROR_COLUMNS]]
                copy.write_row((file_id, frame_index, time_mjd, *fit_values))

        with conn.cursor().copy(
            "COPY photometry (file_id, frame_index, time_mjd, flux) FROM STDIN"
        ) as copy:
            for (file_id, frame_index), time_mjd, flux in zip(frame_rows, frame_times, frame_fluxes):
                copy.write_row((file_id, frame_index, time_mjd, to_float(flux)))

    print(f"Stored {len(file_ids)} files, {len(fits)} Gaussian fits "
          f"and {len(frame_fluxes)} photometry points.")


if __name__ == "__main__":
    main()
