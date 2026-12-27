"""Fits a 2D Gaussian to every frame of a visit, and keeps the results in a CSV file:

    spelunker_outputs/gaussfits/<program>/<program>_obs1_visit2_gaussfits.csv

The next time, the CSV is read instead of fitting again. Its columns:

    file            the file's date and time, and its part ("seg") if it has one
    frame           the number of the frame in that file, starting at 0
    time_mjd        when the frame was taken, as a Modified Julian Date (UTC)
    amplitude       how bright the star is, in counts
    x_centroid ...  where the star is, in pixels
    x_width ...     the two widths, as the fit gives them. The fit can swap X and Y.
    larger_width .. the same two widths, sorted by size, so they never swap
    theta           the angle of the X width, in radians, as the fit gives it
    background      the brightness around the star, in counts
    misfit          how far the pixels usually are from the fit, in counts
    leftover        the brightest pixel that remains after subtracting the fit, in counts

Frames without a good fit, for example because the star was lost, are left empty.
"""
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import pyarrow
import pyarrow.csv
from astropy.io import fits
from astropy.time import Time

from spelunker_gold.downloads import OUTPUTS, Stopped, path_of, visit_name
from spelunker_gold.gaussfit import fit_cube, leftovers

# How many digits after the point to keep.
DIGITS = {"time_mjd": 10, "amplitude": 2, "x_centroid": 5, "y_centroid": 5, "x_width": 5, "y_width": 5,
          "larger_width": 5, "smaller_width": 5, "theta": 5, "background": 2, "misfit": 2, "leftover": 2}


def label_of(name):
    """The part of a file name that differs within a visit, for example 2022340000825-seg001."""
    return name.split("_gs-fg_")[1].replace("_cal.fits", "")


def csv_path(program, observation, visit):
    return OUTPUTS / "gaussfits" / str(program) / f"{visit_name(program, observation, visit)}_gaussfits.csv"


def read_header(name):
    """When a file starts and ends (MJD), and the ID of its guide star."""
    with fits.open(path_of(name)) as file:
        header = file[0].header + file["SCI"].header
    start, end = (header["DATASTRT"], header["DATAEND"])
    if isinstance(start, str):  # some files have dates as text
        start, end = Time(start).mjd, Time(end).mjd
    return start, end, header.get("GDSTARID", "unknown")


def in_order(names):
    """Sort files by time. A file that overlaps the one before it holds the same frames, so skip it.

    Returns a list of (name, start, end, guide star).
    """
    files, last_end = [], 0
    for name, (start, end, star) in sorted(((n, read_header(n)) for n in names), key=lambda file: file[1][0]):
        if start >= last_end - 1e-6 and end > start:
            files.append((name, start, end, star))
            last_end = end
    return files


def hot_pixels(images, good):
    """Find pixels that stay far brighter than all four neighbours.

    A star's image is about 1.6 pixels wide, so its brightest pixel always has bright
    neighbours. A hot pixel does not.
    """
    hot, step = set(), 256
    for start in range(0, len(images), step):
        if len(images) - start < 48 and start:
            break
        typical = np.median(images[start:start + step][::4], axis=0)
        above = np.where(good, typical - np.median(typical), 0)
        edge = np.pad(above, 1)  # a border of zeros, so that pixels at the edge have neighbours too
        neighbour = np.max([edge[:-2, 1:-1], edge[2:, 1:-1], edge[1:-1, :-2], edge[1:-1, 2:]], axis=0)
        alone = (above > 4 * np.maximum(neighbour, 0)) & (above > 0.1 * above.max()) & good
        hot |= set(zip(*np.nonzero(alone)))
    return hot


def fit_file(name, start, end):
    """Fit every frame of one file. Returns a table with the columns listed above."""
    with fits.open(path_of(name), memmap=False) as file:
        images = file["SCI"].data.astype(np.float32)
        quality = file["DQ"].data
    if quality.ndim == 3:
        quality = np.bitwise_or.reduce(quality, axis=0)

    # Leave out the pixels that the telescope's own data marks as bad, and the hot ones.
    good = quality == 0
    for row, column in hot_pixels(images, good):
        good[row, column] = False

    fit = fit_cube(images, good)
    _, leftover, _ = leftovers(images, good, fit)
    amplitude, x, y, x_width, y_width, theta, background, misfit, fitted = fit.T

    table = pd.DataFrame({
        "file": label_of(name), "frame": np.arange(len(images)), "time_mjd": np.linspace(start, end, len(images)),
        "amplitude": amplitude, "x_centroid": x, "y_centroid": y, "x_width": x_width, "y_width": y_width,
        "larger_width": np.maximum(x_width, y_width), "smaller_width": np.minimum(x_width, y_width),
        "theta": theta, "background": background, "misfit": misfit, "leftover": leftover,
    })
    table.loc[fitted != 1, "amplitude":] = np.nan  # empty where the fit failed
    return table.round(DIGITS)


def fit_visit(program, observation, visit, files, progress, stop):
    """The fits of a whole visit: from the CSV if there is one, otherwise by fitting.

    files  the list from in_order()
    """
    path = csv_path(program, observation, visit)
    if path.exists():
        progress("Reading the fits", 0)
        table = pyarrow.csv.read_csv(path).to_pandas()
        if list(table["file"].unique()) == [label_of(name) for name, *_ in files]:
            return table

    # Each file can be fitted on its own, so use most of the processor's cores.
    parts = {}
    with ThreadPoolExecutor(max(1, os.cpu_count() - 2)) as pool:
        jobs = {}
        for name, start, end, _ in files:
            jobs[pool.submit(fit_file, name, start, end)] = name
        for job in as_completed(jobs):
            if stop.is_set():
                pool.shutdown(cancel_futures=True)
                raise Stopped
            parts[jobs[job]] = job.result()
            progress(f"Fitting: {len(parts)} of {len(files)} files", 100 * len(parts) / len(files))
    table = pd.concat([parts[name] for name, *_ in files], ignore_index=True)

    save_csv(table, path)
    return table


def save_csv(table, path):
    """Save a table. The file gets its real name only once it is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    pyarrow.csv.write_csv(pyarrow.Table.from_pandas(table, preserve_index=False), partial)
    partial.replace(path)
