"""Everything about one visit: its images, its fits and its jitter.

All times in the app are Modified Julian Dates (MJD, in UTC): the number of days since
17 November 1858. So a difference between two times is in days, and SECOND is one second.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from astropy.io import fits

from spelunker_gold import jitter
from spelunker_gold.downloads import download, path_of, visit_name
from spelunker_gold.fitting import fit_visit, in_order

SECOND = 1 / 86400    # one second, in days
FRAME = 0.064 * SECOND  # the time between two frames, in days


@dataclass
class Visit:
    program: int
    observation: int
    number: int
    files: list            # (name, start, end, guide star) of every file
    table: pd.DataFrame    # the fits, one row per frame. See fitting.py for the columns.
    images: np.ndarray     # frames x 8 x 8 pixels
    time: np.ndarray       # the MJD of every frame
    file_number: np.ndarray  # which file every frame is in: 0, 1, 2...
    first_frames: np.ndarray  # the first frame of every file
    series: dict           # everything that can be plotted: name -> one value per frame
    sigmas: np.ndarray     # how unusual the jitter is
    peaks: np.ndarray      # True where the jitter has a peak

    @property
    def name(self):
        return visit_name(self.program, self.observation, self.number)

    def alarms(self, threshold):
        """The frames with a jitter alarm."""
        # A comparison with a missing value is always False, so those frames give no alarm.
        return np.flatnonzero(self.peaks & (self.sigmas > threshold))

    def frame_at(self, time):
        """The number of the frame that is closest to a time."""
        after = int(np.clip(np.searchsorted(self.time, time), 1, len(self.time) - 1))
        return after - 1 if time - self.time[after - 1] < self.time[after] - time else after


def larger_angle(theta, x_width, y_width):
    """The angle of the larger width, from -90 to 90 degrees, in radians.

    The fit's theta is the angle of the X width. So where Y is larger, turn it by a quarter circle.
    """
    turned = np.where(theta > 0, theta - np.pi / 2, theta + np.pi / 2)
    return np.where(y_width > x_width, turned, theta)


def load_visit(program, observation, number, names, token, progress, stop):
    """Download, fit and measure one visit.

    names     a table with the visit's files, from downloads.list_files()
    progress  a function that shows a message and a percentage
    stop      an Event that is set when the user presses Cancel
    """
    download(names, token, progress, stop)
    files = in_order(names["name"])
    if not files:
        raise ValueError("The files of this visit hold no usable frames.")
    table = fit_visit(program, observation, number, files, progress, stop)

    progress("Reading the images", 0)
    images = []
    for name, *_ in files:
        with fits.open(path_of(name), memmap=False) as file:
            images.append(file["SCI"].data.astype(np.float32))
    images = np.concatenate(images)

    time = table["time_mjd"].to_numpy(float)
    # factorize() gives every file label a number, in the order in which they appear.
    file_number = pd.factorize(table["file"])[0].astype(np.int32)
    first_frames = np.flatnonzero(np.diff(file_number, prepend=-1))
    ends = [*first_frames[1:], len(table)]

    fitted = ["amplitude", "x_centroid", "y_centroid", "x_width", "y_width",
              "larger_width", "smaller_width", "background"]
    series = {name: table[name].to_numpy(float) for name in fitted}
    series["theta"] = larger_angle(table["theta"].to_numpy(float), series["x_width"], series["y_width"])
    series["flux"] = np.nansum(images, axis=(1, 2), dtype=float)
    series["jitter"], sigmas, peaks = jitter.measure(
        (time - time[0]) / SECOND, series["x_centroid"], series["y_centroid"], list(zip(first_frames, ends)))

    return Visit(program, observation, number, files, table, images, time, file_number,
                 first_frames, series, sigmas, peaks)
