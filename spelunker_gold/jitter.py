"""Measures how much the guide star shakes, and finds when it shakes too much.

This works the same as in Spelunker Silver:

    jitter   the scatter of the star's position over 16 frames, about one second:
             square root of (variance of x + variance of y)
    sigmas   how unusual that is for its file: (jitter - normal) / spread
    alarm    a peak in the jitter that is higher than the chosen number of sigmas

@njit translates a function into machine code, because these loops visit every frame.
"""
import numpy as np
from numba import njit

FRAMES_BEFORE = 8    # the 16 frames are: 8 before, the frame itself, and 7 after
FRAMES_AFTER = 7
PEAK_DISTANCE = 5.0  # seconds. Only the highest peak within this distance counts.


@njit(cache=True, nogil=True)
def variance(values, first, end):
    """The variance of values[first:end], without the missing ones."""
    count, total = 0, 0.0
    for i in range(first, end):
        if not np.isnan(values[i]):
            count += 1
            total += values[i]
    if count < 2:
        return np.nan
    mean, squares = total / count, 0.0
    for i in range(first, end):
        if not np.isnan(values[i]):
            squares += (values[i] - mean) ** 2
    return squares / (count - 1)


@njit(cache=True, nogil=True)
def scatter(x, y):
    """The jitter in every frame of one file."""
    jitter = np.empty(len(x))
    for i in range(len(x)):
        first, end = max(i - FRAMES_BEFORE, 0), min(i + FRAMES_AFTER + 1, len(x))
        jitter[i] = np.sqrt(variance(x, first, end) + variance(y, first, end))
    return jitter


@njit(cache=True, nogil=True)
def find_peaks(time, jitter):
    """True for every frame that has the most jitter within PEAK_DISTANCE."""
    peaks = np.zeros(len(time), np.bool_)
    for frame in range(len(time)):
        if np.isnan(jitter[frame]):
            continue
        highest = True
        i = frame - 1
        while highest and i >= 0 and time[frame] - time[i] <= PEAK_DISTANCE:
            highest = not jitter[i] >= jitter[frame]  # if two are equal, the first one counts
            i -= 1
        i = frame + 1
        while highest and i < len(time) and time[i] - time[frame] <= PEAK_DISTANCE:
            highest = not jitter[i] > jitter[frame]
            i += 1
        peaks[frame] = highest
    return peaks


def measure(time, x, y, files):
    """Measure a whole visit.

    time     in seconds
    files    where each file begins and ends, as a list of (first frame, end frame)
    returns  jitter, sigmas and peaks: three arrays with a value for every frame
    """
    jitter, sigmas = np.full(len(time), np.nan), np.full(len(time), np.nan)
    for first, end in files:
        part = scatter(x[first:end], y[first:end])
        jitter[first:end] = part
        if np.isfinite(part).any():
            normal = np.nanmedian(part)
            # For ordinary noise, this times 1.4826 is the standard deviation.
            spread = 1.4826 * np.nanmedian(np.abs(part - normal))
            if spread > 0:
                sigmas[first:end] = (part - normal) / spread
    return jitter, sigmas, find_peaks(time, jitter)
