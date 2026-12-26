"""Uses the original Spelunker's own functions, on the files that the app downloaded.

These functions are slow to start, so the window always runs them in the background,
one at a time.
"""
import matplotlib

matplotlib.use("Agg")  # Spelunker draws in memory. The window shows the result.

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

from spelunker_gold.visit import SECOND

CLOSE = 0.01 * SECOND  # two times that differ less than this belong to the same frame

# Spelunker's name for every column -> ours
FIT_COLUMNS = {"amplitude": "amplitude", "x_mean": "x_centroid", "y_mean": "y_centroid", "x_stddev": "x_width",
               "y_stddev": "y_width", "theta": "theta", "offset": "background"}


def open_visit(visit, token=None):
    """Give a visit to Spelunker. This also looks up every guide star in a catalog."""
    import spelunker

    spk = spelunker.load(token=token)
    # Not download(), because the files are already here.
    spk.readfile(visit.program, obs_num=visit.observation, visit=visit.number)
    return spk


def to_our_frames(visit, spk, values):
    """Put Spelunker's values in our order. Spelunker leaves some frames out, so those become NaN."""
    ours = np.full(len(visit.time), np.nan)
    time = np.asarray(spk.fg_time, float)
    nearest = np.clip(np.searchsorted(visit.time, time - CLOSE), 0, len(ours) - 1)
    same = np.abs(visit.time[nearest] - time) < CLOSE
    ours[nearest[same]] = np.asarray(values, float)[same]
    return ours


def first_frame(visit, spk, frame):
    """Our frame number -> Spelunker's."""
    time = np.asarray(spk.fg_time, float)
    return int(np.searchsorted(time, visit.time[frame] - CLOSE))


# ---------- Fit menu: these return new series to plot ----------

def quick_fit(visit, spk):
    table = spk.quick_fit()
    names = {"amplitude": "Quick amplitude", "x_mean": "Quick X", "y_mean": "Quick Y",
             "x_stddev": "Quick X width", "y_stddev": "Quick Y width"}
    return {ours: to_our_frames(visit, spk, table[theirs]) for theirs, ours in names.items()}


def optimized_flux(visit, spk, pixels, smallest, largest, bin_size):
    """Add up only the pixels that give the steadiest flux. If pixels isn't 0, use that many."""
    if pixels:
        frame = np.nanmedian(np.asarray(spk.fg_array), axis=0)
        spk.optimize_photometry(mask=spk.get_mask(frame, pixels))
    else:
        spk.optimize_photometry(min_pixel=smallest, max_pixel=largest, n_bin=bin_size)
    used = int(spk.photometry_mask.sum())
    return {f"Flux, best {used} pixels": to_our_frames(visit, spk, spk.fg_flux)}


def normalized_flux(visit, spk):
    """The flux of every file divided by its own median, so that files can be compared."""
    images, flux = spk.normalization_flux_preprocessing()
    time = np.concatenate([np.linspace(file.meta.guidestar.data_start, file.meta.guidestar.data_end,
                                       file.data.shape[0]) for file in spk.fg_datamodel])
    images, time, flux = spk.negative_flux_preprocessing(images, time, flux)
    images, time, flux = spk.time_sort_preprocessing(images, time, flux)
    ours = np.full(len(visit.time), np.nan)
    nearest = np.clip(np.searchsorted(visit.time, time - CLOSE), 0, len(ours) - 1)
    same = np.abs(visit.time[nearest] - time) < CLOSE
    ours[nearest[same]] = flux[same]
    return {"Normalized flux": ours}


# ---------- Plot menu: these return a Matplotlib figure ----------

def new_figure():
    """Spelunker draws on the current figure, so start with an empty one."""
    plt.close("all")
    return plt.figure(figsize=(10, 6))


def binned_flux(spk, bin_size):
    new_figure()
    spk.timeseries_binned_plot(n_bins=bin_size)
    return plt.gcf()  # "get current figure"


def periodogram(visit, spk):
    """Look for vibrations that repeat, in our fits."""
    new_figure()
    table = Table({theirs: visit.table[ours].to_numpy(float) for theirs, ours in FIT_COLUMNS.items()})
    spk.periodogram(table=table, time=visit.table["time_mjd"].to_numpy())
    return plt.gcf()


def sky_map(spk):
    new_figure()
    spk.guidestar_plot()
    return plt.gcf()


def changes(spk, what):
    """When the guide star or the file changed. what: "GUIDESTAR" or "FILENAME"."""
    new_figure()
    spk.mnemonics_local(what)
    return plt.gcf()


# ---------- Info menu: these return a table ----------

def guide_stars(spk):
    return spk.object_properties


def file_table(spk):
    keep = [name for name in spk.fg_table.colnames if name not in ("object_fg", "reformed_directory", "sliced_directory")]
    return spk.fg_table[keep].to_pandas()


# ---------- Export menu ----------

def star_animation(visit, spk, frame, count, interval, path):
    plt.close("all")
    start = first_frame(visit, spk, frame)
    spk.timelapse_animation(start=start, stop=start + count, interval=interval, filename=path)


def star_and_flux_animation(visit, spk, frame, count, interval, path):
    plt.close("all")
    start = first_frame(visit, spk, frame)
    spk.flux_spatial_timelapse_animation(start=start, stop=start + count, interval=interval, filename=path)


def save_text(spk):
    """Spelunker's own text file with the time and flux. It goes into spelunker_outputs/."""
    spk.save()
