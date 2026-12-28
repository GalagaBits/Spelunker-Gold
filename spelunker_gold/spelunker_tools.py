"""Uses the original Spelunker's own functions, on the files that the app downloaded.

These functions are slow to start, so the window always runs them in the background,
one at a time.
"""
import matplotlib

matplotlib.use("Agg")  # Spelunker draws in memory. The window shows the result.

import matplotlib.pyplot as plt
from astropy.table import Table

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


# ---------- File menu ----------

def save_text(spk):
    """Spelunker's own text file with the time and flux. It goes into spelunker_outputs/."""
    spk.save()
