"""Read guide star fits and turn them into the numbers the neural network sees."""
import json
from pathlib import Path

import numpy as np

FITS = Path("/Volumes/GalagaResearch/Developer/spelunker_gold_anomalies/fits")
IMAGES = Path("/Volumes/GalagaResearch/Developer/spleunker_sort_ML/gsml/data/raw"
              "/spelunker_outputs/mastDownload/JWST")
WORK = Path("/Volumes/GalagaResearch/Developer/spelunker_gold_ml")  # training data, model, results
RULES = FITS.parent / "catalog.pkl"  # the rule-based catalog

KINDS = ["quiet", "shaking", "blur", "movement", "shape change", "pixel flash", "lost star"]
CHANNELS = ["x", "y", "amplitude", "width x", "width y", "stretch", "background", "misfit", "leftover"]
FRAME = 0.064   # seconds per frame
WINDOW = 4096   # frames the network sees at once, about 4.4 minutes


def split_of(program):
    """70% of programs train the network, 15% tune it, 15% test it. HAT-P-14 b is a test case."""
    if program == 1442:
        return "test"
    return np.random.default_rng(program).choice(["train", "tune", "test"], p=[0.7, 0.15, 0.15])


def to_channels(amp, x, y, sx, sy, theta, background, misfit, leftover, ok):
    """Stack one file's fits as (frames, 9). Widths are along the detector's x and y axes,
    and brightness values are divided by the star's usual amplitude. Failed fits are NaN."""
    cos, sin = np.cos(theta), np.sin(theta)
    var_x, var_y = (sx * cos) ** 2 + (sy * sin) ** 2, (sx * sin) ** 2 + (sy * cos) ** 2
    stretch = -2 * (sx**2 - sy**2) * sin * cos / (var_x + var_y)
    usual = np.median(amp[ok]) if ok.any() else 1.0
    table = np.stack([x, y, amp / usual, np.sqrt(var_x), np.sqrt(var_y), stretch,
                      background / usual, misfit / usual, leftover / usual], axis=1)
    table[~ok] = np.nan
    return table.astype(np.float32)


def load_visit(path):
    """Yield (file info, channels) for each file of a visit, skipping duplicate downloads."""
    with np.load(path) as z:
        info = [i for i in json.loads(str(z["info"])) if i.get("n")]
        a = {name: z[name] for name in z.files if name != "info"}
    table = [a["amp"].astype(float), a["x"] * 2e-4 - 1, a["y"] * 2e-4 - 1, a["sx"] * 1e-4, a["sy"] * 1e-4,
             a["theta"] * 1e-4 - 1.6, a["offset"].astype(float), a["rms"].astype(float), a["left"].astype(float)]
    first = np.cumsum([0] + [i["n"] for i in info])
    last_end = 0.0
    for k in sorted(range(len(info)), key=lambda k: info[k]["start"]):
        if info[k]["start"] < last_end - 1e-6 or not info[k]["end"] > info[k]["start"]:
            continue
        last_end = info[k]["end"]
        part = slice(first[k], first[k + 1])
        yield info[k], to_channels(*[column[part] for column in table], a["ok"][part])


def prepare(channels):
    """Network input (10, WINDOW): each channel in units of its own noise, compressed so huge
    values stay readable, plus a channel that is 1 where the fit failed. Short data is padded."""
    out = np.zeros((len(CHANNELS) + 1, WINDOW), np.float32)
    failed = np.isnan(channels[:, 0])
    if (~failed).sum() > 10:
        middle = np.nanmedian(channels, axis=0)
        noise = 1.05 * np.nanmedian(np.abs(np.diff(channels, axis=0)), axis=0)  # 1.4826 / sqrt(2)
        scaled = np.arcsinh((channels - middle) / np.maximum(noise, 1e-5))
        out[:-1, :len(channels)] = np.nan_to_num(scaled).T
    out[-1, :len(channels)] = failed
    return out
