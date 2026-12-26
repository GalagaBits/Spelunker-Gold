"""The trained neural network that finds anomalies and names their kind.

It looks at the fits, not at the images. The results of a program are saved in

    spelunker_outputs/anomalies/<program>_anomalies.csv

model.pt holds what the network learned: first from simulated anomalies, then from hand labels.
model_limits.json holds how sure it must be of each kind. The network was made with the scripts
in ml/, and this file must prepare its input in exactly the same way as they do.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from spelunker_gold.downloads import OUTPUTS

HERE = Path(__file__).parent
LIMITS = json.loads((HERE / "model_limits.json").read_text())

KINDS = ["quiet", "shaking", "blur", "movement", "shape change", "pixel flash", "lost star"]
CHANNELS = 9    # numbers per frame that the network sees, see to_channels()
WINDOW = 4096   # frames the network sees at once, about 4.4 minutes
SAME_EVENT = 15  # frames, about a second. Shorter breaks don't split an anomaly in two.

# "mps" is the graphics chip of a Mac, which is much faster than the processor.
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# The columns of the results, and what is in them
COLUMNS = {"program": int, "observation": int, "visit": int, "file": str, "type": str,
           "start_mjd": float, "end_mjd": float,
           "start_frame": int, "end_frame": int, "confidence": float}


def block(inputs, outputs):
    return nn.Sequential(nn.Conv1d(inputs, outputs, 7, padding=3), nn.BatchNorm1d(outputs), nn.GELU(),
                         nn.Conv1d(outputs, outputs, 7, padding=3), nn.BatchNorm1d(outputs), nn.GELU())


class AnomalyNet(nn.Module):
    """A small 1D U-Net. It squeezes the time series to see minutes at once, then expands it
    again, so that every frame gets its own answer: a score for each kind."""

    def __init__(self, sizes=(24, 48, 72, 96, 128)):
        super().__init__()
        self.down = nn.ModuleList(block(a, b) for a, b in zip((CHANNELS + 1, *sizes), sizes))
        self.up = nn.ModuleList(block(a + b, a) for a, b in zip(sizes, sizes[1:]))
        self.answer = nn.Conv1d(sizes[0], len(KINDS), 1)

    def forward(self, x):
        levels = []
        for layer in self.down:
            x = layer(x if not levels else nn.functional.max_pool1d(x, 4))
            levels.append(x)
        for layer, level in zip(reversed(self.up), reversed(levels[:-1])):
            x = layer(torch.cat([level, nn.functional.interpolate(x, scale_factor=4)], 1))
        return self.answer(x)


def load_model():
    network = AnomalyNet()
    network.load_state_dict(torch.load(HERE / "model.pt", map_location="cpu", weights_only=True))
    return network.to(DEVICE).eval()


def to_channels(fits):
    """Turn the fits of one file into what the network sees: 9 numbers per frame."""
    x_width, y_width, theta = fits["x_width"], fits["y_width"], fits["theta"]
    cos, sin = np.cos(theta), np.sin(theta)
    # The widths along the detector's own x and y axes
    var_x = (x_width * cos) ** 2 + (y_width * sin) ** 2
    var_y = (x_width * sin) ** 2 + (y_width * cos) ** 2
    stretch = -2 * (x_width**2 - y_width**2) * sin * cos / (var_x + var_y)
    usual = fits["amplitude"].median()  # the star's usual brightness
    return np.stack([
        fits["x_centroid"], fits["y_centroid"], fits["amplitude"] / usual, np.sqrt(var_x), np.sqrt(var_y),
        stretch, fits["background"] / usual, fits["misfit"] / usual, fits["leftover"] / usual,
    ], axis=1).astype(np.float32)


def prepare(channels):
    """Express every number in units of its own noise, so that bright and faint stars look alike.

    An extra row is 1 where the fit failed. If there are too few frames, the rest is 0.
    """
    ready = np.zeros((CHANNELS + 1, WINDOW), np.float32)
    failed = np.isnan(channels[:, 0])
    if (~failed).sum() > 10:
        middle = np.nanmedian(channels, axis=0)
        noise = 1.05 * np.nanmedian(np.abs(np.diff(channels, axis=0)), axis=0)
        # arcsinh() makes very large values smaller, but keeps small ones as they are.
        scaled = np.arcsinh((channels - middle) / np.maximum(noise, 1e-5))
        ready[:-1, :len(channels)] = np.nan_to_num(scaled).T
    ready[-1, :len(channels)] = failed
    return ready


@torch.no_grad()
def predict(network, channels):
    """How likely each kind is in every frame of a file. Returns an array of kinds x frames."""
    # Look through windows that overlap by half.
    starts = range(0, max(1, len(channels) - WINDOW // 2), WINDOW // 2)
    windows = np.stack([prepare(channels[start:start + WINDOW]) for start in starts])
    answers = [network(torch.from_numpy(windows[k:k + 64]).to(DEVICE)).softmax(1).cpu().numpy()
               for k in range(0, len(windows), 64)]

    # Where two windows overlap, each counts most near its own middle.
    trust = np.minimum(np.arange(WINDOW), np.arange(WINDOW)[::-1]).astype(np.float32) + 1
    total = np.zeros((len(KINDS), len(channels)), np.float32)
    weight = np.zeros(len(channels), np.float32)
    for start, answer in zip(starts, np.concatenate(answers)):
        n = min(WINDOW, len(channels) - start)
        total[:, start:start + n] += (answer * trust)[:, :n]
        weight[start:start + n] += trust[:n]
    return total / weight


def find_events(probability):
    """Join frames into anomalies. Returns a list of (kind, first frame, end frame, confidence).

    A frame belongs to its most likely kind. An anomaly counts if the network was sure enough
    in at least one of its frames.
    """
    best, events = probability.argmax(0), []
    for k, kind in enumerate(KINDS[1:], start=1):
        # Every row of "runs" is a stretch of this kind: its first frame and its end.
        runs = np.flatnonzero(np.diff(np.r_[0, best == k, 0])).reshape(-1, 2)
        if len(runs) == 0:
            continue
        longest_break = 1 if kind == "pixel flash" else SAME_EVENT
        breaks = np.flatnonzero(runs[1:, 0] - runs[:-1, 1] > longest_break) + 1
        for group in np.split(runs, breaks):
            first, end = int(group[0, 0]), int(group[-1, 1])
            confidence = float(probability[k, first:end].max())
            if confidence >= LIMITS[kind]:
                events.append((kind, first, end, confidence))
    return sorted(events, key=lambda event: event[1])


def find_anomalies(network, program, observation, visit, fits):
    """Run the network on the fits of one visit. Returns a table with a row for every anomaly."""
    rows = []
    for label, part in fits.groupby("file", sort=False):
        part = part.reset_index(drop=True)
        if part["amplitude"].notna().any():
            channels = to_channels(part)
        else:  # the star was never there
            channels = np.full((len(part), CHANNELS), np.nan, np.float32)
        time = part["time_mjd"]
        for kind, first, end, confidence in find_events(predict(network, channels)):
            rows.append((program, observation, visit, label, kind, time[first], time[end - 1],
                         first, end - 1, round(confidence, 3)))
    return pd.DataFrame(rows, columns=list(COLUMNS)).astype(COLUMNS)


def csv_path(program, observation=None):
    """Where the results are. If only one observation was opened, they get their own file."""
    part = f"_obs{observation}" if observation else ""
    return OUTPUTS / "anomalies" / f"{program}{part}_anomalies.csv"


def read_results(program, observation=None):
    """Earlier results, or None if the model hasn't run on this program yet."""
    path = csv_path(program, observation)
    return pd.read_csv(path).astype(COLUMNS) if path.exists() else None
