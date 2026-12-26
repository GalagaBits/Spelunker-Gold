"""The neural network: a small 1D U-Net that names the kind of anomaly in every frame.

It squeezes the time series to see minutes of context, then expands it back so each of the
4,096 frames gets its own answer: one probability per kind, "quiet" included.
"""
import numpy as np
import torch
from torch import nn

from data import CHANNELS, FRAME, KINDS, WINDOW, WORK, prepare

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def block(inputs, outputs):
    return nn.Sequential(nn.Conv1d(inputs, outputs, 7, padding=3), nn.BatchNorm1d(outputs), nn.GELU(),
                         nn.Conv1d(outputs, outputs, 7, padding=3), nn.BatchNorm1d(outputs), nn.GELU())


class AnomalyNet(nn.Module):
    def __init__(self, sizes=(24, 48, 72, 96, 128)):
        super().__init__()
        self.down = nn.ModuleList(block(a, b) for a, b in zip((len(CHANNELS) + 1, *sizes), sizes))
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


def load_model(version=""):
    """The network trained on simulated events, or with version="_labels" also on your labels."""
    model = AnomalyNet()
    model.load_state_dict(torch.load(WORK / f"model{version}.pt", map_location="cpu"))
    return model.to(DEVICE).eval()


@torch.no_grad()
def predict(model, inputs, batch=64):
    """Probabilities (windows, kinds, frames) for network inputs (windows, channels, frames)."""
    parts = [model(torch.from_numpy(np.asarray(inputs[k:k + batch], np.float32)).to(DEVICE)).softmax(1).cpu()
             for k in range(0, len(inputs), batch)]
    return torch.cat(parts).numpy()


def predict_file(model, channels):
    """Probabilities (kinds, frames) for a whole file, from half-overlapping windows. Where two
    windows overlap, each counts most near its own middle."""
    starts = range(0, max(1, len(channels) - WINDOW // 2), WINDOW // 2)
    answers = predict(model, np.stack([prepare(channels[s:s + WINDOW]) for s in starts]))
    total, weight = np.zeros((len(KINDS), len(channels)), np.float32), np.zeros(len(channels), np.float32)
    trust = np.minimum(np.arange(WINDOW), np.arange(WINDOW)[::-1]).astype(np.float32) + 1
    for start, answer in zip(starts, answers):
        n = min(WINDOW, len(channels) - start)
        total[:, start:start + n] += (answer * trust)[:, :n]
        weight[start:start + n] += trust[:n]
    return total / weight


def find_events(probability, limits):
    """Turn per-frame probabilities into events: (kind, first frame, end frame, confidence).

    Frames belong to their most likely kind. Stretches of one kind less than a second apart are
    one event, and an event counts if its highest probability reaches the limit for its kind."""
    best, events = probability.argmax(0), []
    for k, kind in enumerate(KINDS[1:], start=1):
        edges = np.flatnonzero(np.diff(np.r_[0, best == k, 0])).reshape(-1, 2)
        gap = 1 if kind == "pixel flash" else int(1 / FRAME)
        for run in np.split(edges, np.flatnonzero(edges[1:, 0] - edges[:-1, 1] > gap) + 1) if len(edges) else []:
            start, end = run[0, 0], run[-1, 1]
            confidence = float(probability[k, start:end].max())
            if confidence >= limits[kind]:
                events.append((kind, int(start), int(end), confidence))
    return sorted(events, key=lambda e: e[1])
