"""Make training data: add fake anomalies to real, quiet guide star images, then refit them.

A fake event changes the fitted star (position, width, brightness). The change is drawn into the
real 8x8 images, so noise, bad pixels and pixel effects stay real, and every frame is fitted again.

Run:  python ml/simulate.py
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from astropy.io import fits as pyfits

import gaussfit
from data import FITS, FRAME, IMAGES, KINDS, RULES, WINDOW, WORK, load_visit, prepare, split_of, to_channels

AMP, X, Y, SX, SY, THETA, BACKGROUND = range(7)
ROW, COL = np.mgrid[:8, :8].reshape(2, 1, 64)
WINDOWS_PER_VISIT = {"train": 24, "tune": 8, "test": 8}


def star(p):
    """Images (frames, 64) of the fitted star with parameters p (frames, 7)."""
    dx, dy = COL - p[:, [X]], ROW - p[:, [Y]]
    cos, sin = np.cos(p[:, [THETA]]), np.sin(p[:, [THETA]])
    u, v = (cos * dx - sin * dy) / p[:, [SX]], (sin * dx + cos * dy) / p[:, [SY]]
    return p[:, [AMP]] * np.exp(-0.5 * (u**2 + v**2)) + p[:, [BACKGROUND]]


def log_uniform(rng, low, high):
    return np.exp(rng.uniform(np.log(low), np.log(high)))


# Each event changes the star's parameters p in place, starting at frame `start`.
# It returns the frame where the event ends and its size.

def shaking(p, start, rng):
    """One or more kicks, each a swing that dies away."""
    size, t = log_uniform(rng, 0.01, 1), np.arange(len(p) - start) * FRAME
    axis = rng.choice(["x", "y", "both"], p=[0.7, 0.15, 0.15])
    kicks = np.cumsum(np.r_[0, rng.uniform(2, 15, rng.integers(0, 6))])
    envelope = np.zeros(len(t))
    for axis_index, name, low, high in ((X, "x", 0.45, 0.75), (Y, "y", 1.6, 2.6)):
        frequency, fade = rng.uniform(low, high), rng.uniform(3, 9)
        for kick in kicks:
            since = np.maximum(t - kick, 0)
            swing = size * rng.uniform(0.4, 1) * np.exp(-since / fade) * (t >= kick)
            if axis in (name, "both"):
                p[start:, axis_index] += swing * np.sin(2 * np.pi * frequency * since)
                envelope = np.maximum(envelope, swing)
    visible = np.flatnonzero(envelope > max(0.006, 0.1 * size))
    return start + (visible[-1] if len(visible) else 0) + 1, size


def movement(p, start, rng):
    """The star moves, and either stays, comes back, or settles into place."""
    size, angle = log_uniform(rng, 0.01, 1.5), rng.uniform(0, 2 * np.pi)
    t = np.arange(len(p) - start) * FRAME
    ramp = np.clip(t / rng.uniform(0.06, 1), 0, 1)
    style = "settle" if start == 0 else rng.choice(["stay", "return"], p=[0.6, 0.4])
    if style == "stay":
        path, length = ramp, 1.0
    elif style == "return":
        length = log_uniform(rng, 1.5, 60)
        path = ramp * (t < length)
    else:
        fade = rng.uniform(1, 10)  # at the start of a file the star glides into place
        path, length = np.exp(-t / fade), 2 * fade
    p[start:, X] += size * np.cos(angle) * path
    p[start:, Y] += size * np.sin(angle) * path
    return start + int(length / FRAME) + 1, size


def blur(p, start, rng):
    """The star smears out and dims, then recovers. Often there are two humps."""
    t, envelope = np.arange(len(p) - start) * FRAME, 0
    length = log_uniform(rng, 3, 35)
    for hump in [0] + [rng.uniform(0.2, 0.8) * length] * rng.integers(0, 2):
        since, hold, fade = t - hump, rng.uniform(0, 0.6) * length, rng.uniform(0.5, 5)
        shape = np.clip(since / rng.uniform(0.2, 1.5), 0, 1) * np.exp(-np.maximum(since - hold, 0) / fade)
        envelope = np.maximum(envelope, rng.uniform(0.5, 1) * shape)
    spread, lost = log_uniform(rng, 0.05, 2) * envelope, rng.uniform(0, 0.7) * envelope
    dimming = 1 - (1 - lost) / (1 + spread) ** 2
    p[start:, BACKGROUND] += 0.03 * rng.uniform() * p[start:, AMP] * envelope
    p[start:, AMP] *= 1 - dimming
    p[start:, SX] *= 1 + spread * rng.uniform(0.6, 1.2)
    p[start:, SY] *= 1 + spread * rng.uniform(0.6, 1.2)
    wander = np.cumsum(rng.normal(size=(len(t), 2)), axis=0) * rng.uniform(0, 0.03)
    p[start:, [X, Y]] += np.clip(wander, -0.5, 0.5) * envelope[:, None]
    return start + np.flatnonzero(dimming > 0.1 * dimming.max())[-1] + 1, dimming.max()


def shape_change(p, start, rng):
    """A mirror tilt: the star's shape changes suddenly and stays changed."""
    size, sign = log_uniform(rng, 0.002, 0.15), rng.choice([-1, 1])
    p[start:, AMP] *= 1 + sign * size
    p[start:, SX] *= 1 - sign * size * rng.uniform(-0.3, 1)
    p[start:, SY] *= 1 - sign * size * rng.uniform(-0.3, 1)
    p[start:, THETA] += size * rng.uniform(-1, 1)
    p[start:, [X, Y]] += size * rng.uniform(-0.1, 0.1, 2)
    return start + int(2 / FRAME), size


def lost_star(p, start, rng):
    """The star fades or slides out of the box. It may come back."""
    length = log_uniform(rng, 0.5, 200) / FRAME
    end = min(len(p), start + int(length) + 1)
    ramp = np.clip(np.arange(end - start) * FRAME / rng.uniform(0.06, 1), 0, 1)
    if rng.random() < 0.5:
        p[start:end, AMP] *= 1 - ramp
    else:
        p[start:end, rng.choice([X, Y])] += rng.choice([-12, 12]) * ramp
    return end, 1.0


EVENTS = {"shaking": shaking, "blur": blur, "movement": movement, "shape change": shape_change, "lost star": lost_star}


def add_flash(images, start, noise, rng):
    """A cosmic ray: one to four touching pixels light up for a frame. Changes images in place."""
    size, (row, col) = log_uniform(rng, 8, 1000), rng.integers(0, 8, 2)
    for _ in range(rng.integers(1, 5)):
        images[start, 8 * row + col] += size * noise * rng.uniform(0.3, 1)
        row, col = np.clip([row + rng.integers(-1, 2), col + rng.integers(-1, 2)], 0, 7)
    return start + 1, size


def simulate(images, good, fit, rng):
    """Add 0 to 3 events. Returns (images, label per frame, list of (kind, start, end, size))."""
    new, label, events = fit[:, :7].copy(), np.zeros(len(fit), np.uint8), []
    old_star, kinds = star(fit), rng.choice(KINDS[1:], rng.choice(4, p=[0.1, 0.45, 0.3, 0.15]))
    for kind in (k for k in kinds if k != "pixel flash"):
        edge = 150 if kind == "shape change" else 0  # a lasting change needs data on both sides
        start = rng.integers(edge, len(fit) - max(edge, 16))
        if not edge and rng.random() < 0.2:  # settling and end jumps happen at a file's edges
            start = rng.choice([0, len(fit) - rng.integers(4, 50)])
        trial = new.copy()
        end, size = EVENTS[kind](trial, start, rng)
        if all(end + 32 < e[1] or start > e[2] + 32 for e in events):  # one event must not hide another
            new = trial
            events.append((kind, start, min(end, len(fit)), size))
    new_star = star(new)
    # Photon noise grows with the square root of brightness, so the leftover noise is rescaled too.
    ratio = np.sqrt(np.clip(new_star / np.where(old_star > 0, old_star, np.inf), 0.01, 100))
    changed = (new != fit[:, :7]).any(1)
    images = np.where(changed[:, None], new_star + (images - old_star) * ratio, images)
    for _ in range(sum(kinds == "pixel flash") * rng.integers(1, 4)):
        start = rng.integers(0, len(fit))
        end, size = add_flash(images, start, np.median(fit[:, 7]), rng)
        events.append(("pixel flash", start, end, size))
        changed[start] = True
    for kind, start, end, _ in sorted(events, key=lambda e: e[1] - e[2]):  # short events go on top
        label[start:end] = KINDS.index(kind)
    return images, label, events, changed


def quiet_windows(info, busy, rng):
    """Random stretches of a file in which the rule-based search found nothing at all."""
    is_busy = np.zeros(info["n"], bool)
    for start, end in busy:
        is_busy[max(0, int((start - 5) / FRAME)):int((end + 25) / FRAME)] = True
    edges = np.flatnonzero(np.diff(np.r_[1, is_busy, 1]))
    for start, end in edges.reshape(-1, 2):
        for first in range(start, end - 1023, WINDOW):
            length = WINDOW if rng.random() < 0.7 else rng.integers(1024, WINDOW)
            yield first, min(end, first + length)


def one_visit(job):
    """Simulated windows from one visit: network inputs, labels and event lists."""
    visit, busy, seed = job
    rng, out, split = np.random.default_rng(seed), [], split_of(int(visit[2:7]))
    files = [(info, w) for info, _ in load_visit(FITS / f"{visit}.npz")
             for w in quiet_windows(info, busy.get(info["file"], []), rng)]
    for k in rng.permutation(len(files))[:WINDOWS_PER_VISIT[split]]:
        info, (first, last) = files[k]
        with pyfits.open(IMAGES / info["file"].replace("_cal.fits", "") / info["file"]) as f:
            images, quality = np.asarray(f["SCI"].section[first:last], np.float32), f["DQ"].data
        good = (quality if quality.ndim == 2 else np.bitwise_or.reduce(quality, 0)) == 0
        for row, col, *_ in info.get("hot", []):
            good[row, col] = False
        fit = gaussfit.fit_cube(images, good)
        if not (fit[:, 8] == 1).all():
            continue
        fake, label, events, changed = simulate(images.reshape(-1, 64).astype(float), good, fit, rng)
        fake = fake.reshape(-1, 8, 8).astype(np.float32)
        refit = gaussfit.fit_cube(fake, good) if changed.any() else fit
        leftover = gaussfit.leftovers(fake, good, refit)[1]
        channels = to_channels(*refit[:, :8].T, leftover, refit[:, 8] == 1)
        full = np.zeros(WINDOW, np.uint8)
        full[:len(label)] = label
        out.append((visit, len(label), prepare(channels).astype(np.float16), full, events,
                    channels if split == "test" else None))
    return out


def main():
    rules, hits = pd.read_pickle(RULES), pd.read_pickle(RULES.with_name("hit.pkl"))
    files = pd.read_pickle(RULES.with_name("files.pkl"))
    begins = {(v, f): (name, (start - t0) * 86400) for v, f, name, start, t0 in
              zip(files.visit, files.file, files.name, files.start, files.t0_mjd)}
    busy = {}
    rules = rules[rules.type != "hot_pixel"]
    for visit, file, on, off in [*zip(rules.visit, rules.file, rules.on, rules.off), *zip(hits.visit, hits.file, hits.t, hits.t)]:
        name, start = begins[visit, file]
        busy.setdefault(visit, {}).setdefault(name, []).append((on - start, off - start))
    jobs = [(visit, busy.get(visit, {}), k) for k, visit in enumerate(sorted(files.visit.unique()))]
    with ProcessPoolExecutor(7) as pool:
        rows = [row for part in pool.map(one_visit, jobs, chunksize=4) for row in part]
    WORK.mkdir(exist_ok=True)
    splits = np.array([split_of(int(row[0][2:7])) for row in rows])
    for name in ("train", "tune", "test"):
        part = [rows[k] for k in np.flatnonzero(splits == name)]
        np.savez(WORK / f"{name}.npz", visit=[r[0] for r in part], length=[r[1] for r in part],
                 inputs=np.stack([r[2] for r in part]), labels=np.stack([r[3] for r in part]))
        pd.to_pickle([(r[4], r[5]) for r in part], WORK / f"{name}_events.pkl")
        print(name, len(part), "windows", pd.Series([e[0] for r in part for e in r[4]]).value_counts().to_dict())


if __name__ == "__main__":
    main()
