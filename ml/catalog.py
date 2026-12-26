"""Run the network over every guide star file and write its anomaly catalog.

Run:  python ml/catalog.py            the network trained on simulated events -> WORK/site
      python ml/catalog.py labels     the one also trained on your labels     -> WORK/site_labels
then: python load_anomalies.py        for the overlay in the app

Writes anomalies.csv, plus the pictures and tables that the anomaly website reads.
"""
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from contextlib import chdir

import numpy as np
import pandas as pd
from astropy.io import fits as pyfits

from data import FITS, FRAME, IMAGES, KINDS, RULES, WORK, load_visit

SITE = WORK / "site"
warnings.filterwarnings("ignore", "All-NaN")  # a lost star has no fits to average
PER_PAGE = 24          # pictures per .bin file, as app.js expects
DAYS = np.arange(59640, 61400, 60)  # 60-day steps for the rate chart
SHOWN = [0, 1, 2, 3, 4, 5, 6]       # channels drawn on the website
DESCRIPTIONS = {
    "shaking": ("Pointing", "The star swings back and forth, then calms down.", "X or Y swings, usually near 0.57 Hz in X or 2 Hz in Y."),
    "blur": ("Shape and brightness", "The star smears out and dims for seconds, then recovers.", "Amplitude drops while the widths grow."),
    "movement": ("Pointing", "The star moves: it steps, jumps and returns, or settles into place.", "X or Y leaves its level."),
    "shape change": ("Shape and brightness", "The star’s shape or peak brightness changes suddenly and stays changed, as after a mirror tilt.", "A lasting step in amplitude or widths, with little motion."),
    "pixel flash": ("Detector", "One or a few pixels light up for a frame or so, as in a cosmic ray hit.", "A spike in the light left over after the fit."),
    "lost star": ("Pointing", "The Gaussian fit finds no star in the box.", "The fit fails."),
}


def find_all(version):
    """Run the network over every file: one row per anomaly."""
    from model import find_events, load_model, predict_file  # here, so picture() can be used without PyTorch
    model, limits, rows = load_model(version), json.loads((WORK / f"training{version}.json").read_text())["limits"], []
    paths = sorted(p for p in FITS.glob("jw*.npz") if ".tmp" not in p.name)
    for count, path in enumerate(paths, 1):
        for info, channels in load_visit(path):
            rows += [(path.stem, info["file"], *event) for event in find_events(predict_file(model, channels), limits)]
        if count % 200 == 0:
            print(count, "visits,", len(rows), "anomalies", flush=True)
    return pd.DataFrame(rows, columns=["visit", "file_name", "kind", "first", "last", "confidence"])


def measure(channels, first, last):
    """Largest changes during the event, against the level just before it (or after, at a file's start)."""
    before = channels[max(0, first - 100):max(0, first - 4)]
    calm = before if len(before) > 30 else channels[last + 4:last + 100]
    calm = calm if len(calm) > 30 else channels
    change = channels[first:last] - np.nanmedian(calm, axis=0)
    if np.isnan(change[:, 0]).all():
        return [np.nan] * 7
    x, y, amp, wide_x, wide_y, stretch, background = change[~np.isnan(change[:, 0])][:, :7].T
    biggest = lambda v: v[np.abs(v).argmax()]
    usual = np.nanmedian(calm, axis=0)
    return [abs(biggest(x)), abs(biggest(y)), biggest(amp), biggest(wide_x) / usual[3], biggest(wide_y) / usual[4],
            biggest(stretch), biggest(background)]


def picture(kind, channels, images, first, last):
    """The website's binary snapshot: 7 series around the event and the star before, during and after."""
    shortest = {"shape change": 1400, "pixel flash": 25}.get(kind, 65)  # small lasting steps need a wide view
    pad = int(max(shortest, min((last - first) / 2, 940)))
    low, high = max(0, first - pad), min(len(channels), last + pad)
    series = channels[low:high, SHOWN]
    step = int(np.ceil(len(series) / 480))
    if step > 1:  # long events: draw medians
        series = np.nanmedian(series[:len(series) // step * step].reshape(-1, step, 7), axis=1)
    lowest, highest = np.nan_to_num(np.nanmin(series, 0)), np.nan_to_num(np.nanmax(series, 0))
    scaled = (series - lowest) / np.maximum(highest - lowest, 1e-9) * 254
    scaled = np.where(np.isnan(scaled), 255, np.clip(scaled, 0, 254)).round().astype(np.uint8)

    middle = first + int(np.nan_to_num(np.abs(channels[first:last, 2] - 1), nan=0).argmax())
    spans = [(first - 20, first - 4), (middle - 1, middle + 2) if last - first > 3 else (middle, middle + 1), (last + 4, last + 20)]
    stars = [np.median(np.asarray(images[max(0, min(a, len(channels) - 1)):max(1, b)], float), axis=0) for a, b in spans]
    stars = [np.clip(s - np.median(s), 0, None) for s in stars]
    brightest = max(1.0, *(s.max() for s in stars))
    stars = np.stack([np.sqrt(s / brightest) * 255 for s in stars]).round().astype(np.uint8)
    header = np.append(np.stack([lowest, highest], 1).ravel(), brightest).astype(np.float32)
    return len(scaled), (low - first) * FRAME, (high - first) * FRAME, header.tobytes() + scaled.T.tobytes() + stars.tobytes()


def describe_visit(job):
    visit, events = job
    out, by_file = [], dict(tuple(events.groupby("file_name")))
    for info, channels in load_visit(FITS / f"{visit}.npz"):
        if info["file"] not in by_file:
            continue
        with pyfits.open(IMAGES / info["file"].replace("_cal.fits", "") / info["file"]) as f:
            for row in by_file[info["file"]].itertuples():
                day = lambda frame: info["start"] + frame / len(channels) * (info["end"] - info["start"])
                out.append((row.Index, day(row.first), day(row.last), *measure(channels, row.first, row.last),
                            *picture(row.kind, channels, f["SCI"].section, row.first, row.last)))
    return out


def describe(events):
    """Add times, sizes, pictures and context (antenna moves, filter changes) to every anomaly."""
    names = ["row", "mjd", "end_mjd", "px", "py", "pa", "wx", "wy", "e2", "bg", "N", "a", "b", "blob"]
    jobs = sorted(events.groupby("visit"), key=lambda job: -len(job[1]))
    with ProcessPoolExecutor(7) as pool:
        rows = [row for part in pool.map(describe_visit, jobs, chunksize=2) for row in part]
    events = events.join(pd.DataFrame(rows, columns=names).set_index("row")).sort_values("mjd", ignore_index=True)
    files = pd.read_pickle(RULES.with_name("files.pkl")).set_index("name")
    events = events.join(files[["program", "detector", "gs_id", "hga_strt_mjd"]], on="file_name")
    events["inst"] = events.visit.map(pd.read_pickle(RULES.with_name("visit_inst.pkl"))).fillna("unknown")
    sys.path.append(str(RULES.parent))
    from classify import exposures_context  # what the science instruments were doing at the time
    with chdir(RULES.parent):
        events["context"], moving = exposures_context(events)
    after_antenna = (events.mjd - events.hga_strt_mjd) * 86400
    events["cause"] = np.where(after_antenna.between(-4, 12), "antenna move",
                               np.where(events.context == "filter change", "filter change (" + pd.Series(moving) + ")", ""))
    events["dur"], events["key"] = (events.end_mjd - events.mjd) * 86400, events.kind.str.replace(" ", "_")
    events.insert(0, "anomaly_id", events.index + 1)
    return events


def summary(kind, g, hours, learned_from):
    """What the website shows about one kind."""
    group, short, signature = DESCRIPTIONS[kind]
    middle = lambda column: None if g[column].notna().sum() < 3 else float(g[column].median())
    typical = g.assign(d=np.log10(g.dur)).loc[:, ["d", "px", "py", "pa"]]
    distance = ((typical - typical.median()).abs() / (typical.std() + 1e-6)).fillna(0).sum(axis=1) - g.confidence
    counts = np.histogram(g.mjd, DAYS)[0]
    return {"key": g.key.iloc[0], "name": kind.capitalize(), "group": group, "short": short, "sig": signature,
            "cause": f"Not judged by the network. {(g.cause != '').mean():.0%} began near an antenna move or during a filter change.",
            "conf": f"Median score {g.confidence.median():.2f} out of 1. Learned from {learned_from}.",
            "n": len(g), "visits": g.visit.nunique(), "programs": g.program.nunique(), "example": int(distance.to_numpy().argmin()),
            "filt": float((g.context == "filter change").mean()), "during": float((g.context == "during exposure").mean()),
            "stats": {"dur": middle("dur"), "p10": float(g.dur.quantile(0.1)), "p90": float(g.dur.quantile(0.9)),
                      **{c: middle(c) for c in ("px", "py", "pa", "wx", "wy", "e2", "bg")}},
            "rate": [round(n / h, 3) if h > 10 else None for n, h in zip(counts, hours)]}


def write_site(events, site, learned_from):
    for old in [*site.glob("*.bin"), *site.glob("t_*.json")]:
        old.unlink()
    events["date"] = pd.to_datetime(events.mjd - 40587, unit="D").dt.strftime("%Y-%m-%d %H:%M:%S")
    events["cnt"], events["pix"] = 1, -1
    columns = {"id": "anomaly_id", "ctx": "context", "det": "detector", "gs": "gs_id", "file": "file_name", "conf": "confidence"}
    same = ["visit", "date", "dur", "N", "a", "b", "px", "py", "pa", "wx", "wy", "cause", "inst", "cnt", "pix"]
    files = pd.read_pickle(RULES.with_name("files.pkl"))
    hours = np.histogram(files.start, DAYS, weights=files.n * FRAME / 3600)[0]
    types = []
    for kind in (k for k in KINDS[1:] if (events.kind == k).any()):
        g = events[events.kind == kind]
        for page in range(0, len(g), PER_PAGE):
            (site / f"{g.key.iloc[0]}_{page // PER_PAGE}.bin").write_bytes(b"".join(g.blob.iloc[page:page + PER_PAGE]))
        table = g.rename(columns={old: new for new, old in columns.items()})[[*columns, *same]].round(3)
        (site / f"t_{g.key.iloc[0]}.json").write_text(json.dumps({c: json.loads(table[c].to_json(orient="values")) for c in table}))
        types.append(summary(kind, g, hours, learned_from))
    (site / "types.json").write_text(json.dumps({"types": types, "total": len(events), "visits": events.visit.nunique()}, default=int))
    totals = {"visits": files.visit.nunique(), "programs": files.program.nunique(), "hours": files.n.sum() * FRAME / 3600, "frames": files.n.sum() / 1e6}
    (site / "discoveries.json").write_text(json.dumps({"totals": totals}, default=int))
    table = events.assign(start_utc=pd.to_datetime(events.mjd - 40587, unit="D"), end_utc=pd.to_datetime(events.end_mjd - 40587, unit="D"))
    table[["anomaly_id", "kind", "confidence", "visit", "program", "file_name", "start_utc", "end_utc"]].to_csv(site / "anomalies.csv", index=False)


if __name__ == "__main__":
    version = "_labels" if "labels" in sys.argv[1:] else ""
    site = SITE.with_name(f"site{version}")
    site.mkdir(parents=True, exist_ok=True)
    events = describe(find_all(version))
    events.drop(columns="blob").to_pickle(WORK / f"catalog{version}.pkl")
    write_site(events, site, "simulated events and your hand labels" if version else "simulated events, not from hand labels")
    print(events.kind.value_counts().to_string())
