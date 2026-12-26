"""Choose about 300 stretches of real data to label by hand, and draw their pictures.

Run:  python ml/choose_labels.py     then open http://127.0.0.1:8050/anomalies/?v=ml#/label

They are random picks from the test programs: what the network found, what the rules found,
and stretches where neither found anything. Stops if any labels exist, to protect them.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from astropy.io import fits as pyfits

from catalog import picture
from data import FITS, FRAME, IMAGES, RULES, WORK, load_visit, split_of

sys.path.append(str(Path(__file__).parent.parent))
from db import DATABASE_URL

PER_NETWORK_KIND, PER_RULE_TYPE, QUIET = 25, 6, 45
NOT_COMPARED = ["hot_pixel", "flicker_pixel"]  # the network wasn't taught these
COLUMNS = ["source", "found_as", "out_of", "file_name", "mjd", "end_mjd"]


def pick(found, source, count):
    """Up to `count` random events of every kind, and how many there were to pick from."""
    found = found[found.program.map(lambda p: split_of(int(p)) == "test")]
    found = found.assign(source=source, out_of=found.groupby("found_as")["mjd"].transform("size"))
    return found, found.sample(frac=1, random_state=1).groupby("found_as").head(count)[COLUMNS]


def pick_quiet(files, found, rng):
    """Random stretches, as long as typical anomalies, at least 10 s from anything found."""
    files = files[files.program.map(lambda p: split_of(int(p)) == "test") & (files.n > 2000)]
    lengths, margin, rows = (found.end_mjd - found.mjd).to_numpy(), 10 / 86400, []
    while len(rows) < QUIET:
        file = files.sample(1, weights="n", random_state=int(rng.integers(1e9))).iloc[0]
        length = min(rng.choice(lengths), 60 / 86400)
        start = rng.uniform(file.start, file.end - length)
        near = found[(found.file_name == file["name"]) & (found.mjd < start + length + margin) & (found.end_mjd > start - margin)]
        if near.empty:
            rows.append(("quiet", "nothing", None, file["name"], start, start + length))
    return pd.DataFrame(rows, columns=COLUMNS)


def draw(task):
    """A close-up and a wide view of one task, in the form app.js draws."""
    visit = task.file_name.split("_")[0]
    info, channels = next(pair for pair in load_visit(FITS / f"{visit}.npz") if pair[0]["file"] == task.file_name)
    frame = lambda mjd: round((mjd - info["start"]) / (info["end"] - info["start"]) * len(channels))
    first = min(max(frame(task.mjd), 0), len(channels) - 1)
    last = min(max(frame(task.end_mjd), first + 1), len(channels))
    views = []
    with pyfits.open(IMAGES / task.file_name.replace("_cal.fits", "") / task.file_name) as f:
        for view in ("close", "shape change"):  # picture() gives shape changes a wide view
            n, a, b, blob = picture(view, channels, f["SCI"].section, first, last)
            values = np.frombuffer(blob[60:], np.uint8)
            views.append({"n": n, "a": a, "b": b, "d": (last - first) * FRAME,
                          "h": np.frombuffer(blob[:60], np.float32).tolist(),
                          "s": values[:7 * n].reshape(7, n).tolist(), "im": values[7 * n:].reshape(3, 64).tolist()})
    return views


if __name__ == "__main__":
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute((Path(__file__).parent.parent / "label_schema.sql").read_text())
        if conn.execute("SELECT count(*) FROM label").fetchone()[0]:
            sys.exit("You already have labels, so nothing was changed.")

        network = pd.read_pickle(WORK / "catalog.pkl").rename(columns={"kind": "found_as"})
        rules = pd.read_pickle(RULES).rename(columns={"type": "found_as", "name": "file_name"})
        rules = rules.assign(end_mjd=rules.mjd + rules.dur / 86400)
        network, network_tasks = pick(network, "network", PER_NETWORK_KIND)
        _, rule_tasks = pick(rules[~rules.found_as.isin(NOT_COMPARED)], "rules", PER_RULE_TYPE)
        everything = pd.concat([network[COLUMNS], rules[["file_name", "mjd", "end_mjd"]]])
        quiet = pick_quiet(pd.read_pickle(RULES.with_name("files.pkl")), everything, np.random.default_rng(1))
        tasks = pd.concat([network_tasks, rule_tasks, quiet]).sample(frac=1, random_state=1).reset_index(drop=True)

        pictures = {number: draw(task) for number, task in enumerate(tasks.itertuples(), 1)}
        (WORK / "site" / "labels.json").write_text(json.dumps(pictures))
        conn.execute("DELETE FROM label_task")
        utc = lambda mjd: pd.to_datetime(mjd - 40587, unit="D").round("us").to_pydatetime()
        with conn.cursor() as cursor:
            cursor.executemany("INSERT INTO label_task VALUES (%s, %s, %s, %s, %s, %s, %s)", [
                (number, t.source, t.found_as, None if pd.isna(t.out_of) else int(t.out_of), t.file_name, utc(t.mjd), utc(t.end_mjd))
                for number, t in enumerate(tasks.itertuples(), 1)])
    print(tasks.groupby(["source", "found_as"]).size().to_string(), "\n", len(tasks), "tasks")
