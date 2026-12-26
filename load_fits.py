"""Load the Gaussian fits of every guide star visit (made by fit_all.py) into PostgreSQL.

    docker compose up -d        # with the external drive connected
    python load_fits.py         # add every program that is not loaded yet
    python load_fits.py --pid 1080

A program that already has fits in the database is left alone. The 1-sigma errors are
computed here the way Spelunker does it: the square root of the diagonal of
s² (JᵀJ)⁻¹, where J is the fit's derivative and s² the mean squared residual.
"""

import argparse
import json
import os
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")  # one thread per worker process
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import psycopg

from db import DATABASE_URL

HERE = Path(__file__).parent
FITS = Path("/Volumes/GalagaResearch/Developer/spelunker_gold_anomalies/fits")
GSML = Path("/Volumes/GalagaResearch/Developer/spleunker_sort_ML/gsml/data")
RAW = GSML / "raw/spelunker_outputs/mastDownload/JWST"

PARAMETERS = ["amplitude", "x_centroid", "y_centroid", "x_stddev", "y_stddev", "theta", "background"]
COLUMNS = PARAMETERS + [f"{name}_err" for name in PARAMETERS]
ROWS, COLS = [a.ravel().astype(np.float64) for a in np.mgrid[:8, :8]]


def fit_errors(p, rms, good):
    """1-sigma errors, shape (n, 7), of fits p (n, 7) given their residual rms and good pixels."""
    rows, cols = ROWS[good.ravel()], COLS[good.ravel()]
    out = np.full(p.shape, np.nan)
    for s in range(0, len(p), 4096):
        A, x, y, sx, sy, th = (p[s:s + 4096, k, None] for k in range(6))
        ct, st = np.cos(th), np.sin(th)
        u, v = ct * (cols - x) - st * (rows - y), st * (cols - x) + ct * (rows - y)
        e = np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))
        J = np.stack([e, A * e * (u * ct / sx**2 + v * st / sy**2), A * e * (v * ct / sy**2 - u * st / sx**2),
                      A * e * u**2 / sx**3, A * e * v**2 / sy**3, A * e * u * v * (1 / sx**2 - 1 / sy**2),
                      np.ones_like(e)], axis=1)
        # Scale each parameter to size 1 first, so the inverse is accurate.
        size = np.sqrt((J**2).sum(2))
        size[~(size > 0)] = np.nan
        J = J / size[:, :, None]
        M = J @ J.transpose(0, 2, 1)
        fine = np.isfinite(M).all((1, 2))
        M[~fine] = np.eye(7)
        # A round star has no defined angle: that makes M singular, so its errors are unknown.
        fine &= np.linalg.eigvalsh(M)[:, 0] > 1e-12
        M[~fine] = np.eye(7)
        variance = np.diagonal(np.linalg.inv(M), axis1=1, axis2=2)
        out[s:s + 4096] = np.where(fine[:, None], rms[s:s + 4096, None] * np.sqrt(variance) / size, np.nan)
    return out


def visit_files(visit):
    """(file info, per-frame array of shape (n, 14)) for each file of a visit, in time order."""
    from astropy.io import fits as pyfits

    with np.load(FITS / f"{visit}.npz") as z:
        info = [i for i in json.loads(str(z["info"])) if i.get("n")]
        p = np.stack([z["amp"].astype(float), z["x"] * 2e-4 - 1, z["y"] * 2e-4 - 1, z["sx"] * 1e-4,
                      z["sy"] * 1e-4, z["theta"] * 1e-4 - 1.6, z["offset"].astype(float)], axis=1)
        rms, ok = z["rms"].astype(float), z["ok"]
    p[~ok] = np.nan
    starts = np.cumsum([0] + [i["n"] for i in info])
    last_end = -1.0
    for k in sorted(range(len(info)), key=lambda k: info[k]["start"]):
        i = info[k]
        if i["start"] < last_end - 1e-6 or not i["end"] > i["start"]:
            continue  # the same data downloaded twice under another name
        last_end = i["end"]
        with pyfits.open(RAW / i["file"].replace("_cal.fits", "") / i["file"], memmap=False) as h:
            dq = h["DQ"].data
        good = (dq if dq.ndim == 2 else np.bitwise_or.reduce(dq, 0)) == 0
        for row, col, *_ in i.get("hot", []):
            good[row, col] = False
        s = slice(starts[k], starts[k + 1])
        yield i, np.concatenate([p[s], fit_errors(p[s], rms[s], good)], axis=1)


def pg_real_array(values):
    """A real[] in PostgreSQL's binary COPY format."""
    cells = np.empty(len(values), dtype=[("size", ">i4"), ("value", ">f4")])
    cells["size"], cells["value"] = 4, values
    body = struct.pack(">iiIii", 1, 0, 700, len(values), 1) + cells.tobytes()
    return struct.pack(">i", len(body)) + body


def load_visit(job):
    """Store one visit in one transaction. Returns (visit, files, frames)."""
    visit, guide_star, gaia = job
    program, obs, number = int(visit[2:7]), int(visit[7:10]), int(visit[10:13])
    files = frames = 0
    with psycopg.connect(DATABASE_URL) as conn:
        for info, data in visit_files(visit):
            file_id = conn.execute(
                "INSERT INTO guide_star_file (program_id, obs_num, visit, file_name, guide_star_id,"
                " gaia_source_id, start_mjd, end_mjd) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING file_id",
                (program, obs, number, info["file"], guide_star, gaia, info["start"], info["end"])).fetchone()[0]
            with conn.cursor().copy(f"COPY fit_series (file_id, frame_count, {', '.join(COLUMNS)})"
                                    " FROM STDIN WITH (FORMAT binary)") as copy:
                copy.write(b"PGCOPY\n\xff\r\n\x00" + bytes(8) + struct.pack(">hiiii", 16, 4, file_id, 4, len(data)))
                for k in range(14):
                    copy.write(pg_real_array(data[:, k]))
                copy.write(struct.pack(">h", -1))
            files, frames = files + 1, frames + len(data)
    return visit, files, frames


def main():
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pid", type=int, action="append", help="only this program (can be repeated)")
    args = parser.parse_args()
    meta = pd.read_parquet(GSML / "processed/metadata.parquet").drop_duplicates("visit_id").set_index("visit_id")

    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        if not conn.execute("SELECT 1 FROM pg_tablespace WHERE spcname = 'fits'").fetchone():
            conn.execute("CREATE TABLESPACE fits LOCATION '/fit_storage/data'")
        conn.execute((HERE / "schema.sql").read_text())
        conn.execute((HERE / "fits_schema.sql").read_text())
        slow = {r[0] for r in conn.execute(
            "SELECT DISTINCT program_id FROM guide_star_file f WHERE NOT EXISTS"
            " (SELECT 1 FROM fit_series s WHERE s.file_id = f.file_id)")}
        done = {f"jw{p:05d}{o:03d}{v:03d}" for p, o, v in conn.execute(
            "SELECT DISTINCT program_id, obs_num, visit FROM guide_star_file")}

    def clean(value, kind):
        try:
            return kind(value)
        except (TypeError, ValueError):
            return None

    jobs = []
    for path in sorted(FITS.glob("jw*.npz"), key=lambda path: -path.stat().st_size):
        visit, program = path.stem, int(path.stem[2:7])
        if ".tmp" in path.name or visit in done or program in slow or (args.pid and program not in args.pid):
            continue
        row = meta.loc[visit] if visit in meta.index else {}
        jobs.append((visit, clean(row.get("gs_id"), str), clean(row.get("gaia_source_id"), int)))
    if slow:
        print("Already loaded from Spelunker, left alone:", *sorted(slow))
    print(f"{len(jobs)} visits to load", flush=True)
    files = frames = 0
    with ProcessPoolExecutor(6) as pool:
        for n, (_, f, k) in enumerate(pool.map(load_visit, jobs), 1):
            files, frames = files + f, frames + k
            if n % 100 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} visits, {frames / 1e6:.1f} M frames", flush=True)
    print(f"Loaded {files:,} files and {frames:,} fits.")


if __name__ == "__main__":
    main()
