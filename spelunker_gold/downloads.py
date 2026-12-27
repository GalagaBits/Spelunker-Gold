"""Finds and downloads guide star files.

The files go where Spelunker puts them, so that Spelunker can read them too:

    spelunker_outputs/mastDownload/JWST/<name>/<name>_cal.fits

A file name looks like jw01534001002_gs-fg_2022340003651_cal.fits, which means
program 01534, observation 001, visit 002. Files of long visits also have "-seg001".
"""
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import groupby
from pathlib import Path

import pandas as pd
import requests
from astropy.io import fits

OUTPUTS = Path("spelunker_outputs")  # inside the folder where the app was started
IMAGES = OUTPUTS / "mastDownload" / "JWST"

MAST_SEARCH = "https://mast.stsci.edu/api/v0/invoke"
MAST_DOWNLOAD = "https://mast.stsci.edu/api/v0.1/Download/file"

# The parts of a file name: program, observation and visit. \d means "a digit".
FILE_NAME = re.compile(r"jw(\d{5})(\d{3})(\d{3})_gs-fg_.*_cal\.fits$")


class Stopped(Exception):
    """Raised when the user presses Cancel."""


def login(token):
    """The extra line in a request that shows MAST your token. For images, only private programs need one."""
    return {"Authorization": f"token {token}"} if token else {}


def path_of(name):
    """Where a file is on this computer."""
    return IMAGES / name.replace("_cal.fits", "") / name


def visit_name(program, observation, visit):
    """The start of the names of all files we make, for example 1534_obs1_visit2."""
    return f"{program}_obs{observation}_visit{visit}"


def readable(visits, between="; "):
    """Write visits for people: [(1, 2), (1, 3), (4, 1)] -> "Obs. 1 Visits 2, 3; Obs. 4 Visit 1"."""
    texts = []
    for observation, group in groupby(visits, key=lambda visit: visit[0]):
        numbers = [str(number) for _, number in group]
        texts.append(f"Obs. {observation} Visit{'s' if len(numbers) > 1 else ''} {', '.join(numbers)}")
    return between.join(texts)


def list_files(program, token=None):
    """List all guide star files of a program.

    Returns a table with one row per file: name, observation, visit and size (in bytes).
    Without internet, it lists the files that were downloaded before.
    """
    try:
        rows = search_mast(program, token)
    except requests.RequestException:
        found = IMAGES.glob(f"*/jw{int(program):05d}*_cal.fits")
        rows = [(path.name, path.stat().st_size) for path in found]
        if not rows:
            raise ConnectionError("MAST can't be reached, and nothing of this program was downloaded before.")

    files = []
    for name, size in rows:
        match = FILE_NAME.search(name)
        if match:
            files.append((name, int(match[2]), int(match[3]), size))
    if not files:
        raise ValueError(f"MAST has no guide star data for program {program}. If it is private, enter a token.")

    table = pd.DataFrame(files, columns=["name", "observation", "visit", "size"])
    return table.drop_duplicates("name").sort_values(["observation", "visit", "name"], ignore_index=True)


def search_mast(program, token):
    """Ask MAST for the name and size of every calibrated guide star file of a program."""
    return [(row["fileName"], row["fileSize"]) for row in ask_mast(program, token, "FGS_FINEGUIDE", "fileName,fileSize")]


def ask_mast(program, token, kind, columns):
    """Ask MAST about one kind of guide star file, for example FGS_FINEGUIDE. Returns one dictionary per file."""
    question = {
        "service": "Mast.Jwst.Filtered.GuideStar",
        "format": "json",
        "params": {"columns": columns, "filters": [
            {"paramName": "program", "values": [str(program)]},
            {"paramName": "exp_type", "values": [kind]},
        ]},
    }
    answer = requests.post(MAST_SEARCH, data={"request": json.dumps(question)}, headers=login(token), timeout=60)
    answer.raise_for_status()  # stops with an error if MAST could not answer
    return answer.json().get("data", [])


def is_complete(path):
    """Is this file here, and all of it? An interrupted download leaves only a part."""
    if not path.exists():
        return False
    try:
        with fits.open(path) as file:
            last = file[-1].fileinfo()  # says where the last part of the file should end
        return path.stat().st_size >= last["datLoc"] + last["datSpan"]
    except (OSError, IndexError, TypeError):
        return False


def missing(files):
    """The rows of a file table that still have to be downloaded."""
    return files[[not is_complete(path_of(name)) for name in files["name"]]]


def download(files, token, progress, stop):
    """Download the files that aren't here yet, four at a time.

    progress  a function that shows a message and a percentage
    stop      an Event: once it is set, we stop
    """
    files = missing(files)
    total, done = files["size"].sum(), 0

    with ThreadPoolExecutor(4) as pool:
        jobs = {pool.submit(download_one, row.name, token, stop): row.size
                for row in files.itertuples(index=False)}
        for job in as_completed(jobs):
            job.result()  # raises the error, if there was one
            done += jobs[job]
            progress(f"Downloading: {done / 1e6:.0f} of {total / 1e6:.0f} MB", 100 * done / total)


def download_one(name, token, stop):
    """Download one file. It gets its real name only once it is complete."""
    if stop.is_set():
        raise Stopped
    path = path_of(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")

    with requests.get(MAST_DOWNLOAD, params={"uri": f"mast:JWST/product/{name}"}, headers=login(token),
                      stream=True, timeout=60) as answer:
        answer.raise_for_status()
        with open(partial, "wb") as file:
            for piece in answer.iter_content(1 << 20):  # 1 MB at a time
                if stop.is_set():
                    raise Stopped
                file.write(piece)

    if not is_complete(partial):
        raise ConnectionError(f"The download of {name} was cut off. Please try again.")
    partial.replace(path)
