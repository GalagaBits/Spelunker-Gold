"""Downloads telemetry: what the telescope measured itself, such as temperatures.

This needs a MAST token, like mnemonics() in Spelunker. MAST's rules ask for one:
https://outerspace.stsci.edu/spaces/MASTDOCS/pages/113771434/Using+MAST+APIs
You can create a token at https://auth.mast.stsci.edu. Every series that you tick is saved in

    spelunker_outputs/telemetry/<program>/<program>_obs1_visit2_<code>.csv
"""
import numpy as np
import pandas as pd
import requests
from astropy.time import Time

from spelunker_gold.downloads import OUTPUTS, login
from spelunker_gold.visit import SECOND

ADDRESS = "https://mast.stsci.edu/jwst/api/v0.1/Download/file"

# The telescope's code for each series -> its name here. These are drawn as lines.
LINES = {
    # Where the telescope points and how it is rolled: one direction in space, written as four
    # numbers (a quaternion). The first three are the axis of the turn, and the fourth is the
    # amount. One number alone doesn't mean anything, so use the four together.
    "SA_ZATTEST1": "Pointing + roll 1",
    "SA_ZATTEST2": "Pointing + roll 2",
    "SA_ZATTEST3": "Pointing + roll 3",
    "SA_ZATTEST4": "Pointing + roll 4",
    # The fine steering mirror (FSM), the small mirror that keeps the star steady. First where it
    # is, as the angle of the mirror, and then where it was told to go, as an angle on the sky.
    "SO_ZFXPOSNS": "FSM X (rad)",
    "SO_ZFYPOSNS": "FSM Y (rad)",
    "SA_ZADUCMDX": "FSM X command (″)",
    "SA_ZADUCMDY": "FSM Y command (″)",
    "SO_ZAOSTMPS": "Aft optics (K)",  # the part that holds the third mirror and the FSM
    "SA_ZFGINSTCT": "Onboard counts",
    "SA_ZFGGSPOSX": "Onboard X position",
    "SA_ZFGGSPOSY": "Onboard Y position",
    "SA_ZFGPSFX": "Onboard star width X",
    "SA_ZFGPSFY": "Onboard star width Y",
    "SA_ZMOMMAG": "Stored momentum",
    "IFGS_ENGG1_FPATEMP": "FGS1 detector (K)",
    "IFGS_ENGG2_FPATEMP": "FGS2 detector (K)",
    "IFGS_ENGG1_ASICTEMP": "FGS1 electronics (K)",
    "IFGS_ENGG2_ASICTEMP": "FGS2 electronics (K)",
    "INIS_FWMTRCURR": "NIRISS wheel current",
}
# These are drawn as events. The second part is the state when nothing is going on.
EVENTS = {
    "SA_ZHGAUPST": ("Antenna moving", "FINISHED"),
    "SA_ZMOMUNLST": ("Momentum unload", "COMPLETED"),
    "SA_ZFGCOSRAY": ("Cosmic-ray flag", "NO"),
}
# These are exactly 0 whenever the telescope isn't guiding. Those zeros aren't measurements.
ZERO_WHEN_NOT_GUIDING = {"SA_ZFGINSTCT", "SA_ZFGGSPOSX", "SA_ZFGGSPOSY", "SA_ZFGPSFX", "SA_ZFGPSFY"}


NEEDS_TOKEN = "Telemetry needs a MAST token of 32 letters and numbers. Enter it under the program ID."


def is_token(text):
    """Does this look like a MAST token? Only MAST can know if it is still valid."""
    return bool(text) and len(text) == 32 and text.isalnum()


def name_of(code):
    return LINES[code] if code in LINES else EVENTS[code][0]


def fetch(code, visit, token):
    """One telemetry series during a visit, plus a minute before and after.

    Returns a table with the columns time (MJD) and value.
    """
    if not is_token(token):
        raise PermissionError(NEEDS_TOKEN)
    path = OUTPUTS / "telemetry" / str(visit.program) / f"{visit.name}_{code}.csv"
    if not path.exists():
        # MAST wants dates like 20230503T205444.
        start, end = (Time(mjd, format="mjd").strftime("%Y%m%dT%H%M%S")
                      for mjd in (visit.time[0] - 60 * SECOND, visit.time[-1] + 60 * SECOND))
        answer = requests.get(ADDRESS, params={"uri": f"mast:jwstedb/{code}-{start}-{end}.csv"},
                              headers=login(token), timeout=120)
        answer.raise_for_status()
        if not answer.text.startswith("theTime"):
            raise ValueError(f"MAST has no telemetry for {name_of(code)} at this time.")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        partial.write_text(answer.text)
        partial.replace(path)

    table = pd.read_csv(path)
    table = pd.DataFrame({"time": table["MJD"], "value": table["euvalue"]}).sort_values("time")
    if code in ZERO_WHEN_NOT_GUIDING:
        table = table[table["value"] != 0]
    return table.reset_index(drop=True)


def fetch_all(code, visit, token):
    """The same, but if several visits were joined into one, for all of them together."""
    tables = [fetch(code, part, token) for part in visit.parts]
    return pd.concat(tables).drop_duplicates("time").sort_values("time", ignore_index=True)


def segments(time):
    """Number the stretches without a gap: 0, 1, 2... so that lines don't bridge the gaps."""
    if len(time) < 2:
        return np.zeros(len(time), np.int32)
    step = np.diff(time)
    return np.r_[0, np.cumsum(step > 5 * np.median(step) + SECOND)].astype(np.int32)


def to_spans(code, table):
    """Turn an event series into a list of (start, end), in MJD."""
    quiet = EVENTS[code][1]
    active = (table["value"] != quiet).to_numpy()
    edges = np.flatnonzero(np.diff(np.r_[0, active, 0])).reshape(-1, 2)
    time = table["time"].to_numpy()
    return [(time[first], time[end - 1]) for first, end in edges]
