"""Jitter anomaly detection: flag frames whose jitter is far above normal.

A frame is anomalous when

    jitter > baseline + n_sigma * jitter_err

baseline:   the median jitter of the frame's file, since each guide star file is a
            fresh acquisition with its own normal level.
jitter_err: the frame's 1-sigma jitter error, propagated from the Gaussian-fit
            errors of the X and Y centroids (see db.py).

Only high jitter counts: unusually steady pointing isn't a problem. Frames
without a jitter error can't be tested, so they never raise an alarm.
"""

import pandas as pd

# Jitter is a rolling ~1 s value, so one bad frame raises it for about a second.
# Anomalous frames closer together than this are the same alarm.
SAME_ALARM_SECONDS = 1.0

ALARM_COLUMNS = ["time_mjd", "start_mjd", "end_mjd", "jitter", "baseline", "sigmas"]


def detect(frames, n_sigma):
    """Find the alarms in every-frame data: file_id, time_mjd, jitter, jitter_err.

    Returns one row per alarm in time order. time_mjd, jitter and sigmas (how many
    sigma above the baseline) describe the alarm's most significant frame.
    """
    baseline = frames.groupby("file_id")["jitter"].transform("median")
    sigmas = (frames["jitter"] - baseline) / frames["jitter_err"]
    flagged = frames.assign(baseline=baseline, sigmas=sigmas)[sigmas > n_sigma].sort_values("time_mjd")
    if flagged.empty:
        return pd.DataFrame(columns=ALARM_COLUMNS)

    # A new alarm starts at a new file, or after a quiet stretch.
    new_file = flagged["file_id"].ne(flagged["file_id"].shift())
    after_quiet = flagged["time_mjd"].diff() * 86400 > SAME_ALARM_SECONDS
    alarm_number = (new_file | after_quiet).cumsum()

    alarms = flagged.loc[flagged.groupby(alarm_number)["sigmas"].idxmax()].reset_index(drop=True)
    times = flagged.groupby(alarm_number)["time_mjd"]
    alarms["start_mjd"], alarms["end_mjd"] = times.min().to_numpy(), times.max().to_numpy()
    return alarms[ALARM_COLUMNS]
