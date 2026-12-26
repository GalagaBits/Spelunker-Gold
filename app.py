"""Spelunker Gold explorer: search the guide star database and plot any part of it.

Run:  python app.py   then open http://127.0.0.1:8050
"""

import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import ALL, MATCH, Dash, Input, Output, Patch, State, clientside_callback, ctx, dcc, html, no_update
from plotly.subplots import make_subplots

from flask import request, send_from_directory

import spelunker

import anomaly
import db
import kalman

# One fixed color per series, so a parameter keeps its color whatever else is shown.
SERIES_COLORS = {
    "light": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    "dark":  ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
}
THEMES = {
    "light": {"background": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#ececec"},
    "dark":  {"background": "#000000", "text": "#efefef", "muted": "#9c9c9c", "grid": "#1f1f1f"},
}
BIN_CHOICES = {"auto": "Auto", "raw": "None (every frame)", "1": "1 s", "10": "10 s", "60": "1 min", "300": "5 min"}
PANEL_HEIGHT = 170
MAX_DRAWN_POINTS = 8000  # per line: more than a screen can show, few enough to stay quick
HIDE_GAPS_LONGER_THAN = pd.Timedelta(hours=1)  # e.g. the months between observations

# Derived series share the color of the parameter they come from (dashed when overlaid).
DERIVED_FROM = {"major_width": "x_stddev", "minor_width": "y_stddev", "jitter": "x_centroid"}

# Mnemonic -> (description, matching database series or None).
# The matching series shares its color, so onboard and ground values are easy to compare.
MNEMONICS = {
    "SA_ZFGINSTCT": ("Onboard counts", "flux"),
    "SA_ZFGGSPOSX": ("Onboard X position", "x_centroid"),
    "SA_ZFGGSPOSY": ("Onboard Y position", "y_centroid"),
    "SA_ZFGPSFX":   ("Onboard PSF width X", "x_stddev"),
    "SA_ZFGPSFY":   ("Onboard PSF width Y", "y_stddev"),
    "SA_ZHGAUPST":  ("High-gain antenna moving", None),
    "SA_ZMOMUNLST": ("Momentum unloads", None),
    "SA_ZFGCOSRAY": ("Cosmic-ray flag", None),
    "IFGS_ENGG1_FPATEMP":  ("FGS1 detector temp (K)", None),
    "IFGS_ENGG2_FPATEMP":  ("FGS2 detector temp (K)", None),
    "IFGS_ENGG1_ASICTEMP": ("FGS1 electronics temp (K)", None),
    "IFGS_ENGG2_ASICTEMP": ("FGS2 electronics temp (K)", None),
    "SA_ZMOMMAG":          ("Stored momentum", None),
    "INIS_FWMTRCURR":      ("NIRISS filter wheel current", None),
}
# Onboard guiding values read exactly 0 whenever the FGS isn't guiding (e.g. between
# files); those zeros are not measurements, so they are dropped.
ZERO_WHEN_NOT_GUIDING = {"SA_ZFGINSTCT", "SA_ZFGGSPOSX", "SA_ZFGGSPOSY", "SA_ZFGPSFX", "SA_ZFGPSFY"}

# These are drawn as events (in the Events row), not as lines, so they can't be filtered.
EVENT_MNEMONICS = {"SA_ZHGAUPST", "SA_ZMOMUNLST", "SA_ZFGCOSRAY"}

# Kalman filters: smoothing slider range (seconds), and a line style per filter
# so two filters on the same series can be told apart.
MAX_SMOOTHING_SECONDS = 300
DEFAULT_SMOOTHING_SECONDS = 10
FILTER_DASHES = ["solid", "dash", "dashdot", "longdash"]
WEAK_CORRELATION = 0.3  # below this, a fused series is reported as adding little

# Jitter anomaly alarms: how many sigma above normal counts, and the slider's range.
DEFAULT_ALARM_SIGMA = 5
MIN_ALARM_SIGMA, MAX_ALARM_SIGMA = 1, 20
ALARM_COLOR = "#ff8c00"  # orange, readable in both themes

# Kinds of anomaly the neural network can name -> their color in SERIES_COLORS.
ML_KINDS = {"shaking": 0, "blur": 1, "movement": 2, "shape change": 6, "pixel flash": 3, "lost star": 7}

# spelunker.load() creates this folder; making it first avoids a race between parallel fetches.
os.makedirs("spelunker_outputs", exist_ok=True)


# ---------- Small helpers ----------

def short_label(series_name):
    """'Amplitude (counts)' -> 'Amplitude'."""
    return db.SERIES[series_name][1].split(" (")[0]


def series_label(name):
    """Display name for a database series or a mnemonic."""
    return MNEMONICS[name][0] if name in MNEMONICS else short_label(name)


def axis_title(name):
    """Y-axis title for a database series or a mnemonic."""
    return MNEMONICS[name][0] if name in MNEMONICS else db.SERIES[name][1]


def points_of_series(data, name):
    """One database series as (time_mjd, value, segment), the shape every line uses,
    plus "error" (its 1-sigma uncertainty) when the Gaussian fit gives one."""
    points = data[["time_mjd", name, "file_id"]].set_axis(["time_mjd", "value", "segment"], axis=1)
    if f"{name}_err" in data:
        points["error"] = data[f"{name}_err"]
    return points


def mjd_to_utc(mjd):
    """Modified Julian Date -> UTC datetime (MJD 40587 is 1970-01-01)."""
    return pd.to_datetime(mjd - 40587, unit="D")


def center_and_spread(reference):
    """A series' median and robust spread, used to standardize it.

    The spread is the interquartile range scaled to match a std dev: outliers barely
    move it, and it still works for data that steps between levels (e.g. momentum).
    A smoothed line is scaled with its raw series as the reference, so the two line up.
    """
    spread = (reference.quantile(0.75) - reference.quantile(0.25)) / 1.349
    return reference.median(), spread or 1


def standardize(values, center, spread):
    """(value - median) / spread, so different units share one axis."""
    return (values - center) / spread


def typical_range(values):
    """Y-axis range covering the middle 99% of the data, so outliers don't flatten the plot."""
    if values.isna().all():
        return None
    low, high = np.nanpercentile(values, [0.5, 99.5])
    padding = (high - low) * 0.1 or abs(high) * 0.1 or 1
    return [low - padding, high + padding]


def median_per_bin(data, bin_seconds):
    """Median value in each time bin, keeping segments separate."""
    if bin_seconds is None:
        return data
    binned = data.assign(time_bin=np.floor(data["time_mjd"] * 86400 / bin_seconds))
    binned = binned.groupby(["segment", "time_bin"], as_index=False).median()
    return binned.drop(columns="time_bin")


def fuse_series(names, points_of, smoothing_seconds):
    """Kalman-fuse the named series into one line, in the units of the first.

    Works segment by segment of the first series: a segment is a file (or, for a
    mnemonic, an observation). Each guide star file is a fresh acquisition whose
    level can jump, and the onboard position frame shifts between files, so the
    other series are calibrated again in every segment and smoothing never
    bridges two segments.

    Returns (points with value, lower and upper for the ±1σ band,
             {other series: typical |correlation| with the first, or None}).
    """
    reference, others = points_of[names[0]], [points_of[name] for name in names[1:]]
    pieces, correlations = [], {name: [] for name in names[1:]}
    for _, segment in reference.groupby("segment", sort=False):
        segment = segment.sort_values("time_mjd")
        start, end = segment["time_mjd"].min(), segment["time_mjd"].max()
        others_here = [other[other["time_mjd"].between(start, end)] for other in others]
        fused, uncertainty, segment_correlations = kalman.kalman_fuse(
            (segment["time_mjd"] * 86400, segment["value"], segment.get("error")),
            [(other["time_mjd"] * 86400, other["value"], other.get("error")) for other in others_here],
            smoothing_seconds,
        )
        for name, correlation in zip(names[1:], segment_correlations):
            if correlation is not None:
                correlations[name].append(abs(correlation))
        pieces.append(segment.assign(value=fused, lower=fused - uncertainty, upper=fused + uncertainty))
    typical = {name: (np.median(values) if values else None) for name, values in correlations.items()}
    return pd.concat(pieces, ignore_index=True), typical


def with_error_band(points):
    """Add a ±1σ band (lower, upper) from a series' per-frame fit errors.

    A few fits have absurd errors (up to ~1e37). Their band is cut off one data
    range beyond the data: it still runs off the plot, without stretching the
    axis to 1e37 when you zoom out.
    """
    values, errors = points["value"], points["error"].fillna(0)
    span = values.max() - values.min()
    low_limit, high_limit = values.min() - span, values.max() + span
    return points.assign(lower=(values - errors).clip(low_limit, high_limit),
                         upper=(values + errors).clip(low_limit, high_limit))


def band_outline(points):
    """Outline of the ±1σ band: along the upper edge, back along the lower edge.

    One closed shape per segment, separated by None, so the band doesn't bridge gaps.
    Frames without a value (failed fits) are left out, so each shape stays closed.
    """
    x, y = [], []
    for _, segment in points.dropna(subset=["lower", "upper"]).groupby("segment", sort=False):
        times = segment["time_mjd"].to_numpy()
        x += [times, times[::-1], [np.nan]]
        y += [segment["upper"].to_numpy(), segment["lower"].to_numpy()[::-1], [np.nan]]
    return mjd_to_utc(np.concatenate(x)), np.concatenate(y)


def transparent(hex_color, opacity):
    """'#338ced' -> 'rgba(51, 140, 237, opacity)'."""
    red, green, blue = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({red}, {green}, {blue}, {opacity})"


def thin(points, view):
    """The points worth drawing: the visible ones, at most MAX_DRAWN_POINTS of them.

    Neighbours are grouped and each group keeps its lowest and highest point, so
    spikes never disappear. view is the visible (start, end) in MJD, or None for all.
    """
    if view:
        margin = (view[1] - view[0]) / 2  # some extra on each side, for panning
        points = points[points["time_mjd"].between(view[0] - margin, view[1] + margin)]
    if len(points) <= MAX_DRAWN_POINTS:
        return points
    size = int(np.ceil(len(points) / (MAX_DRAWN_POINTS / 2)))
    starts = np.arange(0, len(points), size)
    values = np.full(len(starts) * size, np.nan)
    values[:len(points)] = points["value"]
    groups = values.reshape(-1, size)
    lowest = np.where(np.isnan(groups), np.inf, groups).argmin(axis=1)
    highest = np.where(np.isnan(groups), -np.inf, groups).argmax(axis=1)
    return points.iloc[np.unique([starts + lowest, starts + highest])]


def line_traces(line, view):
    """The x, y and hover data to draw for one line: its ±1σ band (if it has one), then the line."""
    points = thin(line["points"], view)
    if "error" in points:  # Gaussian-fit series: show their ±1σ fit errors
        points = with_error_band(points)
    if line["standardize"]:
        points = points.assign(**{column: standardize(points[column], *line["standardize"])
                                  for column in ["value", "lower", "upper"] if column in points})
    traces = []
    if "upper" in points:
        x, y = band_outline(points) if len(points) else ([], [])
        traces.append({"x": x, "y": y})
    points = break_lines_between_segments(points) if len(points) else points
    hover = [points["time_mjd"]]
    if "upper" in points:
        hover.append((points["upper"] - points["lower"]) / 2)
    traces.append({"x": mjd_to_utc(points["time_mjd"]), "y": points["value"], "customdata": np.column_stack(hover)})
    return traces


def break_lines_between_segments(data):
    """Insert an empty row after each segment (file), so lines don't bridge the gaps."""
    empty_row = pd.DataFrame({"time_mjd": [np.nan], "value": [np.nan]})
    pieces = []
    for _, segment in data.groupby("segment", sort=False):
        pieces += [segment, empty_row]
    return pd.concat(pieces, ignore_index=True)


def hidden_gaps(times_mjd):
    """Axis breaks that hide long empty stretches, so all observations fit on one time axis."""
    times = mjd_to_utc(times_mjd.dropna().sort_values()).reset_index(drop=True)
    gaps = times.diff()
    breaks = []
    for index in gaps[gaps > HIDE_GAPS_LONGER_THAN].index:
        gap_start = times[index - 1] + pd.Timedelta(seconds=30)
        gap_length = gaps[index] - pd.Timedelta(seconds=60)
        breaks.append({"values": [gap_start.isoformat()], "dvalue": gap_length.total_seconds() * 1000})
    return breaks


def time_ticks(observation_windows, max_ticks=14):
    """Evenly spaced ticks inside each observation; the first in each also shows the date.

    Needed because the hidden gaps would otherwise leave only month-level ticks.
    """
    total_minutes = sum((end - start) * 1440 for start, end in observation_windows.values())
    step = next((m for m in [1, 2, 5, 10, 15, 30, 60, 120, 240] if total_minutes / m <= max_ticks), 480)

    tick_times, tick_labels = [], []
    for start, end in sorted(observation_windows.values()):
        ticks = pd.date_range(mjd_to_utc(start).ceil(f"{step}min"), mjd_to_utc(end), freq=f"{step}min")
        for number, tick in enumerate(ticks):
            tick_times.append(tick)
            label = tick.strftime("%H:%M")
            tick_labels.append(label + tick.strftime("<br>%b %-d, %Y") if number == 0 else label)
    return tick_times, tick_labels


def draw_alarms(figure, alarms):
    """Mark each alarm: an orange line down every panel, with a warning sign on top."""
    times = mjd_to_utc(alarms["time_mjd"])
    # All lines are added at once: add_vline() is slow for hundreds of alarms.
    figure.layout.shapes += tuple(
        go.layout.Shape(type="line", x0=time, x1=time, y0=0, y1=1, xref="x", yref="paper",
                        opacity=0.7, line={"width": 1, "color": ALARM_COLOR})
        for time in times
    )
    # The signs sit on their own hidden 0-1 axis over the top panel, so they stay
    # at the top however the data is zoomed.
    figure.update_layout(yaxis99={"overlaying": "y", "range": [0, 1], "fixedrange": True, "visible": False})
    details = np.column_stack([np.arange(1, len(alarms) + 1), alarms["sigmas"], alarms["jitter"], alarms["baseline"]])
    figure.add_trace(go.Scatter(
        x=times, y=np.full(len(alarms), 0.93), xaxis="x", yaxis="y99",
        mode="markers+text", text="!", textposition="middle center",
        textfont={"size": 10, "color": "#000000"},
        marker={"symbol": "triangle-up", "size": 17, "color": ALARM_COLOR},
        customdata=details, name="Jitter alarm", showlegend=False,
        hovertemplate="#%{customdata[0]:.0f}: %{customdata[1]:.1f}σ, jitter %{customdata[2]:.3g} px"
                      " (normal %{customdata[3]:.3g})",
    ))


def draw_events(figure, event_tracks, row):
    """The slim Events row: one labeled track per name, with a tick for each event and a bar for
    its duration. Events are also shaded across every panel (mnemonics only if over 3 s long)."""
    shapes = []
    for label, (spans, color, always_shade) in event_tracks.items():
        times, tracks = [], []
        for start, end, _state in spans:
            start_time, end_time = mjd_to_utc(start), mjd_to_utc(end)
            times += [start_time, end_time, None]
            tracks += [label, label, None]
            if always_shade or (end - start) * 86400 > 3:
                shapes.append(go.layout.Shape(
                    type="rect", x0=start_time, x1=end_time, y0=0, y1=1, xref="x", yref="paper", layer="below",
                    fillcolor=color, opacity=0.25, line={"width": 1 if always_shade else 0, "color": color}))
        figure.add_trace(
            go.Scatter(
                x=times + [None], y=tracks + [label],  # the extra point keeps an empty track visible
                name=label, showlegend=False, mode="lines+markers", hovertemplate=f"{label}<extra></extra>",
                line={"width": 6, "color": color},
                marker={"symbol": "line-ns", "size": 12, "color": color, "line": {"width": 2, "color": color}},
            ),
            row=row, col=1,
        )
    figure.layout.shapes += tuple(shapes)  # all at once: adding them one by one is slow
    figure.update_yaxes(type="category", categoryorder="array", categoryarray=list(event_tracks)[::-1],
                        showgrid=False, fixedrange=True,  # so no track can be dragged out of sight
                        row=row, col=1)


def message_figure(text, theme):
    colors = THEMES[theme]
    figure = go.Figure()
    figure.add_annotation(text=text, showarrow=False, font={"color": colors["muted"], "size": 14})
    figure.update_layout(
        paper_bgcolor=colors["background"], plot_bgcolor=colors["background"],
        xaxis={"visible": False}, yaxis={"visible": False}, height=400,
    )
    return figure


# ---------- Mnemonics (engineering telemetry, via Spelunker) ----------
# Spelunker's mnemonics() needs a MAST API token and the jwstuser package.

@lru_cache(maxsize=64)
def fetch_mnemonic(mnemonic, start_mjd, end_mjd, token):
    """One mnemonic between two MJDs, using Spelunker's mnemonics().

    Returns either
      ("line", DataFrame with time_mjd and value)  for measurements, or
      ("spans", [(start_mjd, end_mjd, label), ...]) for events and states.
    Results are cached, so redrawing the plot doesn't download again.
    """
    if not token:
        raise PermissionError("enter a MAST API token")

    spk = spelunker.load(token=token)  # a blank Spelunker object, used only for mnemonics
    spk.mnemonics(mnemonic, start_mjd, end_mjd, plot=False)

    if mnemonic == "SA_ZHGAUPST":
        # Spelunker gives the antenna's START and STOP times. Pair each START with the
        # next STOP in time order; a move still going at the end runs to end_mjd.
        spans, move_start = [], None
        for time, code in sorted(zip(*spk.mnemonics_event_hga)):
            if code == "START":
                move_start = time
            elif code == "STOP" and move_start is not None:
                spans.append((move_start, time, "moving"))
                move_start = None
        if move_start is not None:
            spans.append((move_start, end_mjd, "moving"))
        return "spans", spans

    # Spelunker keeps the NIRISS filter wheel in its own attribute; everything else here.
    telemetry = spk.mnemonics_event_nisfil if mnemonic == "INIS_FWMTRCURR" else spk.mnemonics_event
    data = pd.DataFrame({"time_mjd": telemetry.time_mjd, "value": telemetry.value})
    if mnemonic in ZERO_WHEN_NOT_GUIDING:
        data = data[pd.to_numeric(data["value"], errors="coerce") != 0]
    if pd.api.types.is_numeric_dtype(data["value"]):
        return "line", data
    return "spans", unusual_states(data)


def unusual_states(data):
    """Time spans where a state differs from its usual value, e.g. an unload 'IN PROGRESS'."""
    if data.empty:
        return []
    usual_state = data["value"].mode()[0]
    is_unusual = data["value"] != usual_state
    span_number = is_unusual.ne(is_unusual.shift()).cumsum()
    return [
        (span["time_mjd"].min(), span["time_mjd"].max(), str(span["value"].iloc[0]))
        for _, span in data[is_unusual].groupby(span_number[is_unusual])
    ]


# ---------- Loading data ----------

def load_mnemonics(names, observation_windows, token, bin_seconds):
    """Fetch each mnemonic over each observation's time window, in parallel.

    Returns (lines, spans, errors):
      lines: mnemonic -> DataFrame of measurements (time_mjd, value, segment)
      spans: mnemonic -> list of (start_mjd, end_mjd, label) to shade
    """
    lines, spans, errors = {}, {}, []
    if names and not token:
        return lines, spans, ["Enter a MAST API token to load mnemonics"]

    def fetch_one(name, obs, start, end):
        one_minute = 1 / 1440
        return fetch_mnemonic(name, round(start - one_minute, 6), round(end + one_minute, 6), token)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            (name, obs): pool.submit(fetch_one, name, obs, start, end)
            for name in names
            for obs, (start, end) in observation_windows.items()
        }

    for (name, obs), future in futures.items():
        try:
            kind, result = future.result()
        except Exception as error:
            errors.append(f"Couldn't load {name}: {error}")
            continue
        if kind == "line":
            piece = median_per_bin(result.assign(segment=obs), bin_seconds)
            lines[name] = pd.concat([lines.get(name), piece], ignore_index=True)
        else:
            spans[name] = spans.get(name, []) + result
    return lines, spans, sorted(set(errors))


@lru_cache(maxsize=2)  # the largest program takes about 300 MB
def jitter_frames(program_id, obs_nums, visits, _data_version):
    """Every frame's jitter and its error. Cached, so moving the alarm slider is quick;
    _data_version makes it load again after the database changes."""
    return db.time_series(["jitter"], program_id, list(obs_nums), list(visits))


# ---------- The plot ----------

def build_figure(data, shown_points, fused_lines, event_tracks, alarms, layout_mode, theme, view=None):
    """One plot with one time axis.

    shown_points: series name -> raw points, for the ticked series.
    fused_lines:  one per Kalman filter: number, names (the first sets the units),
                  fused points with a ±1σ band, and the first series' raw points.
    "stacked": a panel per series and per filter, all sharing the time axis.
               A filter's panel also shows its first series faded, for reference.
    "overlay": every line on one axis, standardized so different units compare.
    event_tracks: label -> (spans, color, always shade), for mnemonic events (HGA moves, ...)
               and the neural network's anomalies. See draw_events.
    alarms: jitter anomalies (from anomaly.detect), marked across every panel.
    view: the zoomed-in (start, end) in MJD, or None. See thin.

    Returns the figure and its lines, in the order they were drawn.
    """
    colors = THEMES[theme]
    color_of = dict(zip(db.SERIES, SERIES_COLORS[theme]))

    def color_for(name):
        if name in MNEMONICS:
            return color_of.get(MNEMONICS[name][1], colors["muted"])
        return color_of[DERIVED_FROM.get(name, name)]

    # Every line to draw: its panel, title, label, points, style, and the raw
    # values it is standardized against in overlay mode.
    lines = []
    for name, points in shown_points.items():
        dash = "dot" if name in MNEMONICS else (  # dotted = measured onboard
            "dash" if name in DERIVED_FROM and layout_mode == "overlay" else "solid")
        lines.append({"panel": name, "title": axis_title(name), "label": series_label(name),
                      "points": points, "reference": points["value"],
                      "color": color_for(name), "dash": dash, "opacity": 1})

    for fused in fused_lines:
        first = fused["names"][0]
        # A filter shows its own ±1σ band, not the fit errors.
        fused = {**fused, **{key: fused[key].drop(columns="error", errors="ignore") for key in ("points", "reference")}}
        panel, title = f"filter {fused['number']}", f"Filter {fused['number']}: {axis_title(first)}"
        if layout_mode == "stacked":
            lines.append({"panel": panel, "title": title, "label": series_label(first),
                          "points": fused["reference"], "reference": fused["reference"]["value"],
                          "color": color_for(first), "dash": "solid", "opacity": 0.35})
        lines.append({"panel": panel, "title": title,
                      "label": f"Filter {fused['number']}: " + " + ".join(map(series_label, fused["names"])),
                      "points": fused["points"], "reference": fused["reference"]["value"],
                      "color": color_for(first),
                      "dash": FILTER_DASHES[(fused["number"] - 1) % len(FILTER_DASHES)], "opacity": 1})

    for line in lines:
        line["standardize"] = center_and_spread(line["reference"]) if layout_mode == "overlay" else None

    if layout_mode == "overlay":
        rows = [("Standardized (σ from median)", lines)] if lines else []
        row_pixels = [400] * len(rows)
    else:
        panels = list(dict.fromkeys(line["panel"] for line in lines))  # in order, no repeats
        rows = [(next(line["title"] for line in lines if line["panel"] == panel),
                 [line for line in lines if line["panel"] == panel]) for panel in panels]
        row_pixels = [PANEL_HEIGHT] * len(rows)

    if event_tracks:
        row_pixels.append(40 + 26 * len(event_tracks))  # the slim Events row
    if not row_pixels:
        return message_figure("Nothing to draw for this selection.", theme), []

    figure = make_subplots(
        rows=len(row_pixels), cols=1, shared_xaxes=True, vertical_spacing=0.03,
        row_heights=[pixels / sum(row_pixels) for pixels in row_pixels],
    )

    for row, (row_title, lines_in_row) in enumerate(rows, start=1):
        for line in lines_in_row:
            *band, main = line_traces(line, view)
            if band:
                figure.add_trace(
                    go.Scatter(
                        **band[0], fill="toself", mode="lines", line={"width": 0},
                        fillcolor=transparent(line["color"], 0.25), hoverinfo="skip",
                        showlegend=False, legendgroup=line["label"],  # hides with its line
                    ),
                    row=row, col=1,
                )
            uncertainty = " ± %{customdata[1]:.2g}" if band else ""
            figure.add_trace(
                go.Scatter(
                    **main,
                    hovertemplate="%{y:.4g}" + uncertainty + "  (MJD %{customdata[0]:.6f})",
                    name=line["label"],
                    legendgroup=line["label"],
                    mode="lines",
                    opacity=line["opacity"],
                    line={"width": 1.25, "color": line["color"], "dash": line["dash"]},
                ),
                row=row, col=1,
            )
        all_values = pd.concat([standardize(line["points"]["value"], *(line["standardize"] or (0, 1)))
                                for line in lines_in_row])
        # uirevision: a vertical zoom belongs to this series and data, not to the panel's position.
        figure.update_yaxes(title_text=row_title, range=typical_range(all_values),
                            uirevision=f"{row_title} {data['file_id'].iloc[0]}", row=row, col=1)

    # Mark where each observation starts on the shared time axis.
    observation_windows = {
        obs: (obs_data["time_mjd"].min(), obs_data["time_mjd"].max())
        for obs, obs_data in data.groupby("obs_num")
    }
    # All at once: adding them one by one is slow for programs with many observations.
    figure.layout.shapes += tuple(
        go.layout.Shape(type="line", x0=mjd_to_utc(start), x1=mjd_to_utc(start), y0=0, y1=1,
                        xref="x", yref="paper", line={"width": 1, "color": colors["grid"]})
        for start, _ in observation_windows.values())
    figure.layout.annotations += tuple(
        go.layout.Annotation(x=mjd_to_utc(start), y=1, xref="x", yref="paper",
                             text=f"Obs {obs}", showarrow=False, xanchor="left", yanchor="bottom",
                             font={"size": 11, "color": colors["muted"]})
        for obs, (start, _) in observation_windows.items())

    if event_tracks:
        draw_events(figure, event_tracks, len(row_pixels))
    if len(alarms):
        draw_alarms(figure, alarms)

    tick_times, tick_labels = time_ticks(observation_windows)
    # Set the range here: Plotly's own pads for the alarm signs as a share of the whole
    # time span, hidden gaps included, which can leave half of the plot empty.
    margin = 1 / 1440  # one minute
    figure.update_xaxes(
        range=[mjd_to_utc(data["time_mjd"].min() - margin), mjd_to_utc(data["time_mjd"].max() + margin)],
        rangebreaks=hidden_gaps(data["time_mjd"]),
        tickvals=tick_times if len(observation_windows) > 1 else None,
        ticktext=tick_labels if len(observation_windows) > 1 else None,
        showgrid=False, linecolor=colors["grid"],
        showspikes=True, spikemode="across", spikethickness=1,
        spikecolor=colors["muted"], spikedash="solid",
    )
    figure.update_xaxes(title_text="Time (UTC)", row=len(row_pixels), col=1)
    figure.update_yaxes(gridcolor=colors["grid"], zeroline=False, title_font={"size": 12})
    show_legend = (layout_mode == "overlay" and len(lines) > 1) or bool(fused_lines)
    figure.update_layout(
        height=max(300, sum(row_pixels) + (130 if show_legend else 80)),
        margin={"l": 70, "r": 20, "t": 30, "b": 100 if show_legend else 50},
        paper_bgcolor=colors["background"],
        plot_bgcolor=colors["background"],
        font={"family": "-apple-system, system-ui, sans-serif", "color": colors["text"], "size": 12},
        hovermode="x unified",
        showlegend=show_legend,
        legend={"orientation": "h", "yref": "container", "y": 0, "yanchor": "bottom", "x": 0},
    )
    return figure, [line for _, lines_in_row in rows for line in lines_in_row]


# ---------- Page layout ----------

app = Dash(__name__, title="Spelunker Gold")


# The anomaly catalog is a separate static website, served by the same app.
@app.server.route("/anomalies/")
@app.server.route("/anomalies/<path:filename>")
def anomaly_site(filename="index.html"):
    return send_from_directory(os.path.join(os.path.dirname(os.path.abspath(__file__)), "anomaly_site"), filename)


# The neural networks' versions of the catalog live on the external drive.
@app.server.route("/anomalies/data_<any(ml_anomaly, ml_anomaly_labels):table>/<path:filename>")
def ml_site(table, filename):
    return send_from_directory(db.ML_CATALOGS[table][1], filename)


# The labelling page reads the answers so far, and sends each new one.
@app.server.route("/anomalies/labels", methods=["GET", "POST"])
def labels():
    if request.method == "POST":
        try:
            db.save_label(request.json["task"], request.json["answer"])
        except (KeyError, db.psycopg.errors.IntegrityError, db.psycopg.errors.DataError):
            return {"error": "Unknown task or answer"}, 400
    return db.labels()


program_choices = db.program_ids()


def option_with_code(text, code):
    """A checkbox label: description, then the mnemonic code in small grey text."""
    return html.Span([text, html.Span(code, className="code")])


# Anything drawn as a line can be filtered: Gaussian fits, derived series and line mnemonics.
FILTER_SERIES_OPTIONS = (
    [{"label": short_label(name), "value": name} for name in db.SERIES]
    + [{"label": description, "value": code, "search": f"{description} {code}"}
       for code, (description, _) in MNEMONICS.items() if code not in EVENT_MNEMONICS]
)


def filter_card(number):
    """One Kalman filter: the series it smooths, and how much (slider or typed seconds)."""
    return html.Div(className="filter-card", children=[
        html.Div(className="filter-header", children=[
            html.Span(f"Filter {number}"),
            html.Button("Remove", id={"type": "filter-remove", "index": number}, className="link-button"),
        ]),
        dcc.Dropdown(id={"type": "filter-series", "index": number}, options=FILTER_SERIES_OPTIONS,
                     multi=True, placeholder="Series to fuse (first sets units)…"),
        html.Div("Smoothing (seconds)", className="small-label"),
        html.Div(className="smoothing-row", children=[
            dcc.Slider(id={"type": "filter-slider", "index": number},
                       min=0, max=MAX_SMOOTHING_SECONDS, step=0.1, value=DEFAULT_SMOOTHING_SECONDS,
                       marks={0: "0", 60: "1 min", 300: "5 min"}, allow_direct_input=False),
            dcc.Input(id={"type": "filter-smoothing", "index": number}, type="number",
                      min=0, value=DEFAULT_SMOOTHING_SECONDS, debounce=True, className="text-input number-input"),
        ]),
    ])


sidebar = html.Aside(className="sidebar", children=[
    html.H1("Spelunker Gold"),
    html.A("Browse the anomaly catalog", href="/anomalies/", target="_blank", className="small-label"),

    html.Label("Program ID"),
    dcc.Dropdown(id="program", options=program_choices,
                 value=program_choices[0] if program_choices else None,
                 placeholder="Search a program…", clearable=False),

    html.Label("Observation"),
    dcc.Dropdown(id="obs", multi=True, placeholder="All"),

    html.Label("Visit"),
    dcc.Dropdown(id="visit", multi=True, placeholder="All"),

    html.Label("Overlay"),
    dcc.Checklist(
        id="series",
        options=[{"label": short_label(name), "value": name} for name in db.SERIES],
        value=["amplitude", "x_centroid", "y_centroid", "flux"],
        className="checklist",
    ),

    html.Label("Mnemonics"),
    dcc.Checklist(
        id="mnemonics",
        options=[{"label": option_with_code(description, code), "value": code}
                 for code, (description, _) in MNEMONICS.items()],
        value=[],
        className="checklist",
    ),
    dcc.Input(id="token", type="password", placeholder="MAST API token",
              value=os.environ.get("MAST_API_TOKEN", ""), debounce=True, className="text-input"),

    html.Label("Kalman filters"),
    html.Div(id="filters", children=[]),
    dcc.Store(id="filter-numbers", data=[]),
    html.Button("+ Add filter", id="add-filter", className="button add-button"),

    html.Label("Jitter anomalies"),
    dcc.Checklist(id="alarms-on", options=[{"label": "Show alarms", "value": "on"}],
                  value=["on"], className="checklist"),
    html.Div("Threshold (× sigma)", className="small-label"),
    html.Div(className="smoothing-row", children=[
        dcc.Slider(id="alarm-slider", min=MIN_ALARM_SIGMA, max=MAX_ALARM_SIGMA, step=0.1,
                   value=DEFAULT_ALARM_SIGMA, marks={1: "1σ", 5: "5σ", 10: "10σ", 20: "20σ"},
                   allow_direct_input=False),
        dcc.Input(id="alarm-sigma", type="number", min=MIN_ALARM_SIGMA, step="any",
                  value=DEFAULT_ALARM_SIGMA, debounce=True, className="text-input number-input"),
    ]),
    html.Div(id="alarm-count", className="alarm-count"),

    html.Label("Neural network anomalies"),
    dcc.Checklist(id="ml-catalogs", value=list(db.ML_CATALOGS), className="checklist",
                  options=[{"label": name, "value": table} for table, (name, _) in db.ML_CATALOGS.items()]),
    html.Div("Kinds to show", className="small-label"),
    dcc.Checklist(id="ml-kinds", value=[], className="checklist",
                  options=[{"label": kind.capitalize(), "value": kind} for kind in ML_KINDS]),
    html.A("How reliable is it?", href="/anomalies/?v=labels#/discoveries", target="_blank", className="small-label"),

    html.Label("Layout"),
    dcc.RadioItems(
        id="layout",
        options=[{"label": "Stacked", "value": "stacked"},
                 {"label": "One axis (standardized)", "value": "overlay"}],
        value="stacked",
        className="checklist",
    ),

    html.Label("Time bins"),
    dcc.Dropdown(id="binning", options=[{"label": v, "value": k} for k, v in BIN_CHOICES.items()],
                 value="auto", clearable=False),

    html.Button("Download CSV", id="download-button", className="button"),
    dcc.Download(id="download"),
])

app.layout = html.Div(className="page", children=[
    dcc.Location(id="url"),
    dcc.Store(id="theme"),
    dcc.Store(id="view"),     # the zoomed-in time range
    dcc.Store(id="panning"),  # true while the pan tool is chosen
    dcc.Store(id="reload"),   # set to ask for a complete redraw
    dcc.Store(id="plot-id"),  # which entry of full_lines the plot was drawn from
    html.Main(className="plot-area", children=[
        dcc.Loading(dcc.Graph(id="plot", config={"displaylogo": False}), type="dot", delay_show=300),
        html.P(id="status", className="status"),
    ]),
    sidebar,
])


# ---------- Callbacks ----------

# Follow the operating system's light or dark setting.
clientside_callback(
    """() => window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'""",
    Output("theme", "data"),
    Input("url", "pathname"),
)


@app.callback(Output("obs", "options"), Output("obs", "value"), Input("program", "value"))
def update_observation_choices(program_id):
    if program_id is None:
        return [], []
    pairs = db.observations_and_visits(program_id)
    return sorted(pairs["obs_num"].unique().tolist()), []


@app.callback(Output("visit", "options"), Output("visit", "value"),
              Input("program", "value"), Input("obs", "value"))
def update_visit_choices(program_id, obs_nums):
    if program_id is None:
        return [], []
    pairs = db.observations_and_visits(program_id)
    if obs_nums:
        pairs = pairs[pairs["obs_num"].isin(obs_nums)]
    return sorted(pairs["visit"].unique().tolist()), []


@app.callback(
    Output("filters", "children"), Output("filter-numbers", "data"),
    Input("add-filter", "n_clicks"), Input({"type": "filter-remove", "index": ALL}, "n_clicks"),
    State("filter-numbers", "data"),
    prevent_initial_call=True,
)
def add_or_remove_filter(_add_clicks, _remove_clicks, filter_numbers):
    """Add a filter card, or remove the one whose Remove button was clicked."""
    cards = Patch()  # change only the affected card, so the others keep their settings
    if ctx.triggered_id == "add-filter":
        number = max(filter_numbers, default=0) + 1
        cards.append(filter_card(number))
        return cards, filter_numbers + [number]
    if not ctx.triggered[0]["value"]:  # a new Remove button appeared; nothing was clicked
        return no_update, no_update
    position = filter_numbers.index(ctx.triggered_id["index"])
    del cards[position]
    return cards, filter_numbers[:position] + filter_numbers[position + 1:]


@app.callback(
    Output({"type": "filter-slider", "index": MATCH}, "value"),
    Output({"type": "filter-smoothing", "index": MATCH}, "value"),
    Input({"type": "filter-slider", "index": MATCH}, "value"),
    Input({"type": "filter-smoothing", "index": MATCH}, "value"),
    prevent_initial_call=True,
)
def sync_smoothing(slider_seconds, typed_seconds):
    """Keep a filter's slider and its seconds box showing the same number.

    The box is what the plot reads, so typed values beyond the slider's range still work.
    """
    if ctx.triggered_id["type"] == "filter-slider":
        return no_update, slider_seconds
    if typed_seconds is None:  # box cleared or not a number
        return no_update, no_update
    return min(typed_seconds, MAX_SMOOTHING_SECONDS), no_update


@app.callback(
    Output("alarm-slider", "value"), Output("alarm-sigma", "value"),
    Input("alarm-slider", "value"), Input("alarm-sigma", "value"),
    prevent_initial_call=True,
)
def sync_alarm_sigma(slider_sigma, typed_sigma):
    """Keep the alarm slider and its box showing the same number (the plot reads the box)."""
    if ctx.triggered_id == "alarm-slider":
        return no_update, slider_sigma
    if typed_sigma is None:  # box cleared or not a valid number
        return no_update, no_update
    return min(typed_sigma, MAX_ALARM_SIGMA), no_update


def selected_bin_seconds(binning, program_id, obs_nums, visits):
    if binning == "auto":
        return db.auto_bin_seconds(program_id, obs_nums, visits)
    if binning == "raw":
        return None
    return int(binning)


# Remember the zoomed-in time range. Changing program forgets it (false).
clientside_callback(
    """(change, _program) => {
        if (dash_clientside.callback_context.triggered.some(t => t.prop_id === 'program.value')) return false;
        const key = Object.keys(change || {}).find(k => /^xaxis\\d*\\.(auto)?range/.test(k));
        if (!key) return dash_clientside.no_update;
        const axis = key.split('.')[0];
        if (change[axis + '.autorange']) return null;
        return change[axis + '.range'] || [change[axis + '.range[0]'], change[axis + '.range[1]']];
    }""",
    Output("view", "data"), Input("plot", "relayoutData"), Input("program", "value"),
)

# Panning moves through time only: a vertical drag would shift one panel and not the others.
clientside_callback(
    """(change, figure) => {
        if (!change || !change.dragmode) return [dash_clientside.no_update, dash_clientside.no_update];
        const panning = change.dragmode === 'pan', layout = {...figure.layout, dragmode: change.dragmode};
        for (const key of Object.keys(layout).filter(k => /^yaxis/.test(k) && k !== 'yaxis99' && layout[k].type !== 'category'))
            layout[key] = {...layout[key], fixedrange: panning};
        return [{...figure, layout}, panning];
    }""",
    Output("plot", "figure", allow_duplicate=True), Output("panning", "data"),
    Input("plot", "relayoutData"), State("plot", "figure"), prevent_initial_call=True,
)

full_lines = {}  # plot ID -> every point of its lines, for zooming in. Only the newest two are kept.


def view_in_mjd(view):
    """The zoomed-in time range from the browser as (start, end) in MJD, or None."""
    if not view:
        return None
    return tuple((pd.Timestamp(time) - pd.Timestamp(0)) / pd.Timedelta(days=1) + 40587 for time in view)


@app.callback(
    Output("plot", "figure", allow_duplicate=True), Output("reload", "data"),
    Input("view", "data"), State("plot-id", "data"), prevent_initial_call=True,
)
def redraw_zoomed(view, plot_id):
    """After zooming, draw the visible part again in as much detail as fits."""
    if view is False:
        return no_update, no_update  # a new program is loading
    if plot_id not in full_lines:
        return no_update, plot_id  # newer plots (in other tabs) took its place: load it again
    lines = full_lines[plot_id]
    if all(len(line["points"]) <= MAX_DRAWN_POINTS for line in lines):
        return no_update, no_update  # every point is already drawn
    patch = Patch()
    traces = [trace for line in lines for trace in line_traces(line, view_in_mjd(view))]
    for number, trace in enumerate(traces):
        for key, values in trace.items():
            patch["data"][number][key] = values
    return patch, no_update


@app.callback(
    Output("plot", "figure"), Output("status", "children"), Output("alarm-count", "children"),
    Output("plot-id", "data"),
    Input("program", "value"), Input("obs", "value"), Input("visit", "value"),
    Input("series", "value"), Input("mnemonics", "value"), Input("token", "value"),
    Input("layout", "value"), Input("binning", "value"), Input("theme", "data"),
    Input("alarms-on", "value"), Input("alarm-sigma", "value"), Input("ml-kinds", "value"),
    Input("ml-catalogs", "value"),
    Input({"type": "filter-series", "index": ALL}, "value"),
    Input({"type": "filter-smoothing", "index": ALL}, "value"), Input("reload", "data"),
    State({"type": "filter-series", "index": ALL}, "id"), State("view", "data"),
    State("panning", "data"),
)
def update_plot(program_id, obs_nums, visits, series_names, mnemonic_names, token,
                layout_mode, binning, theme, alarms_on, alarm_sigma, ml_kinds, ml_catalogs, filter_series, filter_smoothing, _reload,
                filter_ids, view, panning):
    theme = theme or "light"
    filters = [
        (filter_id["index"], names, smoothing or 0)
        for filter_id, names, smoothing in zip(filter_ids, filter_series, filter_smoothing)
        if names
    ]
    ticked = set(series_names or []) | set(mnemonic_names or [])
    # Load what's ticked plus whatever a filter fuses, in a fixed order.
    wanted = ticked | {name for _, names, _ in filters for name in names}
    series_to_load = [name for name in db.SERIES if name in wanted]
    mnemonics_to_load = [name for name in MNEMONICS if name in wanted]
    if program_id is None:
        return message_figure("No programs in the database yet.", theme), "", "", None
    if not series_to_load and not mnemonics_to_load:
        return message_figure("Choose something to plot on the right.", theme), "", "", None

    try:
        bin_seconds = selected_bin_seconds(binning, program_id, obs_nums, visits)
        data = db.time_series(series_to_load, program_id, obs_nums, visits, bin_seconds)
    except (db.psycopg.errors.IoError, db.psycopg.errors.UndefinedFile):
        return message_figure("Can't read this program's fits. Is the external drive connected?", theme), "", "", None
    if data.empty:
        return message_figure("No data for this selection.", theme), "", "", None
    # Only programs loaded with load_database.py have photometry: skip its empty panel.
    no_flux = "flux" in series_to_load and data["flux"].isna().all()
    if no_flux:
        series_to_load.remove("flux")
        if not series_to_load and not mnemonics_to_load:
            return message_figure("This program has no optimized flux. Choose another series.", theme), "", "", None

    observation_windows = {
        obs: (obs_data["time_mjd"].min(), obs_data["time_mjd"].max())
        for obs, obs_data in data.groupby("obs_num")
    }
    mnemonic_lines, mnemonic_spans, errors = load_mnemonics(
        mnemonics_to_load, observation_windows, token, bin_seconds
    )
    points_of = {name: points_of_series(data, name) for name in series_to_load} | mnemonic_lines
    shown_points = {name: points for name, points in points_of.items() if name in ticked}

    resolution = "every frame" if bin_seconds is None else f"{bin_seconds} s bins"
    status = f"Program {program_id} · {data['file_id'].nunique()} files · {len(data):,} points ({resolution})"
    for name, spans in mnemonic_spans.items():
        status += f" · {MNEMONICS[name][0]}: {len(spans)} events"

    # Each Kalman filter fuses its series into one line, in the units of the first.
    fused_lines = []
    for number, names, smoothing in filters:
        names = [name for name in names if name in points_of]  # skips mnemonics that failed to load
        if not names:
            continue
        fused_points, correlations = fuse_series(names, points_of, smoothing)
        fused_lines.append({"number": number, "names": names, "points": fused_points,
                            "reference": points_of[names[0]]})
        status += f" · Filter {number}: {len(names)} series, {smoothing:g} s smoothing"
        for name, correlation in correlations.items():
            if correlation is None or correlation < WEAK_CORRELATION:
                errors.append(f"{series_label(name)} adds little to filter {number}"
                              + (f" (|r| = {correlation:.2f} with {series_label(names[0])} within files)"
                                 if correlation is not None else " (no overlapping data)"))
    # Alarms always use every frame, so the count doesn't depend on the time bins.
    alarms, alarm_count = [], ""
    if alarms_on:
        alarm_sigma = alarm_sigma or DEFAULT_ALARM_SIGMA  # box cleared
        frames = jitter_frames(program_id, tuple(obs_nums or []), tuple(visits or []), db.data_version())
        alarms = anomaly.detect(frames, alarm_sigma)
        alarm_count = [html.Span(f"{len(alarms):,}", className="alarm-number"),
                       f" alarm{'' if len(alarms) == 1 else 's'} above {alarm_sigma:g}σ"]

    event_tracks = {MNEMONICS[name][0]: (spans, THEMES[theme]["muted"], False) for name, spans in mnemonic_spans.items()}
    if ml_kinds:
        found = {table: db.ml_anomalies(table, program_id, obs_nums, visits) for table in db.ML_CATALOGS if table in ml_catalogs}
        for kind in (kind for kind in ML_KINDS if kind in ml_kinds):
            for table, events in found.items():
                spans = events.loc[events["kind"] == kind, ["start_mjd", "end_mjd", "confidence"]].to_numpy()
                trained_on = "my labels" if table == "ml_anomaly_labels" else "simulated"
                event_tracks[f"{kind.capitalize()}, {trained_on} ({len(spans):,})"] = (
                    spans, SERIES_COLORS[theme][ML_KINDS[kind]], True)

    if no_flux:
        errors.append("No optimized flux for this program")
    if errors:
        status += " · " + "; ".join(errors)
    view = view_in_mjd(view)
    if view and not data["time_mjd"].between(*view).any():
        view = None  # zoomed in on another program or observation
    figure, lines = build_figure(data, shown_points, fused_lines, event_tracks, alarms, layout_mode, theme, view)
    figure.update_layout(uirevision=str(program_id))  # keep the zoom until the program changes
    if view:  # a newly added panel doesn't know the zoom yet
        figure.update_xaxes(range=[mjd_to_utc(time) for time in view])
    if panning:
        figure.update_layout(dragmode="pan")
        figure.update_yaxes(fixedrange=True)
    if any(len(line["points"]) > MAX_DRAWN_POINTS for line in lines):
        status += " · zoom in for full detail"
    plot_id = uuid.uuid4().hex
    full_lines[plot_id] = lines
    for old in list(full_lines)[:-2]:
        full_lines.pop(old, None)
    return figure, status, alarm_count, plot_id


@app.callback(
    Output("download", "data"),
    Input("download-button", "n_clicks"),
    State("program", "value"), State("obs", "value"), State("visit", "value"),
    State("series", "value"), State("binning", "value"),
    prevent_initial_call=True,
)
def download_csv(_clicks, program_id, obs_nums, visits, series_names, binning):
    series_names = [name for name in db.SERIES if name in (series_names or [])]
    bin_seconds = selected_bin_seconds(binning, program_id, obs_nums, visits)
    data = db.time_series(series_names, program_id, obs_nums, visits, bin_seconds)
    return dcc.send_data_frame(data.to_csv, f"spelunker_pid{program_id}.csv", index=False)


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
