"""Spelunker Gold explorer: search the guide star database and plot any part of it.

Run:  python app.py   then open http://127.0.0.1:8050
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, clientside_callback, dcc, html
from plotly.subplots import make_subplots

import db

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


def short_label(series_name):
    """'Amplitude (counts)' -> 'Amplitude'."""
    return db.SERIES[series_name][1].split(" (")[0]


def break_lines_between_files(data):
    """Insert an empty row wherever the file changes, so lines don't bridge gaps."""
    empty_row = pd.DataFrame({"time_mjd": [np.nan]})
    pieces = []
    for _, file_data in data.groupby("file_id", sort=False):
        pieces += [file_data, empty_row]
    return pd.concat(pieces, ignore_index=True)


def message_figure(text, theme):
    colors = THEMES[theme]
    figure = go.Figure()
    figure.add_annotation(text=text, showarrow=False, font={"color": colors["muted"], "size": 14})
    figure.update_layout(
        paper_bgcolor=colors["background"], plot_bgcolor=colors["background"],
        xaxis={"visible": False}, yaxis={"visible": False}, height=400,
    )
    return figure


def build_figure(data, series_names, layout_mode, theme):
    colors = THEMES[theme]
    color_of = dict(zip(db.SERIES, SERIES_COLORS[theme]))
    data = break_lines_between_files(data)

    if layout_mode == "stacked":
        # One panel per parameter, sharing the time axis.
        figure = make_subplots(
            rows=len(series_names), cols=1, shared_xaxes=True, vertical_spacing=0.03,
        )
        for row, name in enumerate(series_names, start=1):
            figure.add_trace(
                go.Scattergl(
                    x=data["time_mjd"], y=data[name], name=short_label(name),
                    mode="lines", line={"width": 1.25, "color": color_of[name]},
                ),
                row=row, col=1,
            )
            figure.update_yaxes(title_text=db.SERIES[name][1], row=row, col=1)
        figure.update_xaxes(title_text="Time (MJD)", row=len(series_names), col=1)
        height = max(400, PANEL_HEIGHT * len(series_names))
        show_legend = False
    else:
        # All parameters on one axis, each standardized: (value - median) / std dev.
        figure = go.Figure()
        for name in series_names:
            values = data[name]
            standardized = (values - values.median()) / values.std()
            figure.add_trace(
                go.Scattergl(
                    x=data["time_mjd"], y=standardized, name=short_label(name),
                    mode="lines", line={"width": 1.25, "color": color_of[name]},
                )
            )
        figure.update_yaxes(title_text="Standardized (σ from median)")
        figure.update_xaxes(title_text="Time (MJD)")
        height = 560
        show_legend = len(series_names) > 1

    figure.update_xaxes(showgrid=False, linecolor=colors["grid"], tickformat=".4f",
                        showspikes=True, spikemode="across", spikethickness=1,
                        spikecolor=colors["muted"], spikedash="solid")
    figure.update_yaxes(gridcolor=colors["grid"], zeroline=False, title_font={"size": 12})
    figure.update_layout(
        height=height,
        margin={"l": 70, "r": 20, "t": 20, "b": 50},
        paper_bgcolor=colors["background"],
        plot_bgcolor=colors["background"],
        font={"family": "-apple-system, system-ui, sans-serif", "color": colors["text"], "size": 12},
        hovermode="x unified",
        hoversubplots="axis",
        showlegend=show_legend,
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        uirevision="keep-zoom",  # keep the zoom when the plot is redrawn
    )
    return figure


# ---------- Page layout ----------

app = Dash(__name__, title="Spelunker Gold")

program_choices = db.program_ids()

sidebar = html.Aside(className="sidebar", children=[
    html.H1("Spelunker Gold"),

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
    html.Main(className="plot-area", children=[
        dcc.Graph(id="plot", config={"displaylogo": False}),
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


def selected_bin_seconds(binning, program_id, obs_nums, visits):
    if binning == "auto":
        return db.auto_bin_seconds(program_id, obs_nums, visits)
    if binning == "raw":
        return None
    return int(binning)


@app.callback(
    Output("plot", "figure"), Output("status", "children"),
    Input("program", "value"), Input("obs", "value"), Input("visit", "value"),
    Input("series", "value"), Input("layout", "value"), Input("binning", "value"),
    Input("theme", "data"),
)
def update_plot(program_id, obs_nums, visits, series_names, layout_mode, binning, theme):
    theme = theme or "light"
    if program_id is None:
        return message_figure("No programs in the database yet.", theme), ""
    if not series_names:
        return message_figure("Choose a parameter under Overlay.", theme), ""

    series_names = [name for name in db.SERIES if name in series_names]  # keep a fixed order
    bin_seconds = selected_bin_seconds(binning, program_id, obs_nums, visits)
    data = db.time_series(series_names, program_id, obs_nums, visits, bin_seconds)
    if data.empty:
        return message_figure("No data for this selection.", theme), ""

    resolution = "every frame" if bin_seconds is None else f"{bin_seconds} s bins"
    status = f"Program {program_id} · {data['file_id'].nunique()} files · {len(data):,} points ({resolution})"
    return build_figure(data, series_names, layout_mode, theme), status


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
