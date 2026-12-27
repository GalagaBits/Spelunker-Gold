"""The plots on the left, drawn by Plotly.

Plotly is written in JavaScript, so the plots are a small web page inside the window. It comes
from this computer, not from the internet. The work is divided like this:

    plots.py    chooses what to draw, and which points
    plots.js    tells Plotly how to draw it, and tells us what the user does

Python calls the functions in plots.js with call(). plots.js calls the functions of Bridge.
"""
import base64
import json
from pathlib import Path

import numpy as np
import plotly
from numba import njit
from PySide6.QtCore import QObject, Qt, QUrl, Signal, Slot
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QFileDialog

from spelunker_gold.visit import SECOND

HERE = Path(__file__).parent
PLOTLY = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
GROUPS = 3000  # about twice as many as the plots are wide, because we also draw outside the view


@njit(cache=True, nogil=True)
def thin_out(values, file_number, first, end, group_size):
    """Choose which frames to draw. This is NOT averaging: of every group of frames, it keeps
    the lowest and the highest. So a spike never disappears, and zoomed in, every frame is drawn."""
    chosen = np.empty(2 * (end - first), np.int64)
    count, start = 0, first
    while start < end:
        lowest = highest = start
        i = start
        # A group never continues into the next file.
        while i < end and i < start + group_size and file_number[i] == file_number[start]:
            if values[i] < values[lowest] or np.isnan(values[lowest]):
                lowest = i
            if values[i] > values[highest] or np.isnan(values[highest]):
                highest = i
            i += 1
        chosen[count] = min(lowest, highest)
        count += 1
        if lowest != highest:
            chosen[count] = max(lowest, highest)
            count += 1
        start = i
    return chosen[:count]


def summarize(values):
    """What we need to know to draw a series:

    height  the lowest and highest value to show: the middle 99%, so that one bad fit can't
            flatten the plot, and a little extra space
    digits  how many digits to write, so that a thousandth of that height is still visible
    middle  the median
    spread  how much the values usually vary. For ordinary noise, it equals the standard deviation.
    """
    good = values[np.isfinite(values)]
    if len(good) == 0:
        return {"height": [0, 1], "digits": 6, "middle": 0, "spread": 1}
    low, quarter, middle, three_quarters, high = np.quantile(good, [0.005, 0.25, 0.5, 0.75, 0.995])
    space = 0.1 * (high - low) or 1
    height = [float(low - space), float(high + space)]
    largest = np.abs(good).max()
    digits = int(np.ceil(np.log10(largest / (height[1] - height[0])))) + 3 if largest else 6
    return {"height": height, "digits": max(6, digits), "middle": float(middle),
            "spread": float(three_quarters - quarter) / 1.349 or 1}


def pack(numbers):
    """Pack numbers as text in the way that Plotly can read. Much faster than writing them out."""
    return {"dtype": "f8", "bdata": base64.b64encode(np.asarray(numbers, "<f8").tobytes()).decode()}


class Series:
    """One line to draw, with all its frames."""

    def __init__(self, name, color, time, values, file_number):
        self.name, self.color, self.time, self.values = name, color, time, values
        self.file_number = file_number
        self.about = None  # what summarize() found. show_series fills this in.

    def part(self, start, end, combined):
        """The points to draw between two times. "centre" is what the plus and minus buttons
        zoom in on: the middle of what is visible."""
        # Also take half a screen on both sides, so there is something to see while moving.
        extra = (end - start) / 2
        first = max(np.searchsorted(self.time, start - extra) - 1, 0)
        last = min(np.searchsorted(self.time, end + extra) + 1, len(self.time))
        if last <= first:
            return {"x": pack([]), "y": pack([]), "centre": self.about["middle"]}
        size = int(np.ceil((last - first) / GROUPS))
        chosen = thin_out(self.values, self.file_number, first, last, size)

        time, values = self.time[chosen], self.values[chosen]
        visible = values[(time >= start) & (time <= end) & np.isfinite(values)]
        centre = float(np.median(visible)) if len(visible) else self.about["middle"]
        if combined:  # so that series with different units fit on one axis
            values = (values - self.about["middle"]) / self.about["spread"]

        # An empty point ends the line, so that it doesn't bridge the gap to the next file.
        new_file = np.flatnonzero(np.diff(self.file_number[chosen])) + 1
        return {"x": pack(np.insert(time, new_file, np.nan)),
                "y": pack(np.insert(values, new_file, np.nan)), "centre": centre}

    def value_at(self, time):
        """The value in the current frame, as text."""
        i = int(np.clip(np.searchsorted(self.time, time - 0.001 * SECOND), 0, len(self.time) - 1))
        near = abs(self.time[i] - time) < 60 * SECOND and np.isfinite(self.values[i])
        return f"{self.values[i]:.{self.about['digits']}g}" if near else "–"


class Bridge(QObject):
    """What plots.js can call. @Slot makes a function visible to JavaScript."""
    zoomed, clicked, whole = Signal(float, float), Signal(float), Signal()

    @Slot(float, float)
    def on_zoom(self, start, end):
        self.zoomed.emit(start, end)

    @Slot(float)
    def on_click(self, time):
        self.clicked.emit(time)

    @Slot()
    def on_whole(self):
        self.whole.emit()


class Page(QWebEnginePage):
    """Writes the errors of plots.js to the terminal, so that they don't go unnoticed."""

    def javaScriptConsoleMessage(self, level, message, line, source):
        if level == QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel:
            print(f"plots.js, line {line}: {message}")


class TimePlots(QWebEngineView):
    clicked = Signal(float)  # the time that was clicked (MJD)

    def __init__(self):
        super().__init__()
        self.series, self.whole, self.now = [], (0, 1), None
        self.now_visible = (0, 1)  # the start and end of the visible part
        self.known = {}            # what summarize() found for every series, because it takes time
        self.combined = False      # all lines in one plot?
        self.ready, self.waiting = False, []

        self.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        self.profile = QWebEngineProfile(self)  # without a name: it keeps nothing on the disk
        self.profile.downloadRequested.connect(self.save_picture)
        page = Page(self.profile, self)
        self.bridge, channel = Bridge(), QWebChannel(page)
        channel.registerObject("bridge", self.bridge)
        page.setWebChannel(channel)
        self.setPage(page)
        self.bridge.zoomed.connect(self.set_zoom)
        self.bridge.clicked.connect(self.clicked)
        self.bridge.whole.connect(self.show_all)

        self.loadFinished.connect(self.on_loaded)
        html = (HERE / "plots.html").read_text().replace("PLOTLY", QUrl.fromLocalFile(str(PLOTLY)).toString())
        self.setHtml(html, QUrl.fromLocalFile(f"{HERE}/"))

    def on_loaded(self, _):
        self.ready = True
        for text in self.waiting:
            self.page().runJavaScript(text)
        self.waiting = []

    def call(self, function, *values):
        """Call a function in plots.js. Before the page is ready, calls have to wait."""
        text = f"{function}({', '.join(json.dumps(value) for value in values)})"
        if self.ready:
            self.page().runJavaScript(text)
        else:
            self.waiting.append(text)

    def show_series(self, series, rows, bands, whole, dark, combined, keep_zoom):
        """Make all plots.

        series  a list of (name, color, time, values, file number)
        rows    the event rows at the top: a list of (name, color, spans)
        bands   what to mark in every plot: a list of (color, opacity, spans)
        whole   the start and end of the visit
        combined  True: all lines in one plot. False: a plot for every line.
        """
        if not keep_zoom:  # this is a new visit
            self.known, self.now_visible = {}, whole
        self.whole, self.combined = whole, combined
        self.series = [Series(*one) for one in series]
        for one in self.series:
            if one.name not in self.known:
                self.known[one.name] = summarize(one.values)
            one.about = self.known[one.name]

        spans = lambda pairs: [[float(start), float(end)] for start, end in pairs]
        self.call("drawPlots", {
            "series": [{"name": one.name, "color": one.color, "height": one.about["height"],
                        "digits": one.about["digits"]}
                       for one in self.series],
            "rows": [{"name": name, "color": color, "spans": spans(pairs)} for name, color, pairs in rows],
            "bands": [{"color": color, "opacity": opacity, "spans": spans(pairs)}
                      for color, opacity, pairs in bands],
            "visit": f"{whole[0]}",  # when this changes, Plotly forgets the user's zoom
            "dark": dark,
            "combined": combined,
        }, self.part())
        if self.now is not None:
            self.move_marker(self.now)

    def part(self):
        """Everything that is needed to draw the visible part."""
        start, end = (float(time) for time in self.now_visible)
        return {"zoom": [start, end], "lines": [one.part(start, end, self.combined) for one in self.series]}

    def zoom(self):
        return self.now_visible

    def set_zoom(self, start, end):
        # Not smaller than half a second, and not further out than 2 minutes around the visit
        start, end = max(start, self.whole[0] - 120 * SECOND), min(end, self.whole[1] + 120 * SECOND)
        if end - start < 0.5 * SECOND:
            middle = (start + end) / 2
            start, end = middle - 0.25 * SECOND, middle + 0.25 * SECOND
        self.now_visible = (start, end)
        self.call("showPart", self.part(), False)

    def show_all(self):
        """Show the whole visit, and give every plot its usual height scale again."""
        self.now_visible = self.whole
        self.call("showPart", self.part(), True)

    def move_marker(self, time, follow=False):
        """Move the line that shows the current frame. "follow" keeps it in view."""
        self.now = time
        start, end = self.zoom()
        if follow and not start <= time <= end:
            self.set_zoom(time, time + end - start)
        self.call("moveMarker", float(time), [one.value_at(time) for one in self.series])

    def save_picture(self, download):
        """The camera button: ask where to save the picture."""
        path, _ = QFileDialog.getSaveFileName(self, "Save picture", "plots.png", "PNG (*.png)")
        if path:
            download.setDownloadDirectory(str(Path(path).parent))
            download.setDownloadFileName(Path(path).name)
            download.accept()
