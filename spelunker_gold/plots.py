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


def usual_range(values):
    """The lowest and highest value to show: the middle 99%, so that one bad fit can't flatten
    the plot, and a little extra space."""
    good = values[np.isfinite(values)]
    low, high = np.quantile(good, [0.005, 0.995]) if len(good) else (0, 1)
    space = 0.1 * (high - low) or 1
    return [float(low - space), float(high + space)]


def pack(numbers):
    """Pack numbers as text in the way that Plotly can read. Much faster than writing them out."""
    return {"dtype": "f8", "bdata": base64.b64encode(np.asarray(numbers, "<f8").tobytes()).decode()}


def digits_needed(values, height):
    """How many digits to write, so that a thousandth of the plot's height is still visible."""
    low, high = height
    largest = np.nanmax(np.abs(values)) if np.isfinite(values).any() else 0
    return max(6, int(np.ceil(np.log10(largest / (high - low)))) + 3) if largest else 6


class Series:
    """One line to draw, with all its frames."""

    def __init__(self, name, color, time, values, file_number):
        self.name, self.color, self.time, self.values = name, color, time, values
        self.file_number = file_number
        self.height, self.digits = None, 6  # show_series fills these in

    def part(self, start, end):
        """The points to draw between two times."""
        # Also take half a screen on both sides, so there is something to see while moving.
        extra = (end - start) / 2
        first = max(np.searchsorted(self.time, start - extra) - 1, 0)
        last = min(np.searchsorted(self.time, end + extra) + 1, len(self.time))
        if last <= first:
            return {"x": pack([]), "y": pack([])}
        size = int(np.ceil((last - first) / GROUPS))
        chosen = thin_out(self.values, self.file_number, first, last, size)

        # An empty point ends the line, so that it doesn't bridge the gap to the next file.
        new_file = np.flatnonzero(np.diff(self.file_number[chosen])) + 1
        return {"x": pack(np.insert(self.time[chosen], new_file, np.nan)),
                "y": pack(np.insert(self.values[chosen], new_file, np.nan))}

    def value_at(self, time):
        """The value in the current frame, as text."""
        i = int(np.clip(np.searchsorted(self.time, time - 0.001 * SECOND), 0, len(self.time) - 1))
        near = abs(self.time[i] - time) < 60 * SECOND and np.isfinite(self.values[i])
        return f"{self.values[i]:.{self.digits}g}" if near else "–"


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
        self.heights = {}          # the usual range and digits of every series, because finding them takes time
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

    def show_series(self, series, rows, bands, whole, dark, keep_zoom):
        """Make all plots.

        series  a list of (name, color, time, values, file number)
        rows    the event rows at the top: a list of (name, color, spans)
        bands   what to mark in every plot: a list of (color, opacity, spans)
        whole   the start and end of the visit
        """
        if not keep_zoom:  # this is a new visit
            self.heights, self.now_visible = {}, whole
        self.whole = whole
        self.series = [Series(*one) for one in series]
        for one in self.series:
            if one.name not in self.heights:
                height = usual_range(one.values)
                self.heights[one.name] = height, digits_needed(one.values, height)
            one.height, one.digits = self.heights[one.name]

        spans = lambda pairs: [[float(start), float(end)] for start, end in pairs]
        self.call("drawPlots", {
            "series": [{"name": one.name, "color": one.color, "height": one.height, "digits": one.digits}
                       for one in self.series],
            "rows": [{"name": name, "color": color, "spans": spans(pairs)} for name, color, pairs in rows],
            "bands": [{"color": color, "opacity": opacity, "spans": spans(pairs)}
                      for color, opacity, pairs in bands],
            "visit": f"{whole[0]}",  # when this changes, Plotly forgets the user's zoom
            "dark": dark,
        }, self.part())
        if self.now is not None:
            self.move_marker(self.now)

    def part(self):
        """Everything that is needed to draw the visible part."""
        start, end = (float(time) for time in self.now_visible)
        return {"zoom": [start, end], "lines": [one.part(start, end) for one in self.series]}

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
