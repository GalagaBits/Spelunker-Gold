"""The plots on the left: one below the other, all with the same time axis.

Scroll to zoom in time, drag to move, and click to choose a frame. Scroll or drag on the
numbers at the left of a plot to change its height scale.
"""
import numpy as np
import pyqtgraph as pg
from numba import njit
from PySide6.QtCore import QRectF, Qt, QTimer, Signal

from spelunker_gold.visit import SECOND

GROUPS = 3000          # about as many as a screen is wide
PLOT_HEIGHT = 58       # the least height of a plot, in pixels
ROW_HEIGHT = 17        # the height of a row with events
NAME_WIDTH = 125       # the column with the names and the current values
AXIS_WIDTH = 55        # the numbers next to it. The same for all plots, so that they line up.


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


class PlainAxis(pg.AxisItem):
    """An axis that writes numbers in full, with as many decimals as the zoom needs.

    pyqtgraph itself would write every MJD of a visit as 60067.9.
    """

    def tickStrings(self, values, scale, spacing):
        decimals = max(0, int(np.ceil(-np.log10(spacing * 1.001))))
        return [f"{value:.{decimals}f}" for value in values]


class TimeView(pg.ViewBox):
    """The area of one plot. Scrolling and dragging change only the time, not the height."""

    def wheelEvent(self, event, axis=None):
        super().wheelEvent(event, axis=0 if axis is None else axis)

    def mouseDragEvent(self, event, axis=None):
        super().mouseDragEvent(event, axis=0 if axis is None else axis)


class Marks(pg.GraphicsObject):
    """Colored bands behind the data: one for every (start, end). Very short ones become lines."""

    def __init__(self, spans, color, opacity=1.0, bottom=None, top=None):
        super().__init__()
        self.spans = np.array(spans, float).reshape(-1, 2)
        self.color = pg.mkColor(color)
        self.color.setAlphaF(opacity)
        self.bottom, self.top = bottom, top  # None means: the full height of the plot
        self.setZValue(-10)  # behind the data

    def viewTransformChanged(self):
        self.prepareGeometryChange()  # our size depends on what is visible

    def boundingRect(self):
        view = self.getViewBox()
        return view.viewRect() if view else QRectF()

    def paint(self, painter, *_):
        view = self.boundingRect()
        pixel = view.width() / max(self.getViewBox().width(), 1)
        starts, ends = self.spans.T
        visible = (ends >= view.left()) & (starts <= view.right())
        starts, ends = starts[visible], np.maximum(ends[visible], starts[visible] + 1.5 * pixel)

        # Marks that fall on the same pixel look like one, so draw only one of them.
        short = ends - starts < 3 * pixel
        _, first = np.unique(np.round(starts[short] / pixel), return_index=True)
        starts = np.r_[starts[short][first], starts[~short]]
        ends = np.r_[ends[short][first], ends[~short]]

        bottom = view.top() if self.bottom is None else self.bottom
        top = view.bottom() if self.top is None else self.top
        for start, end in zip(starts, ends):
            painter.fillRect(QRectF(start, bottom, end - start, top - bottom), self.color)


def usual_range(values):
    """The lowest and highest value to show: the middle 99%, so that one bad fit can't flatten
    the plot, and a little extra space."""
    good = values[np.isfinite(values)]
    low, high = np.quantile(good, [0.005, 0.995]) if len(good) else (0, 1)
    space = 0.1 * (high - low) or 1
    return low - space, high + space


class Line:
    """One series in its own plot. Its name and its value in the current frame are at the left."""

    def __init__(self, plot, label, height, name, color, time, values, file_number, text_color):
        self.time, self.values, self.file_number = time, values, file_number
        self.curve = pg.PlotCurveItem(pen=pg.mkPen(color, width=1), skipFiniteCheck=True)
        self.marker = pg.InfiniteLine(pen=pg.mkPen(text_color, width=1))
        self.marker.setZValue(10)
        self.plot, self.label, self.name, self.color = plot, label, name, color
        plot.addItem(self.curve)
        plot.addItem(self.marker)
        plot.setYRange(*height, padding=0)
        self.show_value("")

    def show_value(self, text):
        self.label.setText(f"<span style='color:{self.color}'><b>{self.name}</b><br>{text}</span>")

    def draw(self, start, end):
        """Draw the part between two times."""
        # One frame extra on both sides, so that the line continues to the edge.
        first = max(np.searchsorted(self.time, start) - 1, 0)
        last = min(np.searchsorted(self.time, end) + 1, len(self.time))
        if last <= first:
            self.curve.setData([], [])
            return
        size = int(np.ceil((last - first) / GROUPS))
        chosen = thin_out(self.values, self.file_number, first, last, size)
        values, files = self.values[chosen], self.file_number[chosen]

        # Connect a point to the next one if both have a value and are in the same file.
        good = np.isfinite(values)
        connect = np.zeros(len(chosen), np.int32)
        connect[:-1] = good[:-1] & good[1:] & (files[:-1] == files[1:])
        self.curve.setData(self.time[chosen], np.where(good, values, 0), connect=connect)

    def move_marker(self, time):
        self.marker.setValue(time)
        i = int(np.clip(np.searchsorted(self.time, time - 0.001 * SECOND), 0, len(self.time) - 1))
        near = abs(self.time[i] - time) < 60 * SECOND and np.isfinite(self.values[i])
        self.show_value(f"{self.values[i]:.6g}" if near else "–")


class TimePlots(pg.GraphicsLayoutWidget):
    clicked = Signal(float)  # the time that was clicked (MJD)

    def __init__(self):
        super().__init__()
        self.lines, self.first, self.whole, self.now = [], None, (0, 1), None
        self.heights = {}  # the usual range of every series, because finding it takes time
        self.ci.layout.setHorizontalSpacing(0)  # so that the event rows line up with the plots
        self.scene().sigMouseClicked.connect(self.on_click)
        # Drawing again after every tiny movement would be too much, so wait a moment.
        self.timer = QTimer(self, singleShot=True, interval=10, timeout=self.draw_lines)

    def show_series(self, series, rows, bands, whole, dark, keep_zoom):
        """Make all plots.

        series  a list of (name, color, time, values, file number)
        rows    the event rows at the top: a list of (name, color, spans)
        bands   what to mark in every plot: a list of (color, opacity, spans)
        whole   the start and end of the visit
        """
        zoom = self.zoom() if keep_zoom and self.first is not None else whole
        text = "#efefef" if dark else "#191919"
        self.setBackground("#000000" if dark else "#ffffff")
        self.clear()
        if not keep_zoom:
            self.heights = {}  # this is a new visit
        self.lines, self.first, self.whole = [], None, whole

        if rows:
            plot = self.add_plot(text, column=0, columns=2)
            plot.setFixedHeight(ROW_HEIGHT * len(rows) + 6)
            plot.setYRange(0, len(rows), padding=0)
            plot.setMouseEnabled(y=False)
            names = []
            for number, (name, color, spans) in enumerate(reversed(rows)):
                plot.addItem(Marks(spans, color, bottom=number + 0.15, top=number + 0.85))
                names.append((number + 0.5, name))
            left = plot.getAxis("left")
            left.setTicks([names])
            left.setPen(None)  # no line, only the names
            left.setTextPen(text)
            left.setStyle(tickLength=0)
            left.setWidth(NAME_WIDTH + AXIS_WIDTH)

        for name, color, time, values, file_number in series:
            plot = self.add_plot(text)
            plot.showGrid(y=True, alpha=0.15)
            for band_color, opacity, spans in bands:
                plot.addItem(Marks(spans, band_color, opacity))
            label = self.addLabel("", row=self.row, col=0, justify="right")
            label.setFixedWidth(NAME_WIDTH)
            if name not in self.heights:
                self.heights[name] = usual_range(values)
            self.lines.append(Line(plot, label, self.heights[name], name, color, time, values, file_number, text))

        if self.first is None:
            return
        # Only the last plot shows the time.
        plot.showAxis("bottom")
        plot.getAxis("bottom").setTextPen(text)
        plot.getAxis("bottom").enableAutoSIPrefix(False)  # write 60067.87, not 60.06787 thousand
        plot.setLabel("bottom", "Time (MJD)")

        self.setMinimumHeight(PLOT_HEIGHT * len(self.lines) + ROW_HEIGHT * len(rows) + 60)
        self.first.vb.setLimits(xMin=whole[0] - 120 * SECOND, xMax=whole[1] + 120 * SECOND, minXRange=0.5 * SECOND)
        self.first.vb.sigXRangeChanged.connect(lambda *_: self.timer.start())
        self.set_zoom(*zoom)
        self.draw_lines()
        if self.now is not None:
            self.move_marker(self.now)

    def add_plot(self, text_color, column=1, columns=1):
        """Add an empty plot below the others."""
        self.row = self.ci.layout.rowCount()
        plot = self.addPlot(row=self.row, col=column, colspan=columns, viewBox=TimeView(),
                            axisItems={side: PlainAxis(side) for side in ("left", "bottom")})
        plot.hideButtons()
        plot.setMenuEnabled(False)
        plot.hideAxis("bottom")
        left = plot.getAxis("left")
        left.setWidth(AXIS_WIDTH)
        left.setTextPen(text_color)
        left.enableAutoSIPrefix(False)
        plot.vb.disableAutoRange()
        if self.first is None:
            self.first = plot
        else:
            plot.setXLink(self.first)
        return plot

    def zoom(self):
        return tuple(self.first.vb.viewRange()[0])

    def set_zoom(self, start, end):
        if self.first is not None:
            self.first.setXRange(start, end, padding=0)

    def show_all(self):
        self.set_zoom(*self.whole)

    def draw_lines(self):
        if self.first is not None:
            for line in self.lines:
                line.draw(*self.zoom())

    def move_marker(self, time, follow=False):
        """Move the line that shows the current frame. "follow" keeps it in view."""
        self.now = time
        for line in self.lines:
            line.move_marker(time)
        if follow and self.first is not None:
            start, end = self.zoom()
            if not start <= time <= end:
                self.set_zoom(time, time + end - start)

    def on_click(self, event):
        if self.first is None or event.button() != Qt.MouseButton.LeftButton:
            return
        if event.double():
            self.show_all()
        else:
            self.clicked.emit(self.first.vb.mapSceneToView(event.scenePos()).x())
