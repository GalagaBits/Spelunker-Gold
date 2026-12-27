"""The window with the merged identification images. pyqtgraph draws it, so that you can move and zoom smoothly."""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QToolButton,
                               QVBoxLayout, QWidget)

# The colors in dark mode and in light mode
DARK = {"background": "#000000", "text": "#efefef", "marks": "#7fd4ff", "label": (0, 0, 0, 150),
        "buttons": "rgba(40, 40, 40, 210)", "hover": "#606060", "chosen": "#2f7fae"}
LIGHT = {"background": "#ffffff", "text": "#191919", "marks": "#1c8fe3", "label": (255, 255, 255, 200),
         "buttons": "rgba(235, 235, 235, 225)", "hover": "#c4c4c4", "chosen": "#8fcdf5"}
ROOM = 250  # empty space around everything, in pixels

# The distances between ticks to choose from: for RA in seconds of time, for Dec in arcseconds
RA_STEPS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1800, 3600]
DEC_STEPS = [0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1800, 3600]

# The drawings on the buttons are Plotly's, so that they look the same as in the main window: width and SVG path
ICONS = {
    "zoom": (1000, "m1000-25l-250 251c40 63 63 138 63 218 0 224-182 406-407 406-224 0-406-182-406-406s183-406 407-406"
                   "c80 0 155 22 218 62l250-250 125 125z m-812 250l0 438 437 0 0-438-437 0z m62 375l313 0 0-312-313 0"
                   " 0 312z"),
    "pan": (1000, "m1000 350l-187 188 0-125-250 0 0 250 125 0-188 187-187-187 125 0 0-250-250 0 0 125-188-188 186-187"
                  " 0 125 252 0 0-250-125 0 187-188 188 188-125 0 0 250 250 0 0-126 187 188z"),
    "plus": (875, "m1 787l0-875 875 0 0 875-875 0z m687-500l-187 0 0-187-125 0 0 187-188 0 0 125 188 0 0 187 125 0"
                  " 0-187 187 0 0-125z"),
    "minus": (875, "m0 788l0-876 875 0 0 876-875 0z m688-500l-500 0 0 125 500 0 0-125z"),
    "home": (929, "m786 296v-267q0-15-11-26t-25-10h-214v214h-143v-214h-214q-15 0-25 10t-11 26v267q0 1 0 2t0 2l321 264"
                  " 321-264q1-1 1-4z m124 39l-34-41q-5-5-12-6h-2q-7 0-12 3l-386 322-386-322q-7-4-13-4-7 2-12 7l-35 41"
                  "q-4 5-3 13t6 12l401 334q18 15 42 15t43-15l136-114v109q0 8 5 13t13 5h107q8 0 13-5t5-13v-227l122-102"
                  "q5-5 6-12t-4-13z"),
}


def in_sixties(value, step, signs):
    """Write a number of seconds as, for example, 5h23m30s or -69°30'00"."""
    digits = 1 if step < 1 else 0
    total = round(abs(value), digits)
    first, rest = divmod(total, 3600)
    minutes, seconds = divmod(rest, 60)
    minus = "-" if value < 0 else ""
    return f"{minus}{first:.0f}{signs[0]}{minutes:02.0f}{signs[1]}{seconds:0{2 + 2 * digits}.{digits}f}{signs[2]}"


def ra_text(degrees, step=0.1):
    return in_sixties(degrees % 360 * 240, step, "hms")  # 1 degree is 240 seconds of time


def dec_text(degrees, step=0.5):
    return in_sixties(degrees * 3600, step, "°'\"")


class SkyAxis(pg.AxisItem):
    """An axis that shows RA or Dec, with ticks at round numbers."""

    def __init__(self, orientation, plane):
        super().__init__(orientation)
        self.plane = plane
        self.is_ra = orientation == "bottom"
        self.texts = {}

    def tickValues(self, low, high, size):
        """Choose where the ticks go. pyqtgraph calls this each time the view changes."""
        (left, right), (bottom, top) = self.linkedView().viewRange()
        corners = [(left, bottom), (right, bottom)] if self.is_ra else [(left, bottom), (left, top)]
        first, last = self.plane.wcs_pix2world(corners, 0)[:, 0 if self.is_ra else 1]
        if self.is_ra:
            last = first + (last - first + 180) % 360 - 180  # RA jumps from 360 to 0
        in_seconds = 240 if self.is_ra else 3600
        first, last = first * in_seconds, last * in_seconds

        steps = RA_STEPS if self.is_ra else DEC_STEPS
        room_for = max(size / (110 if self.is_ra else 60), 1)
        step = next((step for step in steps if abs(last - first) / step <= room_for), steps[-1])
        ticks = np.arange(np.ceil(min(first, last) / step), np.floor(max(first, last) / step) + 1) * step
        places = low + (ticks - first) / (last - first) * (high - low)
        write = ra_text if self.is_ra else dec_text
        self.texts = {place: write(tick / in_seconds, step) for place, tick in zip(places.tolist(), ticks.tolist())}
        return [(step, places.tolist())]

    def tickStrings(self, values, scale, spacing):
        return [self.texts.get(value, "") for value in values]

    def refresh(self):
        self.picture = None
        self.update()


class ZoomPicture(pg.ImageItem):
    """A big picture that stays quick, because it shows a smaller copy when you are zoomed out."""

    def __init__(self, sizes, left, bottom):
        """sizes has the whole picture first, and then copies that are 2, 4, 8... times smaller."""
        super().__init__(axisOrder="row-major")
        self.sizes, self.corner, self.shown = sizes, (left, bottom), None
        self.show_size(len(sizes) - 1)

    def show_size(self, number):
        if number == self.shown:
            return
        self.shown = number
        picture, times = self.sizes[number], 2 ** number
        self.setImage(picture)
        self.setRect(QRectF(*self.corner, picture.shape[1] * times, picture.shape[0] * times))

    def fit_to(self, view):
        """Choose the copy that fits the pixels of the screen."""
        per_screen_pixel = view.viewPixelSize()[0] / view.getViewWidget().devicePixelRatioF()
        self.show_size(int(np.clip(np.log2(max(per_screen_pixel, 1)), 0, len(self.sizes) - 1)))


def arrange(labels, view):
    """Put every label at the corner of its circle where it covers the least of the other labels and circles."""
    circles = [view.mapViewToScene(label.pos()) for label in labels]
    taken = [QRectF(circle.x() - 11, circle.y() - 11, 22, 22) for circle in circles]
    for label, circle in zip(labels, circles):
        size = label.textItem.boundingRect()
        width, height = size.width(), size.height()
        best = None
        for right in (1, 0):
            for below in (0, 1):
                corner = QRectF(circle.x() + 12 if right else circle.x() - 12 - width,
                                circle.y() + 12 if below else circle.y() - 12 - height, width, height)
                shared = [corner.intersected(other) for other in taken]
                covered = sum(part.width() * part.height() for part in shared)
                if best is None or covered < best[0]:
                    anchor = (-12 / width if right else 1 + 12 / width, -12 / height if below else 1 + 12 / height)
                    best = covered, corner, anchor
        taken.append(best[1])
        label.setAnchor(best[2])


def draw_icon(name, color):
    width, path = ICONS[name]
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 {width} 1000">'
           f'<path fill="{color}" transform="matrix(1 0 0 -1 0 850)" d="{path}"/></svg>')
    picture = QPixmap()
    picture.loadFromData(svg.encode(), "SVG")
    return QIcon(picture)


class PlotButtons(QFrame):
    """The buttons at the top right of a plot: zoom, pan, plus, minus and home."""

    def __init__(self, parent, plot, whole):
        """whole is the part of the plot that home goes back to."""
        super().__init__(parent)
        self.box = plot.vb
        self.buttons = {}
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(3, 3, 3, 3)
        self.row.setSpacing(2)

        # Zoom and pan choose what dragging does, so one of the two is always on.
        self.zoom = self.add("zoom", "Zoom: drag a box around the part you want to see",
                             lambda: self.box.setMouseMode(pg.ViewBox.RectMode))
        self.pan = self.add("pan", "Pan: drag to move the plot", lambda: self.box.setMouseMode(pg.ViewBox.PanMode))
        for button in (self.zoom, self.pan):
            button.setCheckable(True)
            button.setAutoExclusive(True)
        self.pan.setChecked(True)
        self.plus = self.add("plus", "Zoom in", lambda: self.box.scaleBy((1 / 1.5, 1 / 1.5)))
        self.minus = self.add("minus", "Zoom out", lambda: self.box.scaleBy((1.5, 1.5)))
        self.home = self.add("home", "Home: show the whole plot again", lambda: self.box.setRange(whole, padding=0))

        self.box.sigResized.connect(self.move_to_corner)
        self.move_to_corner()

    def add(self, name, explanation, action):
        button = QToolButton(self)
        self.buttons[name] = button
        button.setIconSize(QSize(18, 18))
        button.setToolTip(explanation)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.clicked.connect(lambda: action())
        self.row.addWidget(button)
        return button

    def set_colors(self, colors):
        self.setStyleSheet(f"QFrame {{ background: {colors['buttons']}; border-radius: 5px; }}"
                           "QToolButton { border: none; border-radius: 4px; padding: 4px; }"
                           f"QToolButton:hover {{ background: {colors['hover']}; }}"
                           f"QToolButton:checked {{ background: {colors['chosen']}; }}")
        for name, button in self.buttons.items():
            button.setIcon(draw_icon(name, colors["text"]))
        self.move_to_corner()

    def move_to_corner(self):
        """Stay at the top right of the plot when the window changes size."""
        self.adjustSize()
        corner = self.parent().mapFromScene(self.box.sceneBoundingRect().topRight())
        self.move(corner.x() - self.width() - 6, corner.y() + 6)


class SkyMap(QWidget):
    def __init__(self, result):
        """result is what identification.merge_program() returns."""
        super().__init__()
        self.plots, self.marks = [], []
        self.view = pg.GraphicsLayoutWidget()
        self.view.scene().sigMouseMoved.connect(self.show_position)
        self.position = QLabel()

        buttons = QHBoxLayout()
        buttons.addWidget(QPushButton("Save picture…", clicked=self.save))
        buttons.addStretch()
        buttons.addWidget(self.position)
        layout = QVBoxLayout(self)
        title = QLabel(result["title"])
        title.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(self.view)
        layout.addLayout(buttons)

        columns = int(np.ceil(np.sqrt(len(result["fields"]))))
        for number, field in enumerate(result["fields"]):
            self.add_field(field, *divmod(number, columns))
        self.set_colors()
        QApplication.styleHints().colorSchemeChanged.connect(self.set_colors)

    def add_field(self, field, row, column):
        """Add a panel with one part of the sky."""
        plane = field["plane"]
        axes = {side: SkyAxis(side, plane) for side in ("bottom", "left")}
        plot = self.view.addPlot(row, column, axisItems=axes, title=field["title"])
        plot.setAspectLocked(True)
        plot.hideButtons()
        for axis in axes.values():
            plot.vb.sigRangeChanged.connect(axis.refresh)

        left, right, bottom, top = field["edges"]
        picture = ZoomPicture(field["sizes"], left - 0.5, bottom - 0.5)
        plot.addItem(picture)
        plot.vb.sigRangeChanged.connect(lambda view: picture.fit_to(view))

        stars = field["guide_stars"]
        x, y = (np.array(values) for values in plane.wcs_world2pix(stars["ra"], stars["dec"], 0))
        path = plot.plot(x, y)
        circles = plot.plot(x, y, pen=None, symbol="o", symbolSize=20, symbolBrush=None)
        labels = []
        for i, star in enumerate(stars.itertuples()):
            label = pg.TextItem(f"{star.Index + 1}. {star.gdstarid}\nvisit {star.visits}")
            label.setPos(x[i], y[i])
            plot.addItem(label, ignoreBounds=True)
            labels.append(label)
        plot.vb.sigRangeChanged.connect(lambda view: arrange(labels, view))

        whole = QRectF(min([left, *x]) - ROOM, min([bottom, *y]) - ROOM, 0, 0)
        whole.setRight(max([right, *x]) + ROOM)
        whole.setBottom(max([top, *y]) + ROOM)
        plot.setRange(whole, padding=0)
        self.plots.append((plot, plane, PlotButtons(self.view, plot, whole)))
        self.marks.append((path, circles, labels))

    def set_colors(self):
        """Use the colors of dark or light mode. This also runs when you switch your computer to the other one."""
        colors = DARK if QApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark else LIGHT
        self.view.setBackground(colors["background"])
        for (plot, _, buttons), (path, circles, labels) in zip(self.plots, self.marks):
            buttons.set_colors(colors)
            plot.setTitle(plot.titleLabel.text, color=colors["text"])
            for side in ("bottom", "left"):
                plot.getAxis(side).setPen(colors["text"])
                plot.getAxis(side).setTextPen(colors["text"])
            path.setPen(pg.mkPen(colors["marks"] + "c0", width=3))
            circles.setSymbolPen(pg.mkPen(colors["marks"], width=3))
            for label in labels:
                label.setColor(colors["text"])
                label.fill = pg.mkBrush(colors["label"])
                label.update()

    def show_position(self, place):
        """Show the RA and Dec under the mouse."""
        for plot, plane, _ in self.plots:
            if plot.vb.sceneBoundingRect().contains(place):
                point = plot.vb.mapSceneToView(place)
                ra, dec = plane.wcs_pix2world([[point.x(), point.y()]], 0)[0]
                self.position.setText(f"RA {ra_text(ra)}   Dec {dec_text(dec)}   ({ra:.5f}°, {dec:.5f}°)")

    def save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save picture", "identification.png", "PNG (*.png)")
        if path:
            for _, _, buttons in self.plots:
                buttons.hide()  # they don't belong in the picture
            self.view.grab().save(path)
            for _, _, buttons in self.plots:
                buttons.show()
