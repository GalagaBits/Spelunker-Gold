"""The picture of the guide star in the current frame: 8 by 8 pixels."""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF


class StarView(pg.GraphicsLayoutWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(250)
        self.visit = None

        self.view = self.addViewBox(lockAspect=True, enableMouse=False, enableMenu=False)
        self.view.setRange(QRectF(-0.5, -0.5, 8, 8), padding=0.02)
        # "row-major" means that the first number of a pixel is its row, as in the files.
        self.picture = pg.ImageItem(axisOrder="row-major")
        self.picture.setColorMap(pg.colormap.get("viridis"))
        self.view.addItem(self.picture)

        # A cross at the position that the fit found
        self.cross = pg.ScatterPlotItem(symbol="+", size=16, pen=pg.mkPen("#ff3030", width=2), brush=None)
        self.view.addItem(self.cross)

        # Countor of the Gaussian fit
        # 
        self.contour = pg.PlotCurveItem(pen=pg.mkPen("white", width=2))
        self.view.addItem(self.contour)

    def set_visit(self, visit):
        """Choose the brightness range for every file: from the background to the brightest pixel."""
        self.visit, self.levels = visit, []
        ends = [*visit.first_frames[1:], len(visit.images)]
        for first, end in zip(visit.first_frames, ends):
            some = visit.images[first:end:max(1, (end - first) // 500)]  # about 500 frames are enough
            brightest = np.nanmax(some, axis=(1, 2))
            self.levels.append((np.nanquantile(some, 0.1), np.nanquantile(brightest, 0.95)))

    def show_frame(self, frame):
        self.picture.setImage(self.visit.images[frame], levels=self.levels[self.visit.file_number[frame]])
        # Pixel 0 is centered on 0, so the picture starts half a pixel earlier.
        self.picture.setRect(QRectF(-0.5, -0.5, 8, 8))
        x, y = self.visit.series["x_centroid"][frame], self.visit.series["y_centroid"][frame]
        self.cross.setData([x], [y]) if np.isfinite(x) else self.cross.setData([], [])


        # Contour drawing
        series = self.visit.series
        around = np.linspace(0, 2 * np.pi, 60)
        long = 1.1774 * series["larger_width"][frame] * np.cos(around)
        short = 1.1774 * series["smaller_width"][frame] * np.sin(around)
        theta = -series["theta"][frame]  # the fit counts its angle the other way around
        self.contour.setData(x + long * np.cos(theta) - short * np.sin(theta),
                                y + long * np.sin(theta) + short * np.cos(theta))
