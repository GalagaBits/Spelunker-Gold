"""The window: the menus, the right column, and what happens when you click something.

What happens when you open a program:

    open_program()  asks MAST for the list of files (downloads.py)
    open_visits()   downloads, fits and measures the visits that you chose (visit.py)
    draw()          shows what is ticked (plots.py)
    set_frame()     moves the line and changes the picture (star.py)
"""
import os
import sys
import threading
from time import monotonic

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QIcon, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
    QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QProgressBar,
    QPushButton, QRadioButton, QSlider, QSpinBox, QTableWidget, QTableWidgetItem, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from spelunker_gold import background, downloads, fitting, telemetry
from spelunker_gold.downloads import readable
from spelunker_gold.plots import TimePlots
from spelunker_gold.star import StarView
from spelunker_gold.visit import FRAME, SECOND, NoFrames, join, load_visit
from spelunker_gold.visit_menu import VisitMenu, files_of

# What can be plotted: name in the code -> name on the screen, and color
SERIES = {
    "amplitude": ("Amplitude", "#257de0"),
    "x_centroid": ("X centroid", "#f47230"),
    "y_centroid": ("Y centroid", "#00a888"),
    "x_width": ("X width", "#b0762a"),
    "y_width": ("Y width", "#c2408f"),
    "larger_width": ("Larger width", "#d28e05"),
    "smaller_width": ("Smaller width", "#e24d8b"),
    "theta": ("Theta", "#0a9c20"),
    "background": ("Background", "#7a63e8"),
    "jitter": ("Jitter", "#8a8f98"),
    "flux": ("Flux", "#3a9fbf"),
}
NOT_TICKED_AT_START = {"flux"}
TELEMETRY_COLOR = "#5f8f3e"
SPELUNKER_COLOR = "#a0522d"
ALARM_COLOR = "#ff8c00"
KIND_COLORS = {"shaking": "#e03131", "blur": "#1c7ed6", "movement": "#2f9e44", "shape change": "#9c36b5",
               "pixel flash": "#e6b800", "lost star": "#868e96"}

SPEEDS = {"¼×": 0.25, "1×": 1, "4×": 4, "16×": 16, "60×": 60}  # 1× is real time


class Window(QMainWindow):
    def __init__(self, token=None):
        super().__init__()
        self.program = None        # the program ID
        self.only_observation = None  # if only one observation was opened
        self.files = None          # the table with all files of the program
        self.visit = None          # the visit on the screen, or several joined into one (see visit.py)
        self.frame = 0             # the current frame
        self.telemetry = {}        # code -> table, for this visit
        self.extra = {}            # series that Spelunker's functions made, for this visit
        self.anomalies = None      # the model's results for the whole program
        self.spelunkers = {}       # visit name -> the original Spelunker, once something needs it
        self.windows = []          # extra windows, with figures and tables
        self.stop = threading.Event()  # set when the user presses Cancel
        self.busy = False          # is a long job running?
        self.go_to = None          # an anomaly to jump to once its visit is open

        self.setWindowTitle("Spelunker Gold")
        self.resize(1400, 950)
        self.make_plots_and_column()
        self.token_box.setText(token or "")
        self.make_menus()
        self.make_status_bar()

        self.play_timer = QTimer(self, interval=16, timeout=self.play_step)
        QApplication.styleHints().colorSchemeChanged.connect(lambda _: (self.set_background(), self.draw()))
        self.set_background()

    def set_background(self):
        """Black or white behind the plots and the star, also while there is nothing to show yet."""
        dark = QApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
        self.star.setBackground("#000000" if dark else "#ffffff")
        self.plots.page().setBackgroundColor("#000000" if dark else "#ffffff")

    @property
    def token(self):
        """What is in the token box, or None if it is empty."""
        return self.token_box.text().strip() or None

    # ---------- Building the window ----------

    def make_plots_and_column(self):
        self.plots = TimePlots()
        self.plots.clicked.connect(self.on_plot_click)

        column = QWidget()
        column.setFixedWidth(330)
        layout = QVBoxLayout(column)
        layout.setSpacing(5)  # pixels between the parts, so that the list gets more room

        # Which data
        self.program_box = QLineEdit(placeholderText="Program ID, for example 1534")
        self.program_box.returnPressed.connect(self.on_program_entered)
        open_button = QPushButton("Open", clicked=self.on_program_entered)
        layout.addLayout(side_by_side(self.program_box, open_button))
        # The token is shown as dots, and it is never saved.
        self.token_box = QLineEdit(placeholderText="MAST token, required for telemetry",
                                   echoMode=QLineEdit.EchoMode.Password)
        layout.addWidget(self.token_box)
        self.visit_menu = VisitMenu()
        self.visit_menu.chosen.connect(self.open_visits)
        layout.addWidget(self.visit_menu)

        # A plot for every line, or all lines in one plot
        stacked, self.combined = QRadioButton("Stacked", checked=True), QRadioButton("Combined")
        self.combined.setToolTip("All lines in one plot. Each one shows how far it is from its own median, "
                                 "in σ: how much it usually varies.")
        self.combined.toggled.connect(self.draw)
        layout.addLayout(side_by_side(QLabel("Plots"), stacked, self.combined))

        # The labels above the plots
        self.show_visits = QCheckBox("Visits", checked=True)
        self.show_stars = QCheckBox("Guide stars", checked=True)
        self.show_visits.toggled.connect(self.draw)
        self.show_stars.toggled.connect(self.draw)
        layout.addLayout(side_by_side(QLabel("Labels"), self.show_visits, self.show_stars))

        # What to show
        self.show_list = QTreeWidget(headerHidden=True)
        self.show_list.setMinimumHeight(120)
        self.fitted = self.add_group("Fits", expanded=True)
        for name, (label, _) in SERIES.items():
            self.add_choice(self.fitted, name, label, ticked=name not in NOT_TICKED_AT_START)
        self.from_spelunker = self.add_group("From Spelunker's functions (Fit menu)")
        self.from_spelunker.setHidden(True)
        self.from_telescope = self.add_group("Telemetry")
        for code in [*telemetry.LINES, *telemetry.EVENTS]:
            self.add_choice(self.from_telescope, code, telemetry.name_of(code))
        self.show_list.itemChanged.connect(self.on_ticked)
        layout.addWidget(self.show_list, stretch=1)

        # The guide star
        self.star = StarView()
        layout.addWidget(self.star)
        self.frame_text = QLabel()
        layout.addWidget(self.frame_text)
        self.play_button = QPushButton("▶ Play", clicked=self.play_or_pause)
        self.speed_menu = QComboBox()
        self.speed_menu.addItems(SPEEDS)
        self.speed_menu.setCurrentText("1×")
        layout.addLayout(side_by_side(QPushButton("◀", clicked=lambda: self.step(-1)), self.play_button,
                                      QPushButton("▶|", clicked=lambda: self.step(1)), self.speed_menu))

        # Jitter alarms
        self.show_alarms = QCheckBox("Jitter alarms", checked=True)
        self.show_alarms.toggled.connect(self.draw)
        self.threshold = QSlider(Qt.Orientation.Horizontal, minimum=2, maximum=40, value=10)  # half sigmas
        # While the slider moves, draw only once in a while, so that it doesn't lag behind.
        self.slider_timer = QTimer(self, singleShot=True, interval=30, timeout=self.draw)
        self.threshold.valueChanged.connect(lambda _: self.slider_timer.start())
        self.alarm_text = QLabel()
        layout.addLayout(side_by_side(self.show_alarms, self.threshold))
        layout.addWidget(self.alarm_text)

        # The model
        self.model_button = QPushButton("Run model on this program", clicked=self.run_model)
        layout.addWidget(self.model_button)
        self.anomaly_text = QLabel(wordWrap=True)
        layout.addWidget(self.anomaly_text)
        self.show_anomalies = QCheckBox("Mark them on the plots", checked=True)
        self.show_anomalies.toggled.connect(self.draw)
        layout.addWidget(self.show_anomalies)
        self.kind_list = QListWidget()
        self.kind_list.setFixedHeight(128)
        self.kind_list.setToolTip("Click a type to go to the next one")
        self.kind_list.itemClicked.connect(self.next_anomaly)
        layout.addWidget(self.kind_list)

        both = QWidget()
        row = QHBoxLayout(both)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.plots, stretch=1)  # the plots get all the space that is left
        row.addWidget(column)
        self.setCentralWidget(both)

    def add_group(self, title, expanded=False):
        group = QTreeWidgetItem(self.show_list, [title])
        group.setFlags(Qt.ItemFlag.ItemIsEnabled)
        group.setExpanded(expanded)
        return group

    def add_choice(self, group, name, label, ticked=False):
        """Add a line with a checkbox. It remembers its name in the code."""
        self.show_list.blockSignals(True)  # this isn't the user ticking something
        choice = QTreeWidgetItem(group, [label])
        choice.setData(0, Qt.ItemDataRole.UserRole, name)
        choice.setCheckState(0, Qt.CheckState.Checked if ticked else Qt.CheckState.Unchecked)
        self.show_list.blockSignals(False)

    def ticked(self, group):
        """The names that are ticked in a group."""
        choices = [group.child(i) for i in range(group.childCount())]
        return [c.data(0, Qt.ItemDataRole.UserRole) for c in choices if c.checkState(0) == Qt.CheckState.Checked]

    def untick(self, group, name):
        for i in range(group.childCount()):
            if group.child(i).data(0, Qt.ItemDataRole.UserRole) == name:
                group.child(i).setCheckState(0, Qt.CheckState.Unchecked)

    def make_menus(self):
        """All menus. Every line is: the text, what it does, and a keyboard shortcut if it has one."""
        menus = {
            "File": [
                ("Open program…", self.ask_program, QKeySequence.StandardKey.Open),
                ("Open downloaded program…", self.ask_downloaded, None),
                None,
                ("Save time and flux as text", self.save_text, None),
                ("Show the output folder", self.show_outputs, None),
            ],
            "View": [
                ("Whole visit", self.plots.show_all, "Home"),
                ("Play or pause", self.play_or_pause, "Space"),
                ("Next frame", lambda: self.step(1), "Right"),
                ("Previous frame", lambda: self.step(-1), "Left"),
            ],
            "Fit": [
                ("Quick fit", self.quick_fit, None),
                ("Optimized photometry…", self.optimize, None),
                ("Normalized flux", self.normalize, None),
            ],
            "Plot": [
                ("Binned flux…", self.plot_binned, None),
                ("Periodogram", self.plot_periodogram, None),
                ("Sky map of the guide stars", self.plot_sky, None),
                ("Identification images", self.plot_identification, None),
                ("Guide star changes", lambda: self.plot_changes("GUIDESTAR"), None),
                ("File changes", lambda: self.plot_changes("FILENAME"), None),
            ],
            "Export": [
                ("Animation of the star…", lambda: self.export_animation(False), None),
                ("Animation of the star and flux…", lambda: self.export_animation(True), None),
            ],
            "Info": [
                ("Guide stars", self.show_guide_stars, None),
                ("Files", self.show_files, None),
            ],
        }
        self.actions_by_name = {}
        for title, entries in menus.items():
            menu = self.menuBar().addMenu(title)
            for entry in entries:
                if entry is None:
                    menu.addSeparator()
                    continue
                text, function, shortcut = entry
                action = QAction(text, self)
                # "checked" is something Qt always sends along. We don't need it.
                action.triggered.connect(lambda checked=False, function=function: function())
                if shortcut:
                    action.setShortcut(QKeySequence(shortcut))
                menu.addAction(action)
                self.actions_by_name[text] = action

    def make_status_bar(self):
        self.progress_bar = QProgressBar(maximumWidth=200)
        self.cancel_button = QPushButton("Cancel", clicked=self.stop.set)
        self.statusBar().addPermanentWidget(self.progress_bar)
        self.statusBar().addPermanentWidget(self.cancel_button)
        self.progress_bar.hide()
        self.cancel_button.hide()

    # ---------- Slow work ----------

    def start_job(self, message, work, done):
        """Do something slow in the background. Only one such job can run at a time."""
        if self.busy:
            self.statusBar().showMessage("Please wait until the current job is finished, or cancel it.", 5000)
            return
        self.busy = True
        self.stop.clear()
        self.show_progress(message, 0)
        self.cancel_button.show()

        def finish(result):
            self.end_job()
            done(result)

        background.run(work, finish, self.on_job_failed)

    def end_job(self):
        self.busy = False
        self.progress_bar.hide()
        self.cancel_button.hide()
        self.statusBar().clearMessage()

    def on_job_failed(self, error):
        self.end_job()
        self.go_to = None
        if isinstance(error, downloads.Stopped):
            self.statusBar().showMessage("Cancelled", 5000)
        else:
            QMessageBox.warning(self, "Spelunker Gold", str(error) or type(error).__name__)

    def show_progress(self, message, percent):
        """Show how far a job is. 0 percent shows a bar that keeps moving."""
        self.statusBar().showMessage(message)
        self.progress_bar.setRange(0, 100 if percent else 0)
        self.progress_bar.setValue(int(percent))
        self.progress_bar.show()

    def report(self, message, percent):
        """The same, for a job in the background."""
        background.in_window(self.show_progress, message, percent)

    # ---------- Opening data ----------

    def on_program_entered(self):
        text = self.program_box.text().strip()
        if text.isdigit():
            self.open_program(int(text))
        else:
            self.statusBar().showMessage("A program ID is a number, for example 1534.", 5000)

    def open_program(self, program, observation=None, visit=None):
        """Find out which observations and visits a program has, and open the first one."""
        token = self.token

        def done(files):
            if observation:
                files = files[files["observation"] == observation]
                if files.empty:
                    show_message(self, f"Program {program} has no observation {observation}.")
                    return
            self.program, self.only_observation, self.files = program, observation, files
            self.program_box.setText(str(program))
            self.visit_menu.fill(files)
            from spelunker_gold import model
            self.anomalies = model.read_results(program, observation)
            self.show_anomaly_counts()
            visits = self.visit_menu.visits()
            self.open_visits([one for one in visits if one[1] == visit][:1] or visits[:1])

        self.start_job(f"Looking for program {program}", lambda: downloads.list_files(program, token), done)

    def open_visits(self, chosen):
        """Download, fit and show visits. chosen: a list of (observation, visit)."""
        program, files, token = self.program, self.files, self.token
        # Visits that are on the screen already don't have to be read again.
        ready = {}
        if self.visit and self.visit.program == program:
            ready = {(part.observation, part.number): part for part in self.visit.parts}

        def work():
            visits, empty = [], []
            for count, (observation, number) in enumerate(chosen):
                where = f"Visit {count + 1} of {len(chosen)}: " if len(chosen) > 1 else ""
                progress = lambda message, percent, where=where: self.report(where + message, percent)
                if (observation, number) in ready:
                    visits.append(ready[observation, number])
                    continue
                try:
                    visits.append(load_visit(program, observation, number, files_of(files, [(observation, number)]),
                                             token, progress, self.stop))
                except NoFrames:
                    empty.append((observation, number))
            if not visits:
                raise NoFrames
            return join(visits), empty

        def done(result):
            visit, empty = result
            self.show_visit(visit)
            if empty:
                self.statusBar().showMessage(f"Left out, because they hold no usable frames: {readable(empty)}", 10000)

        what = readable(chosen) if len(chosen) == 1 else f"{len(chosen)} visits"
        self.start_job(f"Opening {what}", work, done)

    def show_visit(self, visit):
        self.pause()
        self.visit, self.spelunkers = visit, {}
        self.telemetry, self.extra = {}, {}
        self.from_spelunker.takeChildren()
        self.from_spelunker.setHidden(True)
        names = [(part.observation, part.number) for part in visit.parts]
        self.visit_menu.show_opened(names)
        self.setWindowTitle(f"Spelunker Gold: program {visit.program}, {readable(names)}")
        self.star.set_visit(visit)
        self.frame = 0
        self.plots.now = None
        self.draw(keep_zoom=False)
        self.set_frame(0)
        for code in self.ticked(self.from_telescope):
            self.load_telemetry(code)
        if self.go_to is not None:
            self.zoom_to_anomaly(self.go_to)
            self.go_to = None

    # ---------- Drawing ----------

    def draw(self, *_, keep_zoom=True):
        """Draw everything that is ticked."""
        visit = self.visit
        if visit is None:
            return
        series = []
        for name in self.ticked(self.fitted):
            label, color = SERIES[name]
            series.append((label, color, visit.time, visit.series[name], visit.file_number))
        for name in self.ticked(self.from_spelunker):
            series.append((name, SPELUNKER_COLOR, visit.time, self.extra[name], visit.file_number))

        # The rows at the top: visits, guide stars, when files start, alarms, anomalies and telemetry events
        rows, bands = [], []
        ends = [(part.time[0], part.time[-1]) for part in visit.parts]
        if self.show_visits.isChecked():
            names = [readable([(part.observation, part.number)]).replace(" Visit", "<br>Visit") for part in visit.parts]
            rows.append(event_row("Visits", "#666666", ends, names, bars=True))

        starts = visit.time[visit.first_frames]
        stars = [star for *_, star in visit.files]
        changes = [i for i in range(len(stars)) if i == 0 or stars[i] != stars[i - 1]]
        since = starts[changes]
        if self.show_stars.isChecked():
            until = [*since[1:], visit.time[-1]]
            rows.append(event_row("New guide star", "#40a02b", list(zip(since, until)), [stars[i] for i in changes]))
        elif len(changes) > 1:
            rows.append(event_row("New guide star", "#40a02b", list(zip(since[1:], since[1:]))))
        rows.append(event_row("File starts", "#999999", list(zip(starts, starts))))

        self.threshold.setEnabled(self.show_alarms.isChecked())
        if self.show_alarms.isChecked():
            sigmas = self.threshold.value() / 2
            when = visit.time[visit.alarms(sigmas)]
            spans = list(zip(when, when))
            rows.append(event_row("Jitter alarms", ALARM_COLOR, spans))
            bands.append((ALARM_COLOR, 0.35, spans))
            self.alarm_text.setText(f"{len(spans):,} alarms above {sigmas:g}σ in "
                                    f"{'these visits' if visit.joined else 'this visit'}")
        else:
            self.alarm_text.setText("")

        here = self.anomalies_here()
        for kind, color in KIND_COLORS.items():
            events = here[here["type"] == kind]
            if len(events):
                spans = list(zip(events["start_mjd"], events["end_mjd"]))
                rows.append(event_row(kind.capitalize(), color, spans))
                if self.show_anomalies.isChecked():
                    bands.append((color, 0.25, spans))

        for code in self.ticked(self.from_telescope):
            if code not in self.telemetry:
                continue  # still downloading
            table = self.telemetry[code]
            if code in telemetry.EVENTS:
                rows.append(event_row(telemetry.name_of(code), TELEMETRY_COLOR, telemetry.to_spans(code, table)))
            elif len(table):
                when = table["time"].to_numpy(float)
                series.append((telemetry.name_of(code), TELEMETRY_COLOR, when, table["value"].to_numpy(float),
                               telemetry.segments(when)))

        dark = QApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
        self.plots.show_series(series, rows, bands, ends, dark,
                               self.combined.isChecked(), keep_zoom)

    def on_ticked(self, choice, _):
        code = choice.data(0, Qt.ItemDataRole.UserRole)
        is_new = choice.parent() is self.from_telescope and code not in self.telemetry
        if is_new and choice.checkState(0) == Qt.CheckState.Checked and self.visit:
            self.load_telemetry(code)
        else:
            self.draw()

    def load_telemetry(self, code):
        visit, token = self.visit, self.token
        if not telemetry.is_token(token):
            self.untick(self.from_telescope, code)
            self.statusBar().showMessage(telemetry.NEEDS_TOKEN, 10000)
            self.token_box.setFocus()
            return
        self.statusBar().showMessage(f"Downloading telemetry: {telemetry.name_of(code)}")

        def done(table):
            if self.visit is visit:  # the user may have opened another visit meanwhile
                self.telemetry[code] = table
                self.statusBar().clearMessage()
                self.draw()

        def failed(error):
            self.statusBar().showMessage(f"No telemetry for {telemetry.name_of(code)}: {error}", 10000)

        background.run(lambda: telemetry.fetch_all(code, visit, token), done, failed, background.short_jobs)

    # ---------- The current frame and the animation ----------

    def set_frame(self, frame, follow=False):
        visit = self.visit
        self.frame = int(np.clip(frame, 0, len(visit.time) - 1))
        self.star.show_frame(self.frame)
        self.plots.move_marker(visit.time[self.frame], follow)
        name, _, _, star = visit.files[visit.file_number[self.frame]]
        part, _ = visit.part_of(self.frame)
        where = f" · {readable([(part.observation, part.number)])}" if visit.joined else ""
        self.frame_text.setText(f"Frame {self.frame + 1:,} of {len(visit.time):,}{where}\n"
                                f"MJD {visit.time[self.frame]:.7f}\n"
                                f"Star {star} · {fitting.label_of(name)}")

    def on_plot_click(self, when):
        if self.visit:
            self.set_frame(self.visit.frame_at(when))
            self.restart_clock()

    def step(self, frames):
        if self.visit:
            self.pause()
            self.set_frame(self.frame + frames, follow=True)

    def play_or_pause(self):
        if self.play_timer.isActive():
            self.pause()
        elif self.visit:
            if self.frame == len(self.visit.time) - 1:
                self.set_frame(0, follow=True)  # at the end, start again
            self.play_button.setText("❚❚ Pause")
            self.restart_clock()
            self.play_timer.start()

    def pause(self):
        self.play_timer.stop()
        self.play_button.setText("▶ Play")

    def restart_clock(self):
        self.last_step, self.exact_frame = monotonic(), float(self.frame)

    def play_step(self):
        """Show the frame that belongs to this moment. If the computer is slow, frames are skipped,
        so that the speed stays right."""
        now = monotonic()
        speed = SPEEDS[self.speed_menu.currentText()]
        self.exact_frame += (now - self.last_step) * SECOND / FRAME * speed
        self.last_step = now
        if int(self.exact_frame) != self.frame:
            self.set_frame(int(self.exact_frame), follow=True)
        if self.frame == len(self.visit.time) - 1:
            self.pause()

    # ---------- The model ----------

    def run_model(self):
        """Run the model on every visit of the program, and download what is missing."""
        if self.files is None or self.busy:
            return
        missing = downloads.missing(self.files)
        if len(missing):
            size = missing["size"].sum() / 1e6
            question = (f"The model looks at the whole program. {len(missing)} files still have to be "
                        f"downloaded: {size:,.0f} MB. Continue?")
            if QMessageBox.question(self, "Run model", question) != QMessageBox.StandardButton.Yes:
                return
        program, files, token, only = self.program, self.files, self.token, self.only_observation

        def work():
            from spelunker_gold import model
            network = model.load_model()
            visits, found = list(files.groupby(["observation", "visit"])), []
            for count, ((observation, number), names) in enumerate(visits):
                if self.stop.is_set():
                    raise downloads.Stopped
                where = f"Visit {count + 1} of {len(visits)}: "
                progress = lambda message, percent: self.report(where + message, percent)
                downloads.download(names, token, progress, self.stop)
                in_order = fitting.in_order(names["name"])
                if in_order:
                    fits = fitting.fit_visit(program, observation, number, in_order, progress, self.stop)
                    self.report(where + "Running the model", 100 * (count + 0.5) / len(visits))
                    found.append(model.find_anomalies(network, program, observation, number, fits))
            table = pd.concat(found, ignore_index=True)
            fitting.save_csv(table, model.csv_path(program, only))
            return table

        def done(table):
            if self.program == program:
                self.anomalies = table
                self.show_anomaly_counts()
                self.draw()

        self.start_job("Starting the model", work, done)

    def anomalies_here(self):
        """The anomalies of the visits on the screen."""
        if self.anomalies is None:
            return pd.DataFrame({"type": []})
        return files_of(self.anomalies, [(part.observation, part.number) for part in self.visit.parts])

    def show_anomaly_counts(self):
        self.kind_list.clear()
        if self.anomalies is None:
            self.anomaly_text.setText("The model hasn't run on this program yet.")
            self.model_button.setText("Run model on this program")
            return
        self.model_button.setText("Run model again")
        what = f"observation {self.only_observation}" if self.only_observation else "the whole program"
        self.anomaly_text.setText(f"{len(self.anomalies):,} anomalies in {what}. Click a type to go to the next one.")
        for kind, count in self.anomalies["type"].value_counts().items():
            line = QListWidgetItem(color_square(KIND_COLORS[kind]), f"{kind.capitalize()}: {count:,}")
            line.setData(Qt.ItemDataRole.UserRole, kind)
            self.kind_list.addItem(line)

    def next_anomaly(self, line):
        """Go to the next anomaly of this kind after the current frame. With one visit on the screen, it also
        goes on to the next visits. With several, it stays in those."""
        if self.busy or self.visit is None:
            return
        kind = line.data(Qt.ItemDataRole.UserRole)
        events = self.anomalies_here() if self.visit.joined else self.anomalies
        events = events[events["type"] == kind].sort_values(["observation", "visit", "start_mjd"], ignore_index=True)
        if events.empty:
            self.statusBar().showMessage(f"No {kind} in these visits.", 5000)
            return

        # Which ones come after where we are now? If there are none, start again at the first.
        part, _ = self.visit.part_of(self.frame)
        here = (part.observation, part.number, self.visit.time[self.frame] + 0.01 * SECOND)
        places = list(zip(events["observation"], events["visit"], events["start_mjd"]))
        later = [i for i, place in enumerate(places) if place > here]
        number = later[0] if later else 0
        event = events.iloc[number]
        line.setText(f"{kind.capitalize()}: {number + 1:,} of {len(events):,}")

        if self.visit.joined or (event["observation"], event["visit"]) == here[:2]:
            self.zoom_to_anomaly(event)
        else:
            self.go_to = event
            self.open_visits([(int(event["observation"]), int(event["visit"]))])

    def zoom_to_anomaly(self, event):
        start, end = event["start_mjd"], event["end_mjd"]
        around = max(15 * SECOND, end - start)  # show at least 15 seconds before and after
        self.pause()
        self.plots.set_zoom(start - around, end + around)
        self.set_frame(self.visit.frame_at(start))

    # ---------- Spelunker's own functions ----------

    def with_spelunker(self, message, work, done, every_visit=False):
        """Run work(tools, spelunker, visit) in the background, and give the result to done().

        Spelunker works with one visit at a time. If several are open, it gets the visit of the current frame.
        With every_visit, it gets them all, one after the other, and done() gets a list of results.
        The first time, Spelunker reads the visit, which takes a while.
        """
        if self.visit is None:
            self.statusBar().showMessage("Open a program first.", 5000)
            return
        whole, token, opened = self.visit, self.token, self.spelunkers
        visits = whole.parts if every_visit else [whole.part_of(self.frame)[0]]

        def job():
            from spelunker_gold import spelunker_tools as tools
            results = []
            for count, visit in enumerate(visits):
                if self.stop.is_set():
                    raise downloads.Stopped
                if visit.name not in opened:
                    self.report("Spelunker is reading the files", 100 * count / len(visits))
                    opened[visit.name] = tools.open_visit(visit, token)
                self.report(message, 100 * count / len(visits))
                results.append(work(tools, opened[visit.name], visit))
            return results if every_visit else results[0]

        def finish(result):
            if self.visit is whole:
                done(result)

        self.start_job(message, job, finish)

    def fit_with_spelunker(self, message, work):
        """The same, for work that makes new series to plot."""
        whole = self.visit

        def spread_out(tools, spk, visit):
            return {name: whole.spread_out(visit, values) for name, values in work(tools, spk, visit).items()}

        self.with_spelunker(message, spread_out, self.add_series)

    def add_series(self, new):
        """Add series that Spelunker made to the list, and show them."""
        old = [self.from_spelunker.child(i).data(0, Qt.ItemDataRole.UserRole)
               for i in range(self.from_spelunker.childCount())]
        for name, values in new.items():
            # If several visits are open, the series may have values for another visit already. Keep those.
            before = self.extra.get(name, values)
            self.extra[name] = np.where(np.isfinite(values), values, before)
            if name not in old:
                self.add_choice(self.from_spelunker, name, name, ticked=True)
        self.from_spelunker.setHidden(False)
        self.from_spelunker.setExpanded(True)
        self.draw()

    def quick_fit(self):
        self.fit_with_spelunker("Quick fit", lambda tools, spk, visit: tools.quick_fit(visit, spk))

    def optimize(self):
        answers = ask_numbers(self, "Optimized photometry", {
            "Pixels to use (0: find the best number)": (0, 0, 64),
            "Try from this many pixels": (1, 1, 64),
            "Up to this many": (30, 1, 64),
            "Frames per bin": (100, 2, 100000),
        })
        if answers:
            self.fit_with_spelunker("Optimizing the photometry",
                                    lambda tools, spk, visit: tools.optimized_flux(visit, spk, *answers))

    def normalize(self):
        self.fit_with_spelunker("Normalizing", lambda tools, spk, visit: tools.normalized_flux(visit, spk))

    def plot_binned(self):
        answers = ask_numbers(self, "Binned flux", {"Frames per bin": (96, 2, 100000)})
        if answers:
            self.with_spelunker("Binning", lambda tools, spk, visit: tools.binned_flux(spk, *answers),
                                lambda figure: self.show_figure("Binned flux", figure))

    def plot_periodogram(self):
        self.with_spelunker("Calculating the periodogram", lambda tools, spk, visit: tools.periodogram(visit, spk),
                            lambda figure: self.show_figure("Periodogram", figure))

    def plot_sky(self):
        self.with_spelunker("Downloading the sky map", lambda tools, spk, visit: tools.sky_map(spk),
                            lambda figure: self.show_figure("Sky map", figure))

    def plot_identification(self):
        """Plot the big pictures that Webb used to find the guide stars, of all visits of the program."""
        if self.program is None:
            self.statusBar().showMessage("Open a program first.", 5000)
            return
        from spelunker_gold import identification, skymap
        program, token = self.program, self.token
        title = "Identification images"

        def ask(images):
            """These files are big, so ask before downloading them."""
            missing = downloads.missing(images)
            question = (f"Program {program} has identification images of {len(images)} visits. "
                        f"{len(missing)} still have to be downloaded ({missing['size'].sum() / 1e6:.0f} MB). Continue?")
            if len(missing) == 0 or QMessageBox.question(self, title, question) == QMessageBox.StandardButton.Yes:
                self.start_job("Downloading the images", lambda: make(images),
                               lambda result: self.show_window(title, skymap.SkyMap(result), f"program {program}"))

        def make(images):
            downloads.download(images, token, self.report, self.stop)
            self.report("Matching the stars with Gaia", 0)
            return identification.merge_program(program, images, identification.list_guide_stars(program, token))

        self.start_job("Looking for identification images", lambda: identification.list_images(program, token), ask)

    def plot_changes(self, what):
        self.with_spelunker("Drawing", lambda tools, spk, visit: tools.changes(spk, what),
                            lambda figure: self.show_figure("Changes", figure))

    def show_guide_stars(self):
        """A table with the guide stars of all visits on the screen."""
        def work(tools, spk, visit):
            table = tools.guide_stars(spk).copy()
            table.insert(0, "observation", visit.observation)
            table.insert(1, "visit", visit.number)
            return table

        self.with_spelunker("Reading the guide stars", work,
                            lambda tables: self.show_table("Guide stars", tables), every_visit=True)

    def show_files(self):
        """A table with the files of all visits on the screen."""
        self.with_spelunker("Reading the files", lambda tools, spk, visit: tools.file_table(spk),
                            lambda tables: self.show_table("Files", tables), every_visit=True)

    def save_text(self):
        self.with_spelunker("Saving", lambda tools, spk, visit: tools.save_text(spk),
                            lambda _: self.statusBar().showMessage(f"Saved in {downloads.OUTPUTS.resolve()}", 10000))

    def export_animation(self, with_flux):
        """Make a GIF that starts at the current frame."""
        if self.visit is None:
            return
        visit, first = self.visit.part_of(self.frame)
        frame = self.frame - first
        answers = ask_numbers(self, "Animation", {
            "Number of frames (100 take about 20 seconds)": (100, 2, 5000),
            "Milliseconds per frame": (100, 10, 5000),
        })
        if not answers:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save animation", f"{visit.name}.gif", "GIF (*.gif)")
        if not path:
            return

        def work(tools, spk, visit):
            make = tools.star_and_flux_animation if with_flux else tools.star_animation
            make(visit, spk, frame, *answers, path)

        self.with_spelunker("Making the animation", work,
                            lambda _: self.statusBar().showMessage(f"Saved {path}", 10000))

    # ---------- Extra windows and questions ----------

    def show_window(self, title, content, about=None):
        """Open an extra window. We must remember it, or Python throws it away.

        about says what the window is about. Usually that is the visit of the current frame.
        """
        window = QMainWindow()
        window.setWindowTitle(f"{title}: {about or self.visit.part_of(self.frame)[0].name}")
        window.setCentralWidget(content)
        window.resize(1000, 700)
        window.show()
        self.windows.append(window)

    def show_figure(self, title, figure):
        """Show a Matplotlib figure, with its own buttons to zoom and save."""
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
        figure.set_dpi(100)
        canvas = FigureCanvasQTAgg(figure)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.addWidget(NavigationToolbar2QT(canvas, content))
        layout.addWidget(canvas)
        self.show_window(title, content)

    def show_table(self, title, tables):
        """Show tables below each other, as one."""
        table = pd.concat([table.astype(object) for table in tables], ignore_index=True)
        content = QTableWidget(len(table), len(table.columns))
        content.setHorizontalHeaderLabels([str(name) for name in table.columns])
        for row in range(len(table)):
            for column in range(len(table.columns)):
                content.setItem(row, column, QTableWidgetItem(str(table.iat[row, column])))
        content.resizeColumnsToContents()
        self.show_window(title, content, self.visit.name)

    def ask_program(self):
        text, ok = QInputDialog.getText(self, "Open program", "Program ID, and an observation if you want only one\n"
                                        "(for example 1534, or 1534 2):")
        numbers = text.split()
        if ok and numbers and len(numbers) <= 2 and all(number.isdigit() for number in numbers):
            self.open_program(*[int(number) for number in numbers])

    def ask_downloaded(self):
        """Choose from the programs that are already on this computer."""
        programs = sorted({int(match[1]) for path in downloads.IMAGES.glob("jw*/*_cal.fits")
                           if (match := downloads.FILE_NAME.search(path.name))})
        if not programs:
            self.statusBar().showMessage("Nothing was downloaded into this folder yet.", 5000)
            return
        text, ok = QInputDialog.getItem(self, "Open downloaded program", "Program ID:",
                                        [str(program) for program in programs], editable=False)
        if ok:
            self.open_program(int(text))

    def show_outputs(self):
        downloads.OUTPUTS.mkdir(exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(downloads.OUTPUTS.resolve())))


# ---------- Small helpers ----------

def side_by_side(*widgets):
    row = QHBoxLayout()
    for widget in widgets:
        row.addWidget(widget)
    return row


def event_row(name, color, spans, texts=None, bars=False):
    """A row above the plots.

    spans  a list of (start, end)
    texts  a label for every span, or None. The plots keep it in view, also when you zoom in.
    bars   True: draw a bar for every span. False: with texts, only mark the start of every span.
    """
    return {"name": name, "color": color, "spans": spans, "texts": texts, "bars": bars}


def color_square(color):
    square = QPixmap(12, 12)
    square.fill(color)
    return QIcon(square)


def show_message(window, text):
    QMessageBox.warning(window, "Spelunker Gold", text)


def ask_numbers(window, title, questions):
    """Ask for some numbers. questions: text -> (suggestion, lowest, highest).

    Returns the answers as a list, or None if the user pressed Cancel.
    """
    dialog = QDialog(window, windowTitle=title)
    form, boxes = QFormLayout(dialog), []
    for text, (suggestion, lowest, highest) in questions.items():
        box = QSpinBox(minimum=lowest, maximum=highest, value=suggestion)
        form.addRow(text, box)
        boxes.append(box)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)
    return [box.value() for box in boxes] if dialog.exec() == QDialog.DialogCode.Accepted else None


def open_window(program=None, observation=None, visit=None, token=None):
    """Start the app. This only returns when the window is closed."""
    app = QApplication(sys.argv[:1])
    app.setApplicationName("Spelunker Gold")
    pg.setConfigOptions(antialias=False)
    background.start()
    window = Window(token)
    window.show()
    if program:
        window.open_program(program, observation, visit)
    app.exec()
    # Don't wait for work in the background. Files get their real name only when they are
    # complete, so nothing half-finished stays behind under a real name.
    os._exit(0)
