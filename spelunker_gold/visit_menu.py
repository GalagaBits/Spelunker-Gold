"""The drop-down menu to choose visits. You can tick several, also of different observations."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QMenu, QPushButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget, QWidgetAction,
)

from spelunker_gold import downloads


class VisitMenu(QPushButton):
    chosen = Signal(list)  # the visits to open: a list of (observation, visit)

    def __init__(self):
        super().__init__("Observations and visits")
        self.files = None  # the table with all files of the program
        self.opened = []   # the visits on the screen
        self.just_ticked = False

        self.tree = QTreeWidget(headerHidden=True)
        self.tree.setMinimumSize(290, 320)
        self.tree.itemPressed.connect(self.on_pressed)
        self.tree.itemChanged.connect(self.on_ticked)
        self.tree.itemClicked.connect(self.on_clicked)
        self.open_button = QPushButton(clicked=lambda: self.choose(self.ticked()))

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.addWidget(QLabel("Tick what to show together,\nor click a name to open only that."))
        layout.addWidget(self.tree)
        row = QHBoxLayout()
        row.addWidget(QPushButton("All", clicked=lambda: self.tick(self.visits())))
        row.addWidget(QPushButton("None", clicked=lambda: self.tick([])))
        row.addWidget(self.open_button, stretch=1)
        layout.addLayout(row)

        self.popup = QMenu(self)
        action = QWidgetAction(self.popup)
        action.setDefaultWidget(content)
        self.popup.addAction(action)
        self.popup.aboutToShow.connect(lambda: self.tick(self.opened))
        self.setMenu(self.popup)
        self.setEnabled(False)  # until a program is open

    def fill(self, files):
        """Show the observations and visits of a program."""
        self.files = files
        self.tree.blockSignals(True)
        self.tree.clear()
        for observation, table in files.groupby("observation"):
            group = QTreeWidgetItem(self.tree, [f"Observation {observation}"])
            # "AutoTristate": ticking an observation ticks all its visits, and the other way around.
            group.setFlags(group.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsAutoTristate)
            for number in table["visit"].unique():
                line = QTreeWidgetItem(group, [f"Visit {number}"])
                line.setData(0, Qt.ItemDataRole.UserRole, (int(observation), int(number)))
                line.setCheckState(0, Qt.CheckState.Unchecked)
            group.setExpanded(True)
        self.tree.blockSignals(False)
        self.setEnabled(True)

    def lines(self):
        """All lines with a visit."""
        groups = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        return [group.child(i) for group in groups for i in range(group.childCount())]

    def visit_of(self, line):
        return tuple(line.data(0, Qt.ItemDataRole.UserRole))

    def visits(self):
        return [self.visit_of(line) for line in self.lines()]

    def ticked(self):
        return [self.visit_of(line) for line in self.lines() if line.checkState(0) == Qt.CheckState.Checked]

    def tick(self, visits):
        """Tick these visits and no others."""
        self.tree.blockSignals(True)
        for line in self.lines():
            ticked = self.visit_of(line) in visits
            line.setCheckState(0, Qt.CheckState.Checked if ticked else Qt.CheckState.Unchecked)
        self.tree.blockSignals(False)
        self.tree.viewport().update()
        self.show_size()

    def show_size(self):
        """Write on the button how many visits are ticked, and how much still has to be downloaded."""
        visits = self.ticked()
        size = downloads.missing(files_of(self.files, visits))["size"].sum() / 1e6
        text = f"Open {len(visits)} visit{'' if len(visits) == 1 else 's'}"
        self.open_button.setText(text + (f" ({size:,.0f} MB to download)" if size else ""))
        self.open_button.setEnabled(len(visits) > 0)

    def on_pressed(self, *_):
        self.just_ticked = False

    def on_ticked(self, *_):
        self.just_ticked = True
        self.show_size()

    def on_clicked(self, line, _):
        """A click on a checkbox only ticks it. A click on a name opens that visit, or that whole observation."""
        if not self.just_ticked:
            inside = [line.child(i) for i in range(line.childCount())] or [line]
            self.choose([self.visit_of(one) for one in inside])

    def choose(self, visits):
        self.popup.close()
        self.chosen.emit(visits)

    def show_opened(self, visits):
        """Write on the menu which visits are on the screen."""
        self.opened = visits
        names = downloads.readable(visits)
        if len(visits) > 1:
            names = f"{len(visits)} visits: {names}"
        self.setText(names if len(names) < 38 else names[:36] + "…")
        self.setToolTip(downloads.readable(visits, "\n"))


def files_of(files, visits):
    """The rows of the table with files that belong to these visits."""
    return files[[pair in visits for pair in zip(files["observation"], files["visit"])]]
