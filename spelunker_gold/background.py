"""Runs slow work in the background, so that the window never freezes.

    run(work, done, failed)

calls work() in the background. When it is ready, done(result) is called, or failed(error)
if something went wrong. Those two are called in the window's own thread, because only that
thread may change what is on the screen.
"""
from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import QObject, Qt, Signal, Slot

long_jobs = ThreadPoolExecutor(1)   # one at a time: downloads, fits, the model and Spelunker
short_jobs = ThreadPoolExecutor(3)  # three at a time: telemetry


class WindowThread(QObject):
    """Passes function calls on to the window's thread."""
    request = Signal(object)

    def __init__(self):
        super().__init__()
        self.request.connect(self.call, Qt.ConnectionType.QueuedConnection)

    @Slot(object)
    def call(self, function):
        function()


_window = None


def start():
    """Call this once, in the window's thread."""
    global _window
    _window = WindowThread()


def in_window(function, *values):
    """Call a function in the window's thread."""
    _window.request.emit(lambda: function(*values))


def run(work, done, failed, pool=long_jobs):
    def job():
        try:
            result = work()
        except Exception as error:
            in_window(failed, error)
        else:
            in_window(done, result)
    pool.submit(job)
