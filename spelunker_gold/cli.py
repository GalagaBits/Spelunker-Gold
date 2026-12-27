"""The command that starts the app:

    spelunker-gold 1534                    open a program
    spelunker-gold 1534 --obs 2            only one observation
    spelunker-gold 1534 --obs 2 --visit 1  start with this visit
"""
import argparse
import os
import sys
from pathlib import Path

APP_NAME = "Spelunker Gold"


def use_app_name():
    """On a Mac, the Dock and the menu bar show the name of the running file, which is "python".

    So make a link to Python that is called "Spelunker Gold", and start again through that link.
    """
    if sys.platform != "darwin" or os.environ.get("SPELUNKER_GOLD_NAMED"):
        return  # not a Mac, or this is already the second start
    link = Path(sys.executable).with_name(APP_NAME)
    try:
        if not link.exists():
            link.unlink(missing_ok=True)  # a link to a Python that is gone
            link.symlink_to(Path(sys.executable).name)
        os.environ["SPELUNKER_GOLD_NAMED"] = "1"
        os.execv(link, [str(link), *sys.orig_argv[1:]])  # replaces this process, so nothing below runs
    except OSError:
        pass  # the app works the same, but it is called "python"


def main():
    parser = argparse.ArgumentParser(prog="spelunker-gold", description="Explore JWST guide star data.")
    parser.add_argument("program", nargs="?", type=int, help="the program ID, for example 1534")
    parser.add_argument("--obs", type=int, help="open only this observation")
    parser.add_argument("--visit", type=int, help="start with this visit")
    parser.add_argument("--folder", default=".", help="where to keep spelunker_outputs (default: this folder)")
    parser.add_argument("--token", default=os.environ.get("MAST_API_TOKEN"),
                        help="your MAST token, for telemetry and private programs")
    options = parser.parse_args()
    use_app_name()
    os.chdir(options.folder)

    # Import the window only now, so that "spelunker-gold --help" answers right away.
    from spelunker_gold.window import open_window
    open_window(options.program, options.obs, options.visit, options.token)
