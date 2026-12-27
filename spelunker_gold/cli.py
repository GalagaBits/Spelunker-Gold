"""The command that starts the app:

    spelunker-gold 1534                    open a program
    spelunker-gold 1534 --obs 2            only one observation
    spelunker-gold 1534 --obs 2 --visit 1  start with this visit
"""
import argparse
import os


def main():
    parser = argparse.ArgumentParser(prog="spelunker-gold", description="Explore JWST guide star data.")
    parser.add_argument("program", nargs="?", type=int, help="the program ID, for example 1534")
    parser.add_argument("--obs", type=int, help="open only this observation")
    parser.add_argument("--visit", type=int, help="start with this visit")
    parser.add_argument("--folder", default=".", help="where to keep spelunker_outputs (default: this folder)")
    parser.add_argument("--token", default=os.environ.get("MAST_API_TOKEN"),
                        help="your MAST token, for telemetry and private programs")
    options = parser.parse_args()
    os.chdir(options.folder)

    # Import the window only now, so that "spelunker-gold --help" answers right away.
    from spelunker_gold.window import open_window
    open_window(options.program, options.obs, options.visit, options.token)
