"""Spelunker Gold: a desktop app that extends Spelunker.

Where to find things:

    cli.py              the one-line command that starts the app
    window.py           the window: menus, the right column, and what happens when you click
    visit_menu.py       the drop-down menu to choose one or more visits
    plots.py            the plots on the left, together with plots.html and plots.js (Plotly)
    star.py             the picture of the guide star
    background.py       runs slow work without freezing the window

    downloads.py        finds and downloads guide star files
    visit.py            everything about one visit: images, fits and jitter. It also joins several visits.
    fitting.py          fits a Gaussian to every frame, and keeps the results in a CSV
    gaussfit.py         the fast fitter that fitting.py uses
    jitter.py           measures jitter and finds the alarms
    model.py            the trained neural network that names anomalies
    telemetry.py        downloads the telescope's own measurements
    identification.py   merges the big pictures that Webb used to find the guide stars, with coordinates
    skymap.py           the window that shows them
    spelunker_tools.py  uses the original Spelunker's functions
"""
