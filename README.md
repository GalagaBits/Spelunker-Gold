# Spelunker Gold

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/logo_dark.png">
  <img src="images/logo.png" alt="Spelunker Gold">
</picture>

---

Exploring and detecting anomalies on the JWST using guide star data.

## Install

```bash
conda activate spelunker-gold
pip install -e .
```

## Start

```bash
spelunker-gold 1534                    # open a program
spelunker-gold 1534 --obs 2            # only one observation
spelunker-gold 1534 --obs 2 --visit 1  # start with this visit
```

The first time, it downloads the visit from MAST and fits every frame. The next time, it reads
them from your computer. Everything is kept in `spelunker_outputs/`, inside the folder where you
start the app, or in the folder that you give with `--folder`.

## Use

| To do this | Do this |
|---|---|
| Zoom in | Drag over a plot, sideways for time or in a box for both |
| Move in time | Choose **Pan** in the toolbar at the top right, then drag |
| See the whole visit | Double-click, press Home, or use the house in the toolbar |
| Zoom in on the values of one plot | Move the mouse over it and click **+** or **−** at its top right |
| Put all lines in one plot | Choose **Combined** above the list |
| Choose a frame | Click a plot. The picture of the star changes with it. |
| Show the fit on the star | Tick **Crosshair** for its center, and **Contour** for the line at half of its peak. |
| Play or pause | Space |
| One frame back or on | Left and right arrow keys |
| Change the height of a plot | Drag the numbers at its left |
| Save a picture of the plots | The camera in the toolbar |
| Find anomalies | **Run model on this visit** (or **these visits**), then click a type to go to the next one |

All times are Modified Julian Dates (MJD, in UTC). Above the plots are rows with events: where files
start, jitter alarms, anomalies, and the telemetry events that you tick. In the list, **Model detections**
turns each kind of anomaly on or off, and **Other labels** does so for the visits, the guide stars, the
file starts and the jitter alarms.

Telemetry has four series called **Pointing + roll** (`SA_ZATTEST1` to `SA_ZATTEST4`). Together they
say where the telescope points and how it is rolled, as a quaternion. One of them alone doesn't say
anything about the direction.

**FSM** is the fine steering mirror, the small mirror that keeps the star steady. **FSM X** and **FSM Y**
are where it is, as the angle of the mirror in radians. The two **command** series are where it was told
to go, as an angle on the sky in arcseconds. So their numbers can't be compared directly. **Aft optics**
is the temperature of the part that holds this mirror and the telescope's third mirror.

In the **Combined** plot, every line shows how far it is from its own median, in σ: how much it usually
varies. That way, series with different units fit in one plot. The names still show the real values.

The menu under the token box chooses the visits. Click a name to open one visit or a whole observation, or
tick several visits, also of different observations, and press **Open**. They are then shown together, in
order of time. The empty time between them, which can be months, is cut short. The time axis still shows the
real MJD. The tables in the **Info** menu cover all open visits. The **Fit**, **Plot** and **Export** menus
use the visit of the current frame.

The menus **Fit**, **Plot**, **Export** and **Info** hold the original Spelunker's functions.

**Plot > Identification images** is new. It merges the big pictures that Webb took to find the guide stars, of
all visits, into one plot with coordinates and all guide stars of the program. Each picture is about 66 MB, so
the app asks before it downloads them. The coordinates come from matching the stars with the Gaia catalog,
because the ones in the files are only placeholders. The correction for the guiders' optics is Webb's official
one (SIAF). A few guide stars are listed at a faint star next to the bright one that Webb really tracked.
Those are drawn at the bright star, and the text above the plot names them. If a picture has too few stars, it
is placed approximately, and the title says so.

The buttons at the top right of each plot are zoom (drag a box), pan (drag to move), plus, minus and home,
which shows the whole plot again. Scrolling zooms too.

## Files

| In `spelunker_outputs/` | What it is |
|---|---|
| `mastDownload/` | The guide star files from MAST, where Spelunker puts them too |
| `gaussfits/` | One CSV per visit with the fit of every frame. The columns are explained in `fitting.py`. |
| `anomalies/` | One CSV per program with what the model found, in every visit it has run on |
| `telemetry/` | One CSV for every telemetry series that you ticked |

## Good to know

- **The model can be wrong.** It often calls the start of a file "movement" and the end "lost star",
  which can simply be guiding that starts or stops.
- **X and Y width can swap** from one frame to the next, because the fit can swap its two sides.
  The larger and smaller width don't have that problem, and theta is the angle of the larger one.
- **The plots show the middle 99% of the values**, so the most extreme ones can be outside the picture.
- **Telemetry and private programs need a MAST token.** Enter it in the box under the program ID, or
  set `MAST_API_TOKEN` before you start the app. The app never saves it. You can create one at
  [auth.mast.stsci.edu](https://auth.mast.stsci.edu).

## Code

Start reading in `spelunker_gold/__init__.py`, which says what every file does.