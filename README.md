# Spelunker Gold
Exploring and detecting anomalies on the JWST using guide star data.

This branch has two things:

- **The desktop app** (`spelunker_gold/`), described first. It extends
  [Spelunker](https://github.com/GalagaBits/JWST-FGS-Spelunker) and needs no database.
- **The research version** (everything else), described under [Research version](#research-version).

# Desktop app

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
| Play or pause | Space |
| One frame back or on | Left and right arrow keys |
| Change the height of a plot | Drag the numbers at its left |
| Save a picture of the plots | The camera in the toolbar |
| Find anomalies | **Run model on this program**, then click a type to go to the next one |

All times are Modified Julian Dates (MJD, in UTC). Above the plots are rows with events: where files
start, jitter alarms, anomalies, and the telemetry events that you tick.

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
real MJD. **Labels** turns the names of the visits and the guide stars above the plots on or off. The tables
in the **Info** menu cover all open visits. The **Fit**, **Plot** and **Export** menus use the visit of the
current frame.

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
| `anomalies/` | One CSV per program with what the model found |
| `telemetry/` | One CSV for every telemetry series that you ticked |

## Good to know

- **The model can be wrong.** It often calls the start of a file "movement" and the end "lost star",
  which can simply be guiding that starts or stops.
- **X and Y width can swap** from one frame to the next, because the fit can swap its two sides.
  The larger and smaller width don't have that problem, and theta is the angle of the larger one.
- **The plots show the middle 99% of the values**, so the most extreme ones can be outside the picture.
- **Telemetry and private programs need a MAST token.** Enter it in the box under the program ID, or
  set `MAST_API_TOKEN` before you start the app. The app never saves it. You can create one at
  [auth.mast.stsci.edu](https://auth.mast.stsci.edu). It expires after 10 days without use, or 60
  days after you create it.

## Code

Start reading in `spelunker_gold/__init__.py`, which says what every file does.

# Research version

The database, the web app, the anomaly catalog and the training of the model.

## Setup

Requires Python 3.11 and Docker (for PostgreSQL).

```bash
conda create -n spelunker-gold python=3.11
conda activate spelunker-gold
pip install -r requirements.txt
pip install -e ../JWST-FGS-Spelunker --no-deps   # Spelunker with fit uncertainties
```

The loader needs `gauss2d_fit(return_errors=True)`, which is on the
`spelunker-gold` branch of JWST-FGS-Spelunker and not yet in a PyPI release.

## Quickstart

Downloads the guide star data for JWST program 1534 into `spelunker_outputs/`
and prints the number of frames:

```bash
python quickstart.py
```

## Build the database

```bash
docker compose up -d        # PostgreSQL on localhost:5432
python load_database.py     # creates the tables from schema.sql and fills them
```

Every Gaussian fit is stored with the 1-sigma uncertainty of each parameter
(`amplitude_err`, `x_centroid_err`, …, `background_err`), the square root of
the diagonal of the fit's covariance matrix. The fit is unweighted, so these are
scaled by each frame's residuals: good for comparing frames, rough as absolute
numbers. Failed fits are NULL.

`load_database.py` takes `--pid` (default 1534) and `--obs` to load one
observation. Running it again replaces that program's rows. To use another
server, set `DATABASE_URL`, e.g.
`postgresql://user:password@host:5432/dbname`.

Inspect the result:

```bash
docker compose exec db psql -U spelunker spelunker_gold \
  -c "SELECT file_name, count(*) FROM gaussian_fit JOIN guide_star_file USING (file_id) GROUP BY 1;"
```

### All other programs

`load_fits.py` adds the fits of every guide star visit made for the anomaly
catalog (314 programs, about 180 million frames), including 1-sigma errors:

```bash
python load_fits.py         # skips whatever is already loaded
```

- They are stored compactly in `fit_series`, one row per file with one array
  element per frame, about 8 GB **on the external drive**. Connect the drive
  before starting the database. Without it, use
  `FIT_STORAGE=./no_fits docker compose up -d`; only program 1534 then works.
- Use the `frame_fit` view for normal one-row-per-frame queries. Always filter
  by program or file:
  `SELECT time_mjd, x_centroid FROM frame_fit WHERE program_id = 1080;`
- Differences from Spelunker's fits: hot pixels are left out, failed fits are
  NULL, and there is no optimized photometry. For program 1534 (one file compared)
  the two agree to 0.1% in position, amplitude and width, 1% in errors and
  about 3% in background.

## Explorer (web app)

A web page for searching the database and plotting any part of it:

```bash
docker compose up -d
python app.py               # then open http://127.0.0.1:8050
```

The sidebar on the right chooses the program, observations, visits, which
parameters to plot (Gaussian fit parameters and optimized photometry),
JWST engineering mnemonics, the layout and the time binning. Everything is
drawn on one plot with one time axis; long gaps (such as months between
observations) are hidden from the axis and each observation is labeled.
Zoom by dragging; double-click to reset. The pan tool moves through time only.

- **Stacked** shows one panel per line, all sharing the time axis.
  **One axis** standardizes every line, as (value − median) / robust std dev,
  so lines in different units can be overlaid.
- **Major width / Minor width** are the larger and smaller of |x std dev| and
  |y std dev|. The fitter sometimes swaps which axis it calls x and y, so these
  stay steady where the raw std devs flip. **Jitter** is
  sqrt(x_scatter² + y_scatter²) in pixels, where each scatter is the centroid's
  standard deviation over a rolling ~1 s (16 frames) within a file. All three
  are computed when you query, not stored.
- **Mnemonics** come from Spelunker's `mnemonics()` and need a MAST API token
  (paste it in the sidebar, or set `MAST_API_TOKEN` before starting the app).
  Onboard measurements are dotted lines in the color of the matching ground
  measurement (e.g. onboard counts with optimized flux); others are grey.
  Events (high-gain antenna moves, momentum unloads, cosmic-ray flags) get a
  slim Events row at the bottom with one track each, and events longer than a
  few seconds are also shaded across the plot. Mnemonics added: onboard counts,
  position and PSF width, FGS1/FGS2 detector and electronics temperatures,
  stored momentum, NIRISS filter wheel current, HGA, momentum unloads and the
  cosmic-ray flag.
- **Jitter anomalies** are marked with an orange line down every panel and a
  warning sign on top (hover for its number and size); the sidebar shows how many
  there are. A frame is anomalous when jitter > normal + k × σ. *Normal* is the
  median jitter of its file. σ is the frame's jitter error, propagated from the
  X and Y centroid fit errors in its 16-frame window:
  σ² = Σ[(xᵢ − x̄)² σxᵢ² + (yᵢ − ȳ)² σyᵢ²] / ((n − 1) · jitter)².
  Set k with the slider or by typing it (default 5). Anomalous frames less than
  1 s apart count as one alarm. Every frame is always tested, whatever the time
  bins, so a short alarm may not stand out in a binned line: choose **None** to
  see it. Only high jitter counts. Broken fits (e.g. after the guide star is lost)
  have huge errors, so they do **not** raise an alarm.
- **Fit errors**: Gaussian-fit series (and major/minor width and jitter) are drawn with a
  shaded ±1σ band from their per-frame fit errors, also shown on hover. Flux
  and mnemonics have no per-frame errors. A few absurd errors are cut
  off one data range beyond the data so they don't stretch the axis.
- **Kalman filters** fuse several time series into one. Press **+ Add filter**,
  pick the series to combine in its dropdown (Gaussian fit parameters, derived
  series or line mnemonics), and set the smoothing with the slider or by typing
  seconds. Each filter draws one new line, in the units of the **first** series
  picked, with a shaded ±1σ band (the smoother's uncertainty in the fused value,
  not the spread of the data; also shown on hover). In Stacked mode the filter
  gets its own panel with the first series faded behind it. **Remove** deletes a
  filter. A filter with one series is a plain smoother.

  How it fuses (`kalman.py`): the first series is the reference. Within each
  file, every other series is calibrated against the smoothed reference
  (value ≈ offset + scale × reference), because the onboard position frame and
  offsets change from file to file. Gaussian-fit series use their per-frame
  fit errors as relative weights (a frame with twice the error counts a quarter
  as much; the overall noise level still comes from the data), so bad frames
  barely pull the line. Binned errors are 1.2533 / sqrt(Σ 1/error²). Each other
  series' noise is the scatter left after that
  fit, inflated when the leftover error drifts slowly (as for temperatures), so
  series that don't track the reference barely count. Then every measurement
  goes through one random-walk Kalman filter in time order, followed by a
  Rauch-Tung-Striebel backward pass, so the result doesn't lag. The status line
  flags series that add little (|r| < 0.3 with the reference within files).
  Fusing works best for series that measure the same thing (X centroid with
  onboard X position, optimized flux with onboard counts); fusing unrelated
  quantities gives a line with no clear meaning. It works on the plotted points,
  so it follows the time-bin setting.
- **Auto** binning keeps plots under 20,000 points by taking the median of
  each time bin. Choose **None** to see every frame.
  At most 8,000 points per line are drawn at once, always keeping the highest
  and lowest, and zooming in loads the rest.
- The y-axis shows the middle 99% of values so failed fits don't flatten the
  plot. Double-click to see the full range.
- **Download CSV** saves the plotted database values.
- Follows your system's light or dark mode.

Files: `app.py` (page, plots and mnemonics), `db.py` (queries), `kalman.py`
(Kalman filter and RTS smoother), `anomaly.py` (jitter alarms), `assets/style.css`.

## Anomaly catalog

A website with every anomaly found in 1,818 visits, sorted into 21 types, each
instance drawn with its start and end, plus a Discoveries page:

```bash
python app.py               # then open http://127.0.0.1:8050/anomalies/
python load_anomalies.py    # optional: put the catalog into PostgreSQL
```

`load_anomalies.py` fills two tables, `anomaly_type` and `anomaly` (columns are
explained in `anomaly_schema.sql`). The website reads its own files in
`anomaly_site/data/` (about 90 MB), so it works without the database.
The Methods page explains how anomalies were found and the limits.

### Neural network version

Open http://127.0.0.1:8050/anomalies/?v=ml, or use the switch at the top of the
catalog. In the main app, tick kinds under **Neural network anomalies** to shade
them on the plot and list them in the Events row. Two networks can be compared
there: one trained on simulated events, one also trained on your labels.

The network (`ml/`) learned from fake anomalies added to real, quiet guide star
images. To rebuild everything (needs PyTorch, SciPy and the external drive):

```bash
python ml/simulate.py       # fake events drawn into real images, then refitted
python ml/train.py          # train the network (uses the GPU if there is one)
python ml/catalog.py        # run it over all real files and build the website data
python ml/evaluate.py       # performance plots
python load_anomalies.py    # put the catalogs into PostgreSQL
```

### Labelling by hand

Open http://127.0.0.1:8050/anomalies/?v=ml#/label and press a number key for what
you see. Answers go into the `label` table; `label_task` says who found each
event and what they called it (columns are explained in `label_schema.sql`).
`python ml/choose_labels.py` made the list; it refuses to run again once labels
exist.

### Training on your labels

This makes a third catalog, http://127.0.0.1:8050/anomalies/?v=labels, and the
table `ml_anomaly_labels`. The first network and its catalog are kept.

```bash
docker compose exec -T db psql -U spelunker spelunker_gold < ml/export_labels.sql \
  > /Volumes/GalagaResearch/Developer/spelunker_gold_ml/labels.csv
python ml/train_on_labels.py   # train, and test on programs left out of training
python ml/catalog.py labels    # run it over all real files
python load_anomalies.py
```

The labels can't also grade the final network, because it has seen them. Its
Performance page shows the result of training without some programs and testing
on those. A new test of the final network needs new labels.

`data.py` reads the fits, `model.py` holds the network, and `gaussfit.py` is the
fast Gaussian fitter. Training data, model and website files are stored in
`/Volumes/GalagaResearch/Developer/spelunker_gold_ml`; set `ML_SITE` if you move
its `site` folder (`site_labels` must be next to it).
