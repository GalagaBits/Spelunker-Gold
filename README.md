# Spelunker Gold
Exploring and detecting anomalies on the JWST using guide star data.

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
Zoom by dragging; double-click to reset.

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
- **Fit errors**: Gaussian-fit series (and major/minor width) are drawn with a
  shaded ±1σ band from their per-frame fit errors, also shown on hover. Flux,
  jitter and mnemonics have no per-frame errors. A few absurd errors are cut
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
- The y-axis shows the middle 99% of values so failed fits don't flatten the
  plot. Double-click to see the full range.
- **Download CSV** saves the plotted database values.
- Follows your system's light or dark mode.

Files: `app.py` (page, plots and mnemonics), `db.py` (queries), `kalman.py`
(Kalman filter and RTS smoother), `assets/style.css`.
