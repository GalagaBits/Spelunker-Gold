# Spelunker Gold

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/logo_dark.png">
  <img src="images/logo.png" alt="Spelunker Gold">
</picture>

---

A desktop app to explore JWST guide star data and find anomalies in it. It extends
[Spelunker](https://github.com/GalagaBits/JWST-FGS-Spelunker).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/screenshot_dark.png">
  <img src="images/screenshot.png" alt="The app, zoomed in on two shaking events">
</picture>

*Two shaking events in program 1366. The plots show the guide star, its jitter, and where the fine steering mirror (FSM) was told to go.*

## Install

You need [Git](https://git-scm.com/downloads) and
[Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install). Then run these lines
in a terminal:

```bash
git clone https://github.com/GalagaBits/Spelunker-Gold.git
cd Spelunker-Gold
conda create -n spelunker-gold python=3.11
conda activate spelunker-gold
pip install -e .
```

The app itself is only 5 MB, but the packages it needs take about 3.3 GB. So the last line can take a few minutes. You only have to install once.

On Linux, the window also needs some system libraries. On Ubuntu, install them with:

```bash
sudo apt-get update
sudo apt-get install -y libqt6webenginewidgets6 libgl1
```

## Start

Every time you open a new terminal, activate the environment first:

```bash
conda activate spelunker-gold
spelunker-gold 1534
```

`1534` is a JWST program ID. You can also leave it out and type one in the app.

| Command | What it opens |
|---|---|
| `spelunker-gold` | The app, without a program |
| `spelunker-gold 1534 --obs 2` | Only observation 2 |
| `spelunker-gold 1534 --obs 2 --visit 1` | Observation 2, starting with visit 1 |
| `spelunker-gold 1534 --folder ~/jwst` | Program 1534, with its files kept in `~/jwst` (the folder must exist) |

The first time you open a visit, the app downloads it and fits every frame. After that, it uses the
saved files. They are in `spelunker_outputs`, in the folder where you started the app.

## Features

**Plots**

| Feature | How to use it |
|---|---|
| Zoom in | Drag over a plot |
| Zoom in or out in time only | Click **+** or **−** in the toolbar at the top right |
| Move in time | Choose **Pan** in the toolbar, then drag |
| See the whole visit again | Double-click, or press Home |
| Change the height of one plot | Move the mouse over it and click **+** or **−** |
| Choose what to plot | Tick it in the list on the right |
| Put all lines in one plot | Choose **Combined**. Each line then shows how far it is from its median, in σ. |
| Save a picture | Click the camera in the toolbar |

**Guide star**

| Feature | How to use it |
|---|---|
| See the star at any moment | Click a plot |
| Show the fit on the star | Tick **Crosshair** for its center, or **Contour** for its shape |
| Play the frames | Press Space |
| Go one frame back or on | Press the left or right arrow key |

**Anomalies**

| Feature | How to use it |
|---|---|
| Find anomalies with the trained model | Click **Run model on this visit** |
| Go to the next anomaly | Click its type in the list below the button |
| Find sudden jitter | Move the **Jitter threshold**. Orange lines show the alarms. |

The model finds shaking, blur, movement, shape changes, pixel flashes and lost stars. It can be wrong,
so always look at the data too.

**Visits and extra windows**

| Feature | How to use it |
|---|---|
| Open several visits together | Tick them in the visit menu, then press **Open** |
| Bin the flux | **Plot > Binned flux** |
| Look for repeating signals | **Plot > Periodogram** |
| See the guide stars on the sky | **Plot > Identification images** (about 66 MB per picture) |
| See where each file starts | **Plot > File changes** |
| List the guide stars or files | **Info > Guide stars** or **Info > Files** |
| Save the time and flux | **File > Save time and flux as text** |

All times are Modified Julian Dates (MJD, in UTC).

## Telemetry

Telemetry is what the telescope measured itself. Each series has a code, called a mnemonic. To plot one,
tick it under **Telemetry** in the list.

This needs a free MAST token. Create one at [auth.mast.stsci.edu](https://auth.mast.stsci.edu) and paste it
in the box under the program ID. The app never saves it. Private programs need a token too.

These are the mnemonics in the app:

| Mnemonic | Name in the app | What it is |
|---|---|---|
| `SA_ZATTEST1` to `SA_ZATTEST4` | Pointing + roll 1 to 4 | Where the telescope points and how it is rolled (a quaternion, so use all four together) |
| `SO_ZFXPOSNS` | FSM X (rad) | Angle of the fine steering mirror, which keeps the star steady |
| `SO_ZFYPOSNS` | FSM Y (rad) | The same, in Y |
| `SA_ZADUCMDX` | FSM X command (″) | Where that mirror was told to go, as an angle on the sky |
| `SA_ZADUCMDY` | FSM Y command (″) | The same, in Y |
| `SO_ZAOSTMPS` | Aft optics (K) | Temperature of the aft optics, which hold the third mirror and the fine steering mirror, measured at the radiator |
| `SA_ZFGINSTCT` | Onboard counts | Brightness of the guide star, measured on board |
| `SA_ZFGGSPOSX` | Onboard X position | Position of the guide star, measured on board |
| `SA_ZFGGSPOSY` | Onboard Y position | The same, in Y |
| `SA_ZFGPSFX` | Onboard star width X | Width of the guide star, measured on board |
| `SA_ZFGPSFY` | Onboard star width Y | The same, in Y |
| `SA_ZMOMMAG` | Stored momentum | Total momentum of the observatory (Nms) |
| `IFGS_ENGG1_FPATEMP` | FGS1 detector (K) | Temperature of the guider 1 detector |
| `IFGS_ENGG2_FPATEMP` | FGS2 detector (K) | Temperature of the guider 2 detector |
| `IFGS_ENGG1_ASICTEMP` | FGS1 electronics (K) | Temperature of the guider 1 electronics |
| `IFGS_ENGG2_ASICTEMP` | FGS2 electronics (K) | Temperature of the guider 2 electronics |
| `INIS_FWMTRCURR` | NIRISS wheel current | Current of the NIRISS filter wheel motor |

These three are shown as events above the plots:

| Mnemonic | Name in the app | What it marks |
|---|---|---|
| `SA_ZHGAUPST` | Antenna moving | The high-gain antenna is moving |
| `SA_ZMOMUNLST` | Momentum unload | The telescope is getting rid of stored momentum |
| `SA_ZFGCOSRAY` | Cosmic-ray flag | The guider flagged a cosmic ray |

To learn more:

- [Using the Engineering Data Portal](https://outerspace.stsci.edu/spaces/MASTDOCS/pages/113771415/Using+the+Engineering+Data+Portal):
  the guide to JWST engineering telemetry
- [Engineering Data Portal](https://mast.stsci.edu/portal/Mashup/Clients/jwstedb/jwstedb.html): search and download
  any mnemonic in your browser
- [Mnemonic lookup](https://mast.stsci.edu/viz/docs/info.html): get the official description of a mnemonic, for example
  [`SO_ZFXPOSNS`](https://mast.stsci.edu/viz/api/v0.1/info/mnemonics?name=SO_ZFXPOSNS)
- [Using MAST APIs](https://outerspace.stsci.edu/spaces/MASTDOCS/pages/113771434/Using+MAST+APIs): the rules and tokens
- [MAST API documentation](https://mast.stsci.edu/api/v0/): how to search and download from code
- [astroquery.mast](https://astroquery.readthedocs.io/en/latest/mast/mast.html): the same, from Python
