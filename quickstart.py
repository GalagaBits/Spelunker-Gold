"""Spelunker quickstart: download the guide star data for one JWST program."""

import spelunker

# Downloads every FGS fine-guide file for program 1534 from MAST
# into ./spelunker_outputs/ and joins them into one time series.
spk = spelunker.load(pid=1534)

print(f"Number of frames: {len(spk.fg_array)}")
