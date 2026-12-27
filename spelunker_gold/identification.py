"""The big pictures that Webb takes to find guide stars, called the identification (ID) images.

This works out the coordinates of the ID images of a program, and merges them into one picture of the sky.
skymap.py shows the result, with all guide stars.

The coordinates in the file itself can't be used: they put the guide star in the exact middle and ignore how
Webb was turned. So we compare the stars in the picture with the Gaia catalog:

    find_stars()   finds the bright spots in the picture
    gaia_stars()   gets the real stars around the guide star, with their coordinates
    match()        tries the spots near the place where Webb expected the guide star, and keeps the one where
                   most other stars fit too
"""
from concurrent.futures import ThreadPoolExecutor

import numba
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

from spelunker_gold import downloads

PIXEL = 0.069 / 3600     # the size of a pixel on the sky, in degrees
AROUND = 0.055           # how far from the guide star we look for Gaia stars, in degrees
TRACKED = 2 / 3600       # Webb tracks the brightest star within this distance of the listed place, in degrees
NEARBY = 0.15            # images and guide stars farther apart than this are in different fields, in degrees
FEWEST_MATCHES = 4       # with fewer matching stars, the coordinates are only approximate
SEARCH = 200             # the guide star is at most this many pixels from its expected place (120 in our tests)

# The guiders' optics bend the picture by up to 27 pixels. These numbers, used with terms(), turn straight positions
# into bent ones. They come from Webb's official table of its instruments, called SIAF (version PRDOPSSOC-075), from
# FGS1_FULL and FGS2_FULL. The Python package pysiaf has that table. We turned its numbers around, because it only
# needs them here from the sky to the picture, and set them to pixels of 0.069 arcseconds (error: under 0.05 pixels).
BEND = {
    "GUIDER1": [
        (1011.501, 1023.500), (0.012, 986.696), (2.452, 13.785), (0.187, -1.046),
        (-0.169, -0.065), (1009.339, -28.981), (10.054, 4.506), (-1.276, 0.533),
        (-0.195, -0.406), (6.907, 4.034), (0.025, -1.243), (-0.134, -0.276),
        (-1.004, 0.019), (-0.236, -0.162), (-0.294, -0.077),
    ],
    "GUIDER2": [
        (1011.500, 1023.500), (-0.008, 989.054), (-1.739, 13.992), (-0.101, -0.945),
        (0.098, -0.401), (1016.687, 16.947), (9.809, -2.825), (-1.252, -0.286),
        (-0.149, 0.351), (-4.133, 3.997), (-0.166, -1.225), (0.199, -0.085),
        (-1.222, -0.068), (-0.142, 0.121), (-0.001, -0.072),
    ],
}

# From dark sky to bright stars: the colors of the first test image that Webb's guider took, in 2022
COLORS = ["#421600", "#511b01", "#6d2401", "#903102", "#af3e03", "#cd4d06", "#eb5e07", "#f7760d", "#f9901f",
          "#fca439", "#ffb752", "#ffc76d", "#ffd68a", "#ffe5a7", "#fff4c8", "#fffdf1"]


# ---------- What MAST has ----------

def list_images(program, token=None):
    """List one ID image for every visit that has any: name, observation, visit and size (in bytes).

    Webb tries again when it can't find the star, so a visit can have several. We take the last one that worked.
    """
    rows = downloads.ask_mast(program, token, "FGS_ID-IMAGE", "fileName,fileSize,observtn,visit,gsacstat")
    rows = [row for row in rows if row["fileName"].endswith("_cal.fits")]
    if not rows:
        raise ValueError(f"MAST has no ID images for program {program}. If it is private, enter a token.")
    table = pd.DataFrame(rows).rename(columns={"fileName": "name", "fileSize": "size", "observtn": "observation"})
    table["worked"] = table["gsacstat"] == "SUCCESSFUL"
    table = table.sort_values(["observation", "visit", "worked", "name"])
    return table.drop_duplicates(["observation", "visit"], keep="last").reset_index(drop=True)


def list_guide_stars(program, token=None):
    """List every guide star that a program really used, in order of time: star, ra, dec and visits."""
    rows = downloads.ask_mast(program, token, "FGS_FINEGUIDE", "gdstarid,gs_ra,gs_dec,observtn,visit,gsstrttm_mjd")
    table = pd.DataFrame(rows).dropna(subset=["gs_ra", "gs_dec"]).sort_values("gsstrttm_mjd")
    table["visits"] = table["observtn"].astype(str) + "." + table["visit"].astype(str)
    stars = table.groupby("gdstarid", sort=False)
    return pd.DataFrame({"ra": stars["gs_ra"].first(), "dec": stars["gs_dec"].first(),
                         "visits": stars["visits"].agg(lambda visits: ", ".join(dict.fromkeys(visits)))}).reset_index()


# ---------- The coordinates of the picture ----------

def read_image(path):
    """Read the picture, its header, and the table of stars that Webb planned to look for.

    The guider adds stripes, so this takes the middle value off every column.
    """
    with fits.open(path) as file:
        image, header = file["SCI"].data[0].astype(float), file[0].header + file["SCI"].header
        planned = file["PLANNED REFERENCE STARS"].data
        planned = np.array(planned[planned["guide_star_order"] == header["GS_ORDER"]])  # for this guide star
    not_read = (image == 0).all(axis=0)  # sometimes only a part of the guider is used, and the rest is filled with 0
    image -= np.median(image, axis=0)
    image[:, not_read] = np.nan
    return image, header, planned


def noise_of(image):
    """How much the empty sky varies: half of the range that holds the middle 68% of the pixels."""
    low, high = np.nanpercentile(image, [16, 84])
    return (high - low) / 2


def find_stars(image):
    """The x and y of the bright spots in the picture, brightest first."""
    image = np.nan_to_num(image)
    smooth = gaussian_filter(image, 1)
    y, x = np.nonzero((smooth == maximum_filter(smooth, 9)) & (smooth > 8 * noise_of(smooth[smooth != 0])))
    height, width = image.shape
    whole = (x > 2) & (x < width - 3) & (y > 2) & (y < height - 3)  # not cut off by the edge
    x, y = x[whole], y[whole]
    order = np.argsort(-smooth[y, x])[:3000]

    # The center of the light in the 5 x 5 pixels around each spot
    down, right = np.mgrid[-2:3, -2:3]
    stars = []
    for x0, y0 in zip(x[order], y[order]):
        light = image[y0 - 2:y0 + 3, x0 - 2:x0 + 3].clip(0)
        stars.append((x0 + (light * right).sum() / light.sum(), y0 + (light * down).sum() / light.sum()))
    return np.array(stars)


def gaia_stars(ra, dec, saved):
    """The RA and Dec of the Gaia stars around a position, brightest first. They are saved for the next time."""
    if saved.exists():
        return np.load(saved)
    from astroquery.mast import Catalogs
    table = Catalogs.query_region(f"{ra} {dec}", radius=AROUND, catalog="Gaia", version=3)
    columns = [np.ma.filled(np.ma.asarray(table[name], float), np.nan) for name in ("ra", "dec", "phot_rp_mean_mag")]
    stars = np.array(columns[:2]).T[np.argsort(columns[2])]
    np.save(saved, stars)
    return stars


def sky_plane(ra, dec):
    """A flat map of the sky with north up and this position at (0, 0). It turns RA and Dec into pixels and back."""
    plane = WCS(naxis=2)
    plane.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    plane.wcs.crval = [ra, dec]
    plane.wcs.crpix = [1, 1]
    plane.wcs.cdelt = [-PIXEL, PIXEL]
    return plane


def terms(points):
    """1, y, y², y³, x, xy, ... up to the fourth power. With these, a straight line can become a bent one."""
    x, y = ((points - 1024) / 1000).T
    return np.column_stack([x ** i * y ** j for i in range(5) for j in range(5 - i)])


def straighten(points, bend):
    """Take the bending out of positions in the picture. This does the opposite of terms(points) @ bend."""
    grid = np.stack(np.meshgrid(np.arange(-50, 2100, 50.0), np.arange(-50, 2100, 50.0)), axis=-1).reshape(-1, 2)
    unbend = np.linalg.lstsq(terms(terms(grid) @ bend), grid, rcond=None)[0]
    return terms(points) @ unbend


def with_ones(points):
    return np.column_stack([np.ones(len(points)), points])


def turn(points, guide_star, header):
    """Turn positions on the map the way Webb was turned, with the guide star at (0, 0)."""
    angle = np.radians(header["GS_V3_PA"] + header["V3I_YANG"])
    east, north = guide_star[0] - points[:, 0], points[:, 1] - guide_star[1]  # east is to the left on the map
    return np.column_stack([-(east * np.cos(angle) - north * np.sin(angle)),
                            east * np.sin(angle) + north * np.cos(angle)])


def expected_place(planned, plane, guide_star, header):
    """Where in the picture Webb expected the guide star.

    The table has the place of each planned star in arcseconds from the middle of the picture (id_x and id_y).
    Take off how far that star is from the guide star, and the place of the guide star is left.
    """
    arcsec = PIXEL * 3600
    places = np.column_stack([1024 - planned["id_x"] / arcsec, 1024 + planned["id_y"] / arcsec])
    on_map = plane.wcs_world2pix(np.column_stack([planned["ra"], planned["dec"]]), 0)
    return np.median(places - turn(on_map, guide_star, header), axis=0)


def match(stars, catalog, guide_star, expected, header):
    """Find where the sky is in the picture.

    stars       x and y in the picture
    catalog     x and y of the Gaia stars on the flat map
    guide_star  x and y of the guide star on the flat map
    expected    x and y in the picture where Webb expected the guide star

    Returns the numbers that to_picture() needs, and how many stars fit. If too few stars fit, we only move the
    picture to the best spot, and don't stretch it.
    """
    bend = np.array(BEND[header["DETECTOR"]])
    straight = straighten(stars, bend)
    turned = turn(catalog, guide_star, header)

    def in_picture(points):
        return np.flatnonzero((points > 0).all(axis=1) & (points[:, 0] < header["SUBSIZE1"]) & (points[:, 1] < 2048))

    # Which spot is the guide star? Try all that are close to the expected place. The brightest 100 spots count
    # twice, because they are the most likely to be real stars.
    brightest, bright = cKDTree(straight[:100]), cKDTree(straight[:300])
    most, best_spot = 0, expected
    for spot in straight[np.hypot(*(straight - expected).T) < SEARCH]:
        moved = turned + spot
        seen = moved[in_picture(moved)][:300]
        points = sum((tree.query(seen)[0] < 8).sum() for tree in (brightest, bright)) if len(seen) else 0
        if points > most:
            most, best_spot = points, spot

    # Pair the stars that are close, fit, and repeat with a smaller distance. The fit may stretch the picture a
    # little, but the two extra rows hold it back when there are only a few stars.
    # Faint spots only help in a crowded field. Elsewhere most of them are bad pixels.
    guess = turned + best_spot
    all_spots = cKDTree(straight) if len(catalog) > 300 else bright
    for closest, tree in ((10, bright), (8, bright), (5, bright), (4, all_spots), (4, all_spots)):
        seen = in_picture(guess)[:400]
        distances, partner = tree.query(guess[seen])
        close = distances < closest
        known = np.vstack([with_ones(turned[seen[close]]), [[0, 600, 0], [0, 0, 600]]])
        wanted = np.vstack([straight[partner[close]], [[600, 0], [0, 600]]])
        answer = np.linalg.lstsq(known, wanted, rcond=None)[0]
        guess = with_ones(turned) @ answer

    if close.sum() < FEWEST_MATCHES:
        answer = np.vstack([best_spot, [1, 0], [0, 1]])

    # Put turning, moving and stretching together. They are straight, so three points on the map say everything.
    three = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    zero, x1, y1 = with_ones(turn(three, guide_star, header)) @ answer
    return (np.array([zero, x1 - zero, y1 - zero]), bend), int(close.sum())


def to_picture(points, straight, bend):
    """Turn positions on the map into positions in the picture, with the numbers from match()."""
    return terms(with_ones(points) @ straight) @ bend


# ---------- The merged picture ----------

def edges(shape, numbers, middle):
    """Find how far the picture reaches on the flat map: left, right, bottom and top. Every 20th pixel is enough."""
    size = int(AROUND / PIXEL)
    x, y = [grid.ravel() for grid in np.meshgrid(np.arange(-size, size, 20), np.arange(-size, size, 20))]
    near = np.hypot(x, y) < size  # the fit is only good close to the picture
    x, y = x[near] + int(middle[0]), y[near] + int(middle[1])
    column, row = to_picture(np.column_stack([x, y]).astype(float), *numbers).T
    inside = (column > 0) & (column < shape[1]) & (row > 0) & (row < shape[0])
    return x[inside].min() - 20, x[inside].max() + 20, y[inside].min() - 20, y[inside].max() + 20


@numba.njit(nogil=True, cache=True)
def redraw(image, straight, bend, left, right, bottom, top):
    """Draw the picture again on the flat map, with north up. Places outside the picture become NaN.

    For every pixel of the map, this does the same as to_picture(), and mixes the four nearest pixels there.
    Numba makes it fast.
    """
    height, width = image.shape
    new = np.full((top - bottom, right - left), np.nan, dtype=np.float32)
    for i in range(new.shape[0]):
        for j in range(new.shape[1]):
            x, y = left + j, bottom + i
            u = (straight[0, 0] + x * straight[1, 0] + y * straight[2, 0] - 1024) / 1000
            v = (straight[0, 1] + x * straight[1, 1] + y * straight[2, 1] - 1024) / 1000
            column, row, k = 0.0, 0.0, 0
            for a in range(5):
                for b in range(5 - a):
                    term = u ** a * v ** b
                    column += term * bend[k, 0]
                    row += term * bend[k, 1]
                    k += 1
            c, r = int(np.floor(column)), int(np.floor(row))
            if 0 <= c < width - 1 and 0 <= r < height - 1:
                across, up = column - c, row - r
                new[i, j] = ((image[r, c] * (1 - across) + image[r, c + 1] * across) * (1 - up)
                             + (image[r + 1, c] * (1 - across) + image[r + 1, c + 1] * across) * up)
    return new


def place(path, plane):
    """Put one ID image on the flat map. Returns the new picture, its edges, its noise, and how many stars fit."""
    image, header, planned = read_image(path)
    ra, dec = header["GS_RA"], header["GS_DEC"]
    catalog = plane.wcs_world2pix(gaia_stars(ra, dec, path.with_name("gaia_stars.npy")), 0)
    guide_star = plane.wcs_world2pix([[ra, dec]], 0)[0]
    expected = expected_place(planned, plane, guide_star, header)
    numbers, matches = match(find_stars(image), catalog, guide_star, expected, header)
    borders = edges(image.shape, numbers, guide_star)
    return redraw(image, *numbers, *borders), borders, noise_of(image), matches


def distance(ra, dec, ra2, dec2):
    """The distance between two positions in degrees. Good enough for the small distances here."""
    across = ((ra - ra2 + 180) % 360 - 180) * np.cos(np.radians(dec2))
    return np.hypot(across, dec - dec2)


def group(images):
    """Put images of the same part of the sky together. Returns a list of (map, table of images)."""
    positions = [fits.getheader(downloads.path_of(name)) for name in images["name"]]
    images = images.assign(ra=[header["GS_RA"] for header in positions], dec=[header["GS_DEC"] for header in positions])
    fields = []
    while len(images):
        ra, dec = images[["ra", "dec"]].iloc[0]
        near = distance(images["ra"], images["dec"], ra, dec) < NEARBY
        fields.append((sky_plane(ra, dec), images[near]))
        images = images[~near]
    return fields


def merge(pictures):
    """Merge pictures of the same part of the sky into one, in color. Returns it with its edges.

    Every picture is divided by its own noise, so that the sky looks the same in all of them.
    """
    from matplotlib.colors import AsinhNorm, LinearSegmentedColormap

    borders = np.array([picture[1] for picture in pictures])
    left, bottom = borders[:, 0].min(), borders[:, 2].min()
    right, top = borders[:, 1].max(), borders[:, 3].max()
    merged = np.full((top - bottom, right - left), np.nan, dtype="float32")
    for picture, (x1, x2, y1, y2), noise, _ in pictures:
        part = merged[y1 - bottom:y2 - bottom, x1 - left:x2 - left]
        there = np.isfinite(picture)  # where pictures overlap, the last one is on top
        part[there] = picture[there] / noise

    colors = LinearSegmentedColormap.from_list("Webb guider", COLORS)
    colors.set_bad(alpha=0)  # NaN: no picture here, so it's see-through and you see the background of the plot
    scale = AsinhNorm(linear_width=3, vmin=-2.7, vmax=200)
    return colors(scale(merged), bytes=True), (left, right, bottom, top)


def smaller_copies(picture):
    """The picture, and copies that are 2, 4, 8... times smaller. The window shows those when you zoom out."""
    sizes = [picture]
    while max(sizes[-1].shape) > 1000:
        last = sizes[-1][:sizes[-1].shape[0] // 2 * 2, :sizes[-1].shape[1] // 2 * 2].astype("uint16")
        four = last[::2, ::2] + last[1::2, ::2] + last[::2, 1::2] + last[1::2, 1::2]
        sizes.append((four // 4).astype("uint8"))
    return sizes


def move_to_tracked(guide_stars, images):
    """Move guide stars to the star that Webb really tracked. Returns the new table and the names of the moved ones.

    Sometimes the listed place is that of a faint star right next to a bright one, while the listed brightness is
    that of the bright one. Webb then tracks the bright one. We checked this with the brightness of 25 guide stars.
    """
    catalogs = [np.load(downloads.path_of(name).with_name("gaia_stars.npy")) for name in images["name"]]
    guide_stars, moved = guide_stars.copy(), []
    for i, star in guide_stars.iterrows():
        for catalog in catalogs:
            away = distance(catalog[:, 0], catalog[:, 1], star["ra"], star["dec"])
            close = np.flatnonzero(away < TRACKED)
            if len(close):
                brightest = close[0]  # the catalog has the brightest stars first
                if away[brightest] > 0.5 / 3600:
                    guide_stars.loc[i, ["ra", "dec"]] = catalog[brightest]
                    moved.append(star["gdstarid"])
                break
    return guide_stars, moved


def merge_program(program, images, guide_stars):
    """Merge the ID images of a program. Returns a title, and the parts of the sky that are far from each other."""
    groups = group(images)
    with ThreadPoolExecutor(3) as pool:  # three images at a time
        jobs = [[pool.submit(place, downloads.path_of(name), plane) for name in table["name"]] for plane, table in groups]
        placed = [[job.result() for job in row] for row in jobs]

    guide_stars, moved = move_to_tracked(guide_stars, images)
    fields, left_over, uncertain = [], guide_stars, []
    for (plane, table), pictures in zip(groups, placed):
        near = distance(left_over["ra"], left_over["dec"], *plane.wcs.crval) < NEARBY
        visits = list(table["observation"].astype(str) + "." + table["visit"].astype(str))
        picture, borders = merge(pictures)
        fields.append({"plane": plane, "sizes": smaller_copies(picture), "edges": borders, "guide_stars": left_over[near],
                       "title": f"Images of visit {', '.join(visits)}"})
        left_over = left_over[~near]
        uncertain += [visit for visit, picture in zip(visits, pictures) if picture[3] < FEWEST_MATCHES]

    title = f"Identification images of program {program}, with its guide stars in the order they were first used."
    if uncertain:
        title += f" Placed only approximately, because it has too few stars: image of visit {', '.join(uncertain)}."
    if moved:
        title += (f" Drawn at the bright star that Webb tracked, because the listed place is a faint star next to it: "
                  f"{', '.join(moved)}.")
    if len(left_over):
        title += f" Guide stars in a field without an image: {', '.join(left_over['gdstarid'])}."
    return {"title": title, "fields": fields}
