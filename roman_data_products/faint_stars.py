"""Find faint stars in aligned Roman exposures and measure their light curves.

The LMC and bulge use the same F146 code. Cached results store their own settings and those of
upstream steps. Positions are in pixels of the middle exposure. Fluxes are in DN/s.
"""

import json
import shutil
import struct
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import BoundedSemaphore

import asdf
import lz4.block
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import roman_products as rp
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import (
    center_of_mass,
    convolve,
    gaussian_filter,
    label,
    map_coordinates,
    maximum_filter,
    uniform_filter1d,
)
from scipy.signal import fftconvolve
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import lsmr
from scipy.spatial import cKDTree

CACHE = rp.CACHE
HERE = Path(__file__).resolve().parent
ROOT = "stpubdata/roman/public"
F146_ZP = 31.4 - 2.5 * np.log10(54.78)  # AB magnitude of 1 DN/s
DO_NOT_USE = 1
KNOWN_WHITE_DWARF = 4657977695738959104  # Gaia DR4, G = 16.1, in the middle of the field
WORKERS = 8  # Lower this to cap the automatic worker count.
LOST_LIMIT = 0.05

FIELDS = {
    "lmc": {
        "stamps": "stamps.npz",
        "rows": "catalog_rows.parquet",
        "psf": "roman_wfi_epsf_0420.asdf",
        "psf_point": 4,  # grid point of the PSF file nearest the field
        "injected_mags": (21, 27),
        "sky_box": 60,  # stack cells
        "noise_edge": 20,
        "sort_stems": True,
        "prepare_inputs": True,
        "color_bands": ("F087", "F062"),
        # Detector origin of the exposure 109 reference stamp.
        "reference_stamp_origin": (2167, 2156),
        # sample stars: x, y, blended. Each has the typical scatter of similar stars.
        "picks": (
            (296.4, 138.2, False),
            (43.6, 322.0, False),
            (297.9, 332.9, False),
            (112.7, 271.7, False),
            (33.4, 278.8, False),
            (150.3, 288.5, True),
            (320.5, 40.6, True),
        ),
        "finding_views": ((255, 225, 80), (30, 0, 200)),
        "spikes": ((146.0, 59.1), (13.5, 46.9, 71.2)),  # brightest star, spike directions (deg)
        "depth_catalogs": (
            ("Bulge survey field, 29 Sep", "1054/L4/r0105402002001002021_0003", "#f47230"),
            ("LMC, this field, 17 Nov", "1018/L4/r0101801003001001109_0001", "#257de0"),
            ("Outskirts of M13, 4 Nov", "1055/L4/r0105502001001011001_0088", "#00b894"),
        ),
    },
    "bulge": {
        "stamps": "bulge_stamps.npz",
        "rows": "bulge_rows.parquet",
        "observation_date": "2026-09-29",  # reference rows have no exposure times
        "psf": "roman_wfi_epsf_0420.asdf",
        "psf_point": 4,
        "injected_mags": (18, 25),
        "sky_box": 60,
        "noise_edge": 20,
        "sort_stems": False,
        "prepare_inputs": False,
    },
}
FIELDS["galactic_center"] = dict(
    FIELDS["bulge"],
    stamps="galactic_center_stamps.npz",
    rows="galactic_center_rows.parquet",
    observation_date="2026-09-29",
    injected_mags=(16, 24),
)
LIMITS = (50, 20, 10, 7, 5, 5)  # detection limits of the successive rounds, in sigma
ANGLES = 2880  # rays around each halo source
RAY = 12  # half-length of the running median along a ray (px)
SPIKE_LIMIT = 1.5  # mean strength of a spike along 50 px, in units of the ray-to-ray scatter
HALO_FLOOR = 0.7  # in units of the residual stack scatter
GLARE_ERROR = 0.05  # error of the halo and spike model, as a share of its light
RIPPLE = np.arange(1, 8.01, 0.5)  # distances (px) at which the PSF error is measured
GLARE_LIMIT = 70  # in units of the residual stack scatter
# In 66 s exposures the faintest saturated star has Gaia G = 15.9, and the G = 16.1
# white dwarf does not saturate. Use G < 16 for off-image stars.
OFF_IMAGE = (130, 16, 2)  # maximum distance (px), Gaia G limit, inner radius (px)
ARCHIVE_THREADS = 8
POINT_LIMITS = (0.5, 0.4, 0.3)
POINT_LOSS = 0.03
POINT_BINS = tuple(range(21, 27))
GRID = np.arange(-45, 45.01, 0.5)
VARIANCE = 0.033  # (DN/s)^2 of photon noise per DN/s, from the err arrays
BOX = 420  # pixels cut from each color exposure: the field, rotated by about 12 degrees
COLOR_VERSION = "color-cut-v1"


def scatter(v, axis=None):
    return 1.4826 * np.nanmedian(np.abs(v - np.nanmedian(v, axis=axis, keepdims=True)), axis=axis)


def magnitude(flux, zp=F146_ZP):
    return zp - 2.5 * np.log10(np.where(np.asarray(flux) > 0, flux, np.nan))


def _file_key(name):
    stat = (CACHE / name).stat()
    return name, stat.st_size, stat.st_mtime_ns


def _settings_text(settings):
    return json.dumps(settings, sort_keys=True)


@contextmanager
def _atomic_output(path):
    with NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.stem}-", suffix=path.suffix, delete=False
    ) as stream:
        tmp = Path(stream.name)
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def cached(name, settings, build):
    """Load cache/<name>.npz if it was made with the same settings; otherwise build and save it."""
    path, text = CACHE / f"{name}.npz", _settings_text(settings)
    if path.exists():
        with np.load(path) as f:
            if str(f["settings"]) == text:
                print(f"Using {path}.")
                return {k: f[k] for k in f.files}
    start = time.monotonic()
    out = build()
    with _atomic_output(path) as tmp:
        np.savez(tmp, settings=text, **out)
    print(
        f"Saved {path} ({path.stat().st_size / 1e6:.0f} MB) after {time.monotonic() - start:.0f} s."
    )
    return dict(out, settings=text)


def table(d):
    return pd.DataFrame({k: v for k, v in d.items()})


# ---------------------------------------------------------------- inputs
def _input_catalogs(archive, path):
    """Use the full LMC catalog cache or build it in exposure order."""
    if path.exists():
        rows = pd.read_parquet(path)
        stems = sorted(rows.stem.unique())
        if len(stems) >= rp.N_SERIES:
            print(f"Using {path}: {len(stems)} exposures.")
            return rows[rows.stem.isin(stems[: rp.N_SERIES])]
    with ThreadPoolExecutor(ARCHIVE_THREADS) as pool:
        rows = pd.concat(
            pool.map(lambda n: rp._one_catalog(archive, n), range(1, rp.N_SERIES + 1)),
            ignore_index=True,
        )
    with _atomic_output(path) as tmp:
        rows.to_parquet(tmp)
    print(f"Read {rp.N_SERIES} catalogs; kept {len(rows):,} rows and saved them to {path}.")
    return rows


def prepare_inputs(archive, field):
    """Build the LMC inputs with the first notebook's helpers, or check supplied field inputs."""
    settings = FIELDS[field]
    missing = [
        CACHE / settings[key]
        for key in ("stamps", "rows", "psf")
        if not (CACHE / settings[key]).exists()
    ]
    if not missing:
        return
    if not settings["prepare_inputs"]:
        raise FileNotFoundError(f"Missing supplied {field} inputs: {', '.join(map(str, missing))}")
    rows = _input_catalogs(archive, CACHE / settings["rows"])
    curves = rp.catalog_light_curves(rows)
    stamps = rp.cut_stamps(
        archive, curves, cache=CACHE / settings["stamps"], threads=worker_count()
    )
    if CACHE / settings["psf"] in missing:
        rp.roman_psf(archive, stamps, rp.star_positions(curves, stamps), verbose=False)


def _reference_stamp_offset(field):
    """Translate fixed reference positions into the current middle-exposure stamp."""
    f = FIELDS[field]
    x_ref, y_ref = f["reference_stamp_origin"]
    with np.load(CACHE / f["stamps"]) as stamps:
        x0, y0 = stamps["x0"], stamps["y0"]
    middle = len(x0) // 2
    return x_ref - int(x0[middle]), y_ref - int(y0[middle])


def roman_model(field):
    """Roman's PSF: for one native pixel, and averaged over the stack's half-pixel cells."""
    f = FIELDS[field]
    with asdf.open(CACHE / f["psf"], memmap=False) as doc:
        cube = np.array(doc["roman"]["psf"][0, 1, f["psf_point"]])
    c, k = cube.shape[0] // 2, np.array([[0.25, 0.5, 0.25]])
    g = np.arange(-c, c + 1) / 4
    blurred = convolve(convolve(cube, k), k.T)
    return RectBivariateSpline(g, g, cube), RectBivariateSpline(g, g, blurred)


def load_exposures(field):
    """Load images, errors, bad pixels and the affine maps from the middle exposure."""
    f = FIELDS[field]
    with np.load(CACHE / f["stamps"]) as s:
        sci, err, x0, y0 = s["sci"].astype("f4"), s["err"].astype("f4"), s["x0"], s["y0"]
        bad = ~np.isfinite(sci) | ~np.isfinite(err) | ((s["dq"] & DO_NOT_USE) > 0)
    sci[bad], err[bad] = 0, 1
    rows = pd.read_parquet(CACHE / f["rows"])
    stems = rows.stem.unique().tolist()
    if f["sort_stems"]:
        stems.sort()
    groups = dict(
        tuple(rows.dropna(subset=["x_psf", "y_psf", "ra_psf", "dec_psf"]).groupby("stem"))
    )
    middle = len(stems) // 2
    date = (
        groups[stems[middle]].start_time.iloc[0]
        if "start_time" in rows
        else f.get("observation_date")
    )
    epoch = Time(date, scale="utc").jyear if date is not None else None
    ra, dec = groups[stems[middle]][["ra_psf", "dec_psf"]].median()

    def plane(i):
        d = groups[stems[i]]
        sky = np.c_[
            np.ones(len(d)),
            (d.ra_psf - ra) * 3600 * np.cos(np.radians(dec)),
            (d.dec_psf - dec) * 3600,
        ]
        return np.linalg.lstsq(
            sky, np.c_[d.x_psf - float(x0[i]), d.y_psf - float(y0[i])], rcond=None
        )[0]

    planes = [plane(i) for i in range(len(stems))]
    ref = planes[middle]
    inverse = np.linalg.inv(ref[1:].T)
    maps = [(p[0] - p[1:].T @ inverse @ ref[0], p[1:].T @ inverse) for p in planes]
    c = groups[stems[middle]]
    catalog = pd.DataFrame(
        {
            "x": c.x_psf - float(x0[middle]),
            "y": c.y_psf - float(y0[middle]),
            "mag": 31.4 - 2.5 * np.log10(c.psf_flux.where(c.psf_flux > 0)),
            "ra": c.ra_psf,
            "dec": c.dec_psf,
        }
    )
    n = sci.shape[-1]
    catalog = catalog[catalog.x.between(0, n - 1) & catalog.y.between(0, n - 1)]
    return {
        "sci": sci,
        "err": err,
        "bad": bad,
        "maps": maps,
        "stems": stems,
        "catalog": catalog.reset_index(drop=True),
        "sky_origin": (ra, dec),
        "reference_plane": ref,
        "epoch": epoch,
        "input_keys": (_file_key(f["stamps"]), _file_key(f["rows"])),
    }


# ---------------------------------------------------------------- deep image
def stack(sci, err, bad, maps, size, strips=16):
    """Average half-pixel cells after a 4-sigma cut around each cell median.

    Work on one horizontal strip at a time to save memory.
    """
    n = 2 * size
    yy, xx = np.indices(sci.shape[1:])
    pixels = np.stack([xx.ravel(), yy.ravel()]).astype("f4")
    cell = np.empty((len(sci), pixels.shape[1]), dtype="i4")
    for i, (a, m) in enumerate(maps):
        u = np.round((np.linalg.inv(m) @ (pixels - a[:, None]) + 0.5) * 2 - 0.5).astype("i4")
        ok = (u >= 0).all(0) & (u < n).all(0) & ~bad[i].ravel()
        cell[i] = np.where(ok, u[1] * n + u[0], -1)
    value, error = sci.reshape(len(sci), -1), err.reshape(len(err), -1)
    mean, sigma, count = np.zeros(n * n), np.ones(n * n), np.zeros(n * n, int)
    edges = np.linspace(0, n, strips + 1).astype(int) * n
    for lo, hi in pairwise(edges):
        q = (cell >= lo) & (cell < hi)
        c, v, e = cell[q] - lo, value[q].astype(float), error[q].astype(float)
        med = pd.Series(v).groupby(c).median().reindex(range(hi - lo)).values
        k = np.abs(v - med[c]) < 4 * e + 0.1 * np.abs(med[c])
        num = np.bincount(c[k], minlength=hi - lo)
        some = np.maximum(num, 1)
        mean[lo:hi] = np.bincount(c[k], v[k], hi - lo) / some
        sigma[lo:hi] = np.where(num, np.sqrt(np.bincount(c[k], e[k] ** 2, hi - lo)) / some, 1)
        count[lo:hi] = num
    return mean.reshape(n, n), sigma.reshape(n, n), (count == 0).reshape(n, n)


def deep_image(field, ex):
    size = ex["sci"].shape[-1]
    return cached(
        f"{field}_stack",
        {
            "step": "stack-v1",
            "inputs": ex["input_keys"],
            "stems": ex["stems"],
            "bad_bit": DO_NOT_USE,
        },
        lambda: dict(
            zip(
                ("mean", "error", "empty"),
                stack(ex["sci"], ex["err"], ex["bad"], ex["maps"], size),
                strict=True,
            )
        ),
    )


# ---------------------------------------------------------------- fitting all stars together
def cells(v):
    """Pixel coordinate to stack cell."""
    return (v + 0.5) * 2 - 0.5


def psf_half_width(flux):
    return np.where(flux > 2000, 44, np.where(flux > 200, 24, 12))


def psf_pixels(cx, cy, h, n, s):
    o = np.arange(-h * s, h * s + 1)
    i, j = round(cx) + o, round(cy) + o
    return i[(i >= 0) & (i < n)], j[(j >= 0) & (j < n)]


def design(x, y, flux, n, s, psf):
    """Sparse matrix: the PSF of every star (columns) on every pixel or cell (rows)."""
    half = psf_half_width(flux)
    cx, cy = (x + 0.5) * s - 0.5, (y + 0.5) * s - 0.5
    rows, cols, vals = [], [], []
    for h in np.unique(half):
        for k in np.flatnonzero(half == h):
            i, j = psf_pixels(cx[k], cy[k], h, n, s)
            if len(i) and len(j):
                v = psf((j - cy[k]) / s, (i - cx[k]) / s)
                rows.append((j[:, None] * n + i).ravel().astype("i4"))
                cols.append(np.full(v.size, k, dtype="i4"))
                vals.append(v.ravel())
    if not vals:
        return csr_matrix((n * n, len(x)))
    return csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, len(x))
    )


def fit_fluxes(matrix, image, error, empty, start=None, extra=0.0):
    """Fit all fluxes together with weighted least squares, including any extra crowding noise."""
    w = np.where(empty, 0, 1 / np.hypot(error, extra)).ravel()
    q = diags(w) @ matrix
    norm = np.sqrt(np.asarray(q.multiply(q).sum(0)).ravel()) + 1e-12
    first = None if start is None else start * norm
    f = (
        lsmr(
            (q @ diags(1 / norm)).tocsr(),
            image.ravel() * w,
            atol=1e-5,
            btol=1e-5,
            maxiter=300,
            x0=first,
        )[0]
        / norm
    )
    return f, (matrix @ f).reshape(image.shape), 1 / norm


def sky_map(residual, empty, box):
    """Smooth sky: clipped medians in boxes, interpolated."""
    n, k = len(residual), len(residual) // box
    z = np.full((k, k), np.nan)
    for j in range(k):
        for i in range(k):
            q = np.s_[j * n // k : (j + 1) * n // k, i * n // k : (i + 1) * n // k]
            v = residual[q][~empty[q]]
            for _ in range(5):
                if len(v):
                    v = v[np.abs(v - np.median(v)) <= 2.5 * scatter(v)]
            if len(v):
                z[j, i] = np.median(v)
    z[np.isnan(z)] = np.nanmedian(z)
    yy, xx = np.indices((n, n))
    at = [(yy + 0.5) * k / n - 0.5, (xx + 0.5) * k / n - 0.5]
    return map_coordinates(gaussian_filter(z, 0.7, mode="nearest"), at, order=1, mode="nearest")


def saturated_stars(empty, least=12):
    """Very bright stars have no usable pixels in the centre: the stack has a hole there."""
    holes, n = label(empty)
    out = []
    for k in range(1, n + 1):
        q = holes == k
        if q.sum() >= least:
            cy, cx = center_of_mass(q)
            out.append(((cx + 0.5) / 2 - 0.5, (cy + 0.5) / 2 - 0.5, np.sqrt(q.sum() / np.pi) / 2))
    return np.array(out).reshape(-1, 3)


def rays(image, cx, cy, r0, rmax, start):
    """Running median along every ray from (cx, cy), in stack cells: a (radius, angle) table."""
    radius, angle = np.arange(rmax + 1), np.arange(ANGLES) * 2 * np.pi / ANGLES
    at = [cy + radius[:, None] * np.sin(angle), cx + radius[:, None] * np.cos(angle)]
    usable = map_coordinates(np.isnan(image).astype(float), at, order=1, cval=1) < 0.01
    usable &= radius[:, None] >= start
    v = np.where(usable, map_coordinates(np.nan_to_num(image), at, order=1), np.nan)
    flat = np.maximum(radius, r0)[:, None] ** 2  # takes out most of the fall-off with radius
    pad = np.full((2 * RAY, len(angle)), np.nan)
    window = np.lib.stride_tricks.sliding_window_view(
        np.r_[pad, v * flat, pad].astype("f4"), 4 * RAY + 1, axis=0
    )[..., ::3]
    out = rp.quiet_nanmedian(window, axis=-1)
    out[np.isfinite(window).sum(-1) < 6] = np.nan
    return radius, out / flat


def halo_sources(holes, off_image):
    """The same positions and inner radii are used in every filter."""
    return np.vstack((holes, np.c_[off_image, np.full(len(off_image), OFF_IMAGE[2])]))


def off_image_gaia(gaia, ex, size):
    if gaia is None:
        return np.empty((0, 2))
    distance, mag, _ = OFF_IMAGE
    positions = gaia_positions(ex, gaia)
    xy = positions.loc[positions.phot_g_mean_mag < mag, ["x", "y"]].to_numpy()
    edge = np.linalg.norm(xy - np.clip(xy, -0.5, size - 0.5), axis=1)
    return xy[(edge > 0) & (edge <= distance)]


def saturated_light(image, sources, floor):
    """Measure extended light with rays after removing fitted stellar PSFs."""
    n = len(image)
    yy, xx = np.indices((n, n))
    parts = np.zeros((len(sources), n, n))
    total = np.zeros((n, n))
    off = ((sources[:, :2] < -0.5) | (sources[:, :2] > n / 2 - 0.5)).any(axis=1)
    order = np.lexsort((-sources[:, 2], off))
    for _ in range(2):  # twice, because the halos overlap
        for j in order:
            x, y, inner_radius = sources[j]
            cx, cy, r0 = cells(x), cells(y), 2 * inner_radius
            max_radius = np.hypot(max(abs(cx), abs(n - 1 - cx)), max(abs(cy), abs(n - 1 - cy)))
            rmax = int(np.ceil(max_radius))
            total -= parts[j]
            start = r0 if off[j] else 0
            radius, table_ = rays(image - total, cx, cy, r0, rmax, start)
            halo = rp.quiet_nanmedian(table_, axis=1)
            spread = 1.4826 * rp.quiet_nanmedian(np.abs(table_ - halo[:, None]), axis=1)
            end = np.flatnonzero((halo < floor) & (radius > 2 * r0))
            inner = (radius < (end[0] if len(end) else rmax + 1))[:, None]
            spike = table_ - halo[:, None]
            # A spike stands out along a long stretch of its ray, not only at one radius.
            with np.errstate(invalid="ignore", divide="ignore"):
                signal = spike / spread[:, None]
            strength = uniform_filter1d(np.nan_to_num(np.clip(signal, -3, 6)), 8 * RAY + 1, axis=0)
            strong = strength > SPIKE_LIMIT
            light = np.where(inner, halo[:, None], 0) + np.where(
                inner | strong, np.nan_to_num(spike), 0
            )
            light[radius < start] = 0
            light = np.nan_to_num(np.c_[light, light[:, :1]])
            turn = (np.arctan2(yy - cy, xx - cx) % (2 * np.pi)) / (2 * np.pi) * ANGLES
            r = np.hypot(yy - cy, xx - cx)
            part = map_coordinates(light, [r, turn], order=1, mode="nearest")
            parts[j] = np.where((r >= start) & (r <= rmax), part, 0)
            total += parts[j]
    return np.maximum(total, 0)


def halo_image(st, model, light=None):
    """Subtract the fitted PSFs and a typical sky level before measuring rays."""
    left = st["mean"] - model
    usable = ~st["empty"]
    far = usable if light is None else usable & (light == 0)
    sky = np.median(left[far if far.any() else usable])
    return np.where(usable, left - sky, np.nan)


def without_stars(st, stars, psf, light=None):
    n = len(st["mean"])
    matrix = design(stars.x.values, stars.y.values, stars.flux.values, n, 2, psf)
    return halo_image(st, (matrix @ stars.flux.values).reshape(n, n), light)


def psf_errors(st, stars, sky, model, light, psf, mags, floor):
    """Typical error of the PSF model around bright stars, per unit flux, against distance (px)."""
    o = np.arange(-6, 7) / 2
    kernel = psf(o, o)
    left = np.where(st["empty"], 0, st["mean"] - sky - light - model)
    amplitude = convolve(left, kernel) / (kernel**2).sum()
    bright = stars[stars.mag.between(*mags) & (np.abs(stars.glare) < 5 * floor)]
    angle = np.arange(24) * np.pi / 12
    tree, rows = cKDTree(stars[["x", "y"]].values), []
    for b in bright.itertuples():
        row = []
        for r in RIPPLE:
            x, y = b.x + r * np.cos(angle), b.y + r * np.sin(angle)
            v = map_coordinates(amplitude, [cells(y), cells(x)], order=1, cval=np.nan) / b.flux
            d, k = tree.query(np.c_[x, y])  # put back any star fitted within 0.8 px
            row.append(v + np.where(d < 0.8, stars.flux.values[k] / b.flux, 0) * (r > 0.8))
        rows.append(row)
    if not rows:
        return np.zeros_like(RIPPLE)
    return np.array(
        [scatter(v) for v in np.array(rows).transpose(1, 0, 2).reshape(len(RIPPLE), -1)]
    )


def ripple_noise(x, y, flux, ripple):
    """Error on each star's flux from the PSF errors of its brighter neighbors."""
    v = np.zeros(len(x))
    pairs = cKDTree(np.c_[x, y]).query_pairs(RIPPLE[-1], output_type="ndarray")
    for a, b in (pairs.T, pairs.T[::-1]):
        q = flux[b] > flux[a]
        d = np.hypot(x[a] - x[b], y[a] - y[b])[q]
        np.add.at(v, a[q], (np.interp(d, RIPPLE, ripple) * flux[b][q]) ** 2)
    return np.sqrt(v)


def search(st, psf, box, holes, limits=LIMITS, light=None, ripple=None):
    """Detect, fit all stars together, subtract them, look again."""
    image, error, empty = st["mean"], st["error"], st["empty"]
    n = len(image)
    glare = np.zeros_like(image) if light is None else light
    image, error = image - glare, np.hypot(error, GLARE_ERROR * glare)
    fitted = holes if light is None else holes[:0]  # their light is already subtracted
    x, y = fitted[:, 0].copy(), fitted[:, 1].copy()
    nsat, peak = len(x), psf(0, 0)[0, 0]
    flux = np.full(nsat, 5e4)
    sky, model = sky_map(image, empty, box), np.zeros_like(image)
    crowd = scatter((image - sky)[~empty])
    if nsat:
        flux, model, _ = fit_fluxes(
            design(x, y, flux, n, 2, psf), image - sky, error, empty, flux, crowd
        )
    o = np.arange(-6, 7) / 2
    kernel = psf(o, o)
    near = np.zeros((n, n), bool)
    yy, xx = np.indices((n, n))
    for a, b, r in holes:
        near |= np.hypot((xx + 0.5) / 2 - 0.5 - a, (yy + 0.5) / 2 - 0.5 - b) < r + 3
    near[:6] = near[-6:] = True
    near[:, :6] = near[:, -6:] = True
    d = np.arange(-3, 4)
    for limit in limits:
        # 1. detect: matched filter on what is left; bright models count as 5% uncertain
        left = np.where(empty, 0, image - sky - model)
        w = np.where(empty, 0, 1 / (error**2 + crowd**2 + (0.05 * model) ** 2))
        den = np.sqrt(convolve(w, kernel**2)) + 1e-12
        num = convolve(left * w, kernel)
        sig = num / den
        j, i = np.nonzero((sig == maximum_filter(sig, 3)) & (sig > limit) & ~near)

        def vertex(lo, mid, hi):
            return np.clip(0.5 * (lo - hi) / np.minimum(lo - 2 * mid + hi, -1e-9), -0.5, 0.5)

        nx = (i + vertex(sig[j, i - 1], sig[j, i], sig[j, i + 1]) + 0.5) / 2 - 0.5
        ny = (j + vertex(sig[j - 1, i], sig[j, i], sig[j + 1, i]) + 0.5) / 2 - 0.5
        nf = (num / den**2)[j, i]
        if len(x) and len(nx):
            k = cKDTree(np.c_[x, y]).query(np.c_[nx, ny])[0] > 0.8
            nx, ny, nf = nx[k], ny[k], nf[k]
        x, y, flux = np.r_[x, nx], np.r_[y, ny], np.r_[flux, nf]
        # 2. fit all fluxes together, then move each star to lower its own residual
        for _ in range(2):
            flux, model, _ = fit_fluxes(
                design(x, y, flux, n, 2, psf), image - sky, error, empty, flux, crowd
            )
            left = np.where(empty, 0, image - sky - model)
            w = np.where(empty, 0, 1 / (error**2 + crowd**2))
            ci, cj = np.round(cells(x)).astype(int), np.round(cells(y)).astype(int)
            k = np.flatnonzero(
                (ci > 3) & (ci < n - 4) & (cj > 3) & (cj < n - 4) & (np.arange(len(x)) >= nsat)
            )
            jj, ii = np.meshgrid(d, d, indexing="ij")
            jj, ii = cj[k][:, None, None] + jj, ci[k][:, None, None] + ii
            dy = (jj + 0.5) / 2 - 0.5 - y[k][:, None, None]
            dx = (ii + 0.5) / 2 - 0.5 - x[k][:, None, None]
            gx = -flux[k][:, None, None] * psf.ev(dy, dx, dy=1)
            gy = -flux[k][:, None, None] * psf.ev(dy, dx, dx=1)
            ww, r = w[jj, ii], left[jj, ii]
            a, b, c = ((ww * p).sum((1, 2)) for p in (gx * gx, gx * gy, gy * gy))
            u, v = ((ww * p * r).sum((1, 2)) for p in (gx, gy))
            det = a * c - b * b
            ok = det > 1e-9 * a * c
            det = np.where(ok, det, 1)
            x[k] += np.where(ok, np.clip((c * u - b * v) / det, -0.25, 0.25), 0)
            y[k] += np.where(ok, np.clip((a * v - b * u) / det, -0.25, 0.25), 0)
            sky = sky_map(image - model, empty, box)
            crowd = scatter((image - sky - model)[~empty])
        flux, model, err = fit_fluxes(
            design(x, y, flux, n, 2, psf), image - sky, error, empty, flux, crowd
        )
        # 3. drop stars that no longer stand out, and the fainter of any pair closer than 0.8 px
        ci = np.clip(np.round(cells(x)).astype(int), 0, n - 1)
        cj = np.clip(np.round(cells(y)).astype(int), 0, n - 1)
        others = np.maximum(model[cj, ci] / peak - flux, 0)
        keep = flux / np.hypot(err, 0.05 * others) > 4
        if ripple is not None:
            keep &= flux > 3 * ripple_noise(x, y, flux, ripple)
        keep &= (x > 2) & (x < n / 2 - 3) & (y > 2) & (y < n / 2 - 3)
        keep[:nsat] = flux[:nsat] > 0
        for a, b in cKDTree(np.c_[x, y]).query_pairs(0.8):
            fainter, brighter = (a, b) if flux[a] < flux[b] else (b, a)
            drop = fainter if fainter >= nsat else brighter
            if drop >= nsat:
                keep[drop] = False
        nsat = int(keep[:nsat].sum())
        x, y, flux = x[keep], y[keep], flux[keep]
        flux, model, err = fit_fluxes(
            design(x, y, flux, n, 2, psf), image - sky, error, empty, flux, crowd
        )
        crowd = scatter((image - sky - model)[~empty])
    ci = np.clip(np.round(cells(x)).astype(int), 0, n - 1)
    cj = np.clip(np.round(cells(y)).astype(int), 0, n - 1)
    others = np.maximum(model[cj, ci] / peak - flux, 0)
    stars = pd.DataFrame({"x": x, "y": y, "flux": flux, "flux_err": err, "mag": magnitude(flux)})
    stars["own_light"] = flux / (
        flux + others
    )  # share of the light at the star's centre that is its own
    stars["saturated"] = np.arange(len(x)) < nsat
    stars["glare"] = glare[cj, ci]
    return stars, sky, model


def spline(values):
    return RectBivariateSpline(GRID, GRID, values)


def isolated_stars(stars, empty):
    """Candidates with complete cores, room for a PSF stamp and no bright close neighbor."""
    x, y, f = stars.x.values, stars.y.values, stars.flux.values
    tree = cKDTree(np.c_[x, y])
    for k in np.flatnonzero(~stars.saturated):
        i, j = round(cells(x[k])), round(cells(y[k]))
        if min(i, j) < 18 or max(i, j) + 18 >= len(empty):
            continue
        if empty[j - 8 : j + 9, i - 8 : i + 9].any():
            continue
        near = tree.query_ball_point((x[k], y[k]), 4)
        if all(m == k or f[m] <= 0.1 * f[k] for m in near):
            yield k, i, j


def bright_magnitude(stars, empty):
    mag = np.sort([stars.mag.iloc[k] for k, _, _ in isolated_stars(stars, empty)])
    return mag[9] + 0.3 if len(mag) >= 10 else np.nan


def stack_psf(st, psf, mags, box, holes, first):
    """The stack's own PSF within 5 px, from bright separated stars; Roman's model farther out."""
    image, empty = st["mean"], st["empty"]
    g = np.arange(-7, 7.01, 0.5)
    yy, xx = np.meshgrid(g, g, indexing="ij")
    core = np.hypot(xx, yy) < 3
    stars, sky, model = first
    for pass_ in range(2):
        if pass_:
            stars, sky, model = search(st, psf, box, holes, limits=(50, 20))
        u = np.where(empty, np.nan, image - sky - model)
        x, y, f = stars.x.values, stars.y.values, stars.flux.values
        ref, cut = psf(g, g)[core].sum(), []
        for k, i, j in isolated_stars(stars, empty):
            if not mags[0] <= stars.mag.iloc[k] <= mags[1]:
                continue
            cx, cy = cells(x[k]), cells(y[k])
            i0, j0 = i - 18, j - 18
            q = np.s_[j0 : j0 + 37, i0 : i0 + 37]
            own = f[k] * psf((np.arange(j0, j0 + 37) - cy) / 2, (np.arange(i0, i0 + 37) - cx) / 2)
            c = u[q] + own
            v = map_coordinates(np.nan_to_num(c), [yy * 2 + cy - j0, xx * 2 + cx - i0], order=3)
            cut.append(v / v[core].sum() * ref)
        z = psf(GRID, GRID)
        if not cut:
            return z, 0
        a = np.searchsorted(GRID, -7)
        q = np.s_[a : a + len(g), a : a + len(g)]
        w = np.clip((6 - np.hypot(yy, xx)) / 1.5, 0, 1)
        z[q] = w * np.median(cut, axis=0) + (1 - w) * z[q]
        s = np.abs(GRID) <= 12
        z /= z[np.ix_(s, s)].sum() / 4
        psf = spline(z)
    return z, len(cut)


def residual_scatter(st, sky, model, light=0):
    return scatter((st["mean"] - sky - model - light)[~st["empty"]])


def bright_areas(light, holes, limit):
    """Area excluded from counts: saturated centers and the brightest halos and spikes."""
    yy, xx = np.indices(light.shape)
    out = light > limit
    for a, b, r in holes:
        out |= np.hypot((xx + 0.5) / 2 - 0.5 - a, (yy + 0.5) / 2 - 0.5 - b) < r + 3
    return out


def point_contrast(st, stars, sky, light, psf):
    """Contrast of a source over its 2–3 px ring, in units of its own PSF contrast."""
    image = np.where(st["empty"], np.nan, st["mean"] - sky - light)
    n = len(image)
    cx, cy, f = cells(stars.x.values), cells(stars.y.values), stars.flux.values
    order = np.argsort(-f)
    half = psf_half_width(f)
    ratio = np.full(len(f), np.nan)
    brighter = 0
    for k in order:
        while brighter < len(order) and f[order[brighter]] > 2 * f[k]:
            j = order[brighter]
            x, y = psf_pixels(cx[j], cy[j], half[j], n, 2)
            image[np.ix_(y, x)] -= f[j] * psf((y - cy[j]) / 2, (x - cx[j]) / 2)
            brighter += 1
        x, y = psf_pixels(cx[k], cy[k], 3, n, 2)
        dx, dy = (x - cx[k]) / 2, (y - cy[k]) / 2
        patch = image[np.ix_(y, x)]
        ring = (np.hypot(dy[:, None], dx) >= 2) & (np.hypot(dy[:, None], dx) <= 3)
        ring &= np.isfinite(patch)
        if not ring.any() or f[k] <= 0:
            continue
        at = [[cy[k] - y[0]], [cx[k] - x[0]]]
        center = map_coordinates(patch, at, order=1, cval=np.nan)[0]
        model = psf(dy, dx)
        prediction = map_coordinates(model, at, order=1)[0] - np.median(model[ring])
        ratio[k] = (center - np.median(patch[ring])) / (f[k] * prediction)
    return ratio


def inside(mask, x, y):
    n = len(mask) - 1
    j, i = (np.clip(np.round(cells(np.asarray(v))).astype(int), 0, n) for v in (y, x))
    return mask[j, i]


def find_stars(field, ex, st, gaia=None, *, point_limit=POINT_LIMITS[0]):
    f = FIELDS[field]
    off_image = off_image_gaia(gaia, ex, len(st["mean"]) / 2)
    key = {
        "step": "stars-v6",
        "stack": str(st["settings"]),
        "model": _file_key(f["psf"]),
        "psf_point": f["psf_point"],
        "sky_box": f["sky_box"],
        "limits": LIMITS,
        "glare": (RAY, ANGLES, SPIKE_LIMIT, HALO_FLOOR, GLARE_ERROR, GLARE_LIMIT),
        "off_image": (OFF_IMAGE, off_image.tolist()),
        "ripple": RIPPLE.tolist(),
        "zp": F146_ZP,
    }

    def build():
        holes = saturated_stars(st["empty"])
        native = roman_model(field)[1]
        box = f["sky_box"]
        first = search(st, native, box, holes, limits=(50, 20))
        b = bright_magnitude(first[0], st["empty"])
        psf, n_psf = stack_psf(st, native, (b, b + 2.5), box, holes, first)
        psf_ = spline(psf)
        before, sky, model = search(st, psf_, box, holes)
        sources = halo_sources(holes, off_image)
        stars = before[(before.mag < 21) & ~before.saturated]
        light, ripple = None, None
        for _ in range(2):  # measure the halos, search, then repeat with the new stars removed
            floor = HALO_FLOOR * residual_scatter(st, sky, model, 0 if light is None else light)
            light = saturated_light(without_stars(st, stars, psf_, light), sources, floor)
            stars, sky, model = search(st, psf_, box, holes, light=light, ripple=ripple)
            floor = HALO_FLOOR * residual_scatter(st, sky, model, light)
            ripple = psf_errors(st, stars, sky, model, light, psf_, (b - 1.3, b + 1.3), floor)
        stars, sky, model = search(st, psf_, box, holes, light=light, ripple=ripple)
        left = residual_scatter(st, sky, model, light)
        bright = bright_areas(light, holes, GLARE_LIMIT * left)
        stars["bright_area"] = inside(bright, stars.x, stars.y)
        stars["point_contrast"] = point_contrast(st, stars, sky, light, psf_)
        d, _ = cKDTree(ex["catalog"][["x", "y"]].values).query(stars[["x", "y"]].values)
        stars["in_catalog"] = d < 1
        out = {f"star_{c}": stars[c].values for c in stars}
        out |= {f"before_{c}": before[c].values for c in before}
        return dict(
            psf=psf,
            n_psf=n_psf,
            bright_magnitude=b,
            residual_scatter=left,
            halo_floor=HALO_FLOOR * left,
            sky=sky,
            model=model + light,
            bright=bright,
            holes=holes,
            halo_sources=sources,
            light=light,
            ripple=ripple,
            **out,
        )

    d = cached(f"{field}_stars", key, build)
    stars = table({k[5:]: v for k, v in d.items() if k.startswith("star_")})
    stars["point_like"] = is_point_like(stars.point_contrast, point_limit)
    stars.attrs["settings"] = str(d["settings"])
    stars.attrs["point_limit"] = point_limit
    return stars, d


def is_point_like(contrast, limit):
    return np.isfinite(contrast) & (contrast >= limit)


# ---------------------------------------------------------------- worker processes
_EX = {}


def _start(field):
    _EX.update(load_exposures(field), field=field, native=roman_model(field)[0])


worker_count = rp.worker_count
process_pool = rp.process_pool


def run_parallel(field, job, tasks):
    with process_pool(initializer=_start, initargs=(field,)) as pool:
        return list(pool.imap(job, tasks))


# ---------------------------------------------------------------- completeness


def _trial(task):
    """One injection run (seed is an integer) or one half of the exposures ("even" / "odd")."""
    seed, psf, holes, mags, box, light, ripple = task
    sci, err, bad, maps = (_EX[k] for k in ("sci", "err", "bad", "maps"))
    size = sci.shape[-1]
    if isinstance(seed, str):
        i = np.arange(len(sci))[(seed == "odd") :: 2]
        st = dict(
            zip(
                ("mean", "error", "empty"),
                stack(sci[i], err[i], bad[i], [maps[k] for k in i], size),
                strict=True,
            )
        )
        return trial_search(st, psf, box, holes, light, ripple)[["x", "y", "point_contrast"]]
    sci, err, x, y, mag = completeness_images(seed, mags, sci, err, bad, maps, _EX["native"])
    st = dict(zip(("mean", "error", "empty"), stack(sci, err, bad, maps, size), strict=True))
    stars = trial_search(st, psf, box, holes, light, ripple)
    xy = np.c_[x, y]
    d, fitted = injection_match(stars, xy)
    out = {"x": x, "y": y, "mag": mag, "found_mag": fitted, "distance": d}
    for limit in POINT_LIMITS:
        d, fitted = injection_match(stars[is_point_like(stars.point_contrast, limit)], xy)
        out[f"distance_{limit}"] = d
        out[f"found_mag_{limit}"] = fitted
        out[f"found_{limit}"] = (d < 0.75) & (np.abs(fitted - mag) < 0.5)
    return pd.DataFrame(out)


def completeness_images(seed, mags, sci, err, bad, maps, native):
    """Inject one completeness trial into copies of the native science and error arrays."""
    size = sci.shape[-1]
    rng = np.random.default_rng(seed)
    g = np.arange(22, size - 21, 20)
    x, y = (v.ravel() + rng.uniform(-6, 6, v.size) for v in np.meshgrid(g, g))
    mag = rng.uniform(*mags, x.size)
    flux = 10 ** (-0.4 * (mag - F146_ZP))
    sci, err, o = sci.copy(), err.copy(), np.arange(-12, 13)
    for i, (a, m) in enumerate(maps):
        for u, v, f in zip(*(a[:, None] + m @ np.vstack([x, y])), flux, strict=True):
            p, q = round(u) + o, round(v) + o
            if min(p[0], q[0]) < 0 or max(p[-1], q[-1]) >= size:
                continue
            s, z = f * np.clip(native(q - v, p - u), 0, None), np.ix_(q, p)
            sci[i][z] += np.where(
                bad[i][z], 0, s + rng.normal(size=s.shape) * np.sqrt(s * VARIANCE)
            )
            err[i][z] = np.sqrt(err[i][z] ** 2 + s * VARIANCE)
    return sci, err, x, y, mag


def trial_search(st, psf, box, holes, light, ripple):
    psf = spline(psf)
    stars, sky, _ = search(st, psf, box, holes, light=light, ripple=ripple)
    stars["point_contrast"] = point_contrast(st, stars, sky, light, psf)
    return stars


def injection_match(stars, xy):
    if stars.empty:
        return np.full(len(xy), np.inf), np.full(len(xy), np.nan)
    d, j = cKDTree(stars[["x", "y"]].values).query(xy)
    return d, stars.mag.values[j]


def completeness(field, ex, found, trials=4, *, point_limit=POINT_LIMITS[0]):
    """Repeat the search with injected stars and again on each half of the exposures."""
    f = FIELDS[field]
    key = {
        "step": "injections-v3",
        "stars": str(found["settings"]),
        "trials": trials,
        "injected_mags": f["injected_mags"],
        "variance": VARIANCE,
        "point_limits": POINT_LIMITS,
    }

    def build():
        tasks = [
            (
                s,
                found["psf"],
                found["holes"],
                f["injected_mags"],
                f["sky_box"],
                found["light"],
                found["ripple"],
            )
            for s in ["even", "odd", *range(1, trials + 1)]
        ]
        even, odd, *injected = run_parallel(field, _trial, tasks)
        injected = pd.concat(injected)
        xy = np.c_[found["star_x"], found["star_y"]]
        twice = {}
        for limit in POINT_LIMITS:
            halves = [h[is_point_like(h.point_contrast, limit)] for h in (even, odd)]
            twice[f"twice_{limit}"] = np.all(
                [cKDTree(h[["x", "y"]].values).query(xy)[0] < 0.75 for h in halves], axis=0
            )
        return dict(**twice, **{f"injected_{c}": injected[c].values for c in injected})

    d = cached(f"{field}_injected", key, build)
    injected = table({k[9:]: v for k, v in d.items() if k.startswith("injected_")})
    injected["found_unfiltered"] = (injected.distance < 0.75) & (
        (injected.found_mag - injected.mag).abs() < 0.5
    )
    injected["found"] = injected[f"found_{point_limit}"]
    injected["found_mag"] = injected[f"found_mag_{point_limit}"]
    injected["distance"] = injected[f"distance_{point_limit}"]
    injected["bright_area"] = inside(found["bright"], injected.x, injected.y)
    return injected, d[f"twice_{point_limit}"]


# ---------------------------------------------------------------- color images
_FULL_IMAGE_READS = BoundedSemaphore(2)


def _read_color_rows(fs, file, x0, y0):
    """Read the needed LZ4 chunks directly from the ASDF blocks."""
    with (
        fs.open(file, "rb", block_size=2**18) as h,
        asdf.open(h, lazy_load=True, memmap=False) as doc,
    ):
        where = {}
        for k in ("data", "err", "dq"):
            array = doc["roman"][k]
            block = doc._blocks.blocks[array._source]
            block.load()
            where[k] = (block.data_offset, array.dtype)

    def piece(offset, dtype, chunk=1 << 22):
        width = np.dtype(dtype).itemsize * 4088
        lo, hi, k, buffer = y0 * width, (y0 + BOX) * width, 0, b""
        while k * chunk < hi:
            size = struct.unpack("!I", fs.cat_file(file, start=offset, end=offset + 4))[0]
            if (k + 1) * chunk > lo:
                buffer += lz4.block.decompress(
                    fs.cat_file(file, start=offset + 4, end=offset + 4 + size)
                )
            offset, k = offset + 4 + size, k + 1
        skip = lo // chunk * chunk
        return np.frombuffer(buffer[lo - skip : hi - skip], dtype).reshape(BOX, 4088)[
            :, x0 : x0 + BOX
        ]

    return {k: piece(*v) for k, v in where.items()}


def _color_exposure(fs, stem, ref, ra0, dec0, part):
    """Match one color exposure's catalog to ours, then read only the rows of the image we need."""
    if part.exists():
        return
    path, cosd = f"{ROOT}/1006/{{}}/{stem}", np.cos(np.radians(dec0))
    columns = ["x_psf", "y_psf", "ra_psf", "dec_psf", "psf_flux"]
    with fs.open(path.format("L4") + "_cat.parquet", "rb", block_size=2**22) as h:
        c = pq.ParquetFile(h).read(columns=columns).to_pandas().dropna()
    sky = np.c_[(c.ra_psf - ra0) * cosd, c.dec_psf - dec0] * 3600
    near = np.hypot(*sky.T) < 30
    c, sky = c[near], sky[near]
    tree, shift = cKDTree(np.c_[(ref.ra - ra0) * cosd, ref.dec - dec0] * 3600), np.zeros(2)
    for tol in (0.5, 0.25, 0.1, 0.05):
        d, j = tree.query(sky + shift)
        shift += np.median(tree.data[j[d < tol]] - (sky + shift)[d < tol], axis=0)
    d, j = tree.query(sky + shift)
    m = d < 0.04
    at, seen = (
        np.c_[np.ones(m.sum()), ref[["x", "y"]].values[j[m]]],
        c[["x_psf", "y_psf"]].values[m],
    )
    good = np.ones(m.sum(), bool)
    for _ in range(4):
        fit = np.linalg.lstsq(at[good], seen[good], rcond=None)[0]
        r = np.hypot(*(seen - at @ fit).T)
        good = r < max(3 * np.median(r[good]), 0.02)
    x0, y0 = np.clip(np.round(np.array([1, 182, 182]) @ fit).astype(int) - BOX // 2, 0, 4088 - BOX)
    file = path.format("L2") + "_cal.asdf"
    # Any failure in the optional row reader can fall back to the full archive image.
    try:
        im = _read_color_rows(fs, file, x0, y0)
    except Exception as exc:  # noqa: BLE001
        warnings.warn(
            f"Reading the full {stem} image after a row read failed ({exc}).",
            RuntimeWarning,
            stacklevel=2,
        )
        box = np.s_[y0 : y0 + BOX, x0 : x0 + BOX]
        with _FULL_IMAGE_READS, rp.open_asdf(fs, file) as cal:
            im = {k: np.array(cal[k][box], copy=True) for k in ("data", "err", "dq")}
    stars = np.c_[ref[["x", "y"]].values[j[m]], c.psf_flux.values[m]]
    with _atomic_output(part) as tmp:
        np.savez(
            tmp,
            sci=im["data"].astype("f4"),
            err=im["err"].astype("f4"),
            bad=(im["dq"] & DO_NOT_USE) > 0,
            shift=fit[0] - [x0, y0],
            matrix=fit[1:].T,
            stars=stars,
        )


def color_image(fs, field, band, ex, exposures):
    """Cut the field out of every exposure in this band, stack the cuts and keep only the stack."""
    if band not in FIELDS[field].get("color_bands", ()):
        raise ValueError(f"No program 1006 {band} exposures for {field}.")
    stems = list(exposures[exposures.band == band].exposure)
    key = {
        "step": "color-stack-v1",
        "cut": COLOR_VERSION,
        "band": band,
        "stems": stems,
        "inputs": ex["input_keys"],
        "box": BOX,
        "bad_bit": DO_NOT_USE,
    }
    digest = sha256(_settings_text(key).encode()).hexdigest()[:16]
    parts = CACHE / f"{field}_{band}_parts" / digest

    def build():
        parts.mkdir(parents=True, exist_ok=True)
        ref = ex["catalog"]
        middle = ref.iloc[int(np.argmin(np.hypot(ref.x - 182, ref.y - 182)))]
        paths = [parts / f"{s}.npz" for s in stems]
        pending = [
            (fs, s, ref, middle.ra, middle.dec, p)
            for s, p in zip(stems, paths, strict=True)
            if not p.exists()
        ]
        print(
            f"{band}: {len(paths) - len(pending)} of {len(paths)} cutouts already saved.",
            flush=True,
        )
        with ThreadPoolExecutor(ARCHIVE_THREADS) as pool:
            list(pool.map(lambda a: _color_exposure(*a), pending))
        d = []
        for path in paths:
            with np.load(path) as cutout:
                d.append(dict(cutout))
        sci, err, bad = (np.array([v[k] for v in d]) for k in ("sci", "err", "bad"))
        bad |= ~np.isfinite(sci) | ~np.isfinite(err)
        sci[bad], err[bad] = 0, 1
        out = dict(
            zip(
                ("mean", "error", "empty"),
                stack(sci, err, bad, [(v["shift"], v["matrix"]) for v in d], ex["sci"].shape[-1]),
                strict=True,
            )
        )
        out["stars"] = max((v["stars"] for v in d), key=len)
        return out

    result = cached(f"{field}_{band}", key, build)
    if parts.exists():
        shutil.rmtree(parts)
        if not any(parts.parent.iterdir()):
            parts.parent.rmdir()
    return result


def add_color(field, band, st, stars, found, name="flux", *, reference=None):
    """Fit all F146 stars in the color stack and record the halo light at their positions."""
    key = {
        "step": "color-flux-v4",
        "stack": str(st["settings"]),
        "stars": stars.attrs["settings"],
        "halos": str(found["settings"]),
        "point_limit": stars.attrs.get("point_limit"),
        "reference": None if reference is None else str(reference["settings"]),
    }
    box = FIELDS[field]["sky_box"]

    def build():
        n, model, f = len(st["mean"]), 0, None
        if reference is None:
            native = roman_model(field)[1]
            holes = saturated_stars(st["empty"])
            first = search(st, native, box, holes, limits=(50, 20))
            b = bright_magnitude(first[0], st["empty"])
            psf_grid, _ = stack_psf(st, native, (b, b + 2.5), box, holes, first)
            light = np.zeros_like(st["mean"])
        else:
            # The same color image supplies the halo check for both F146 source lists.
            psf_grid, light = reference["psf"], reference["light"]
        sky = sky_map(st["mean"] - light, st["empty"], box)
        psf = spline(psf_grid)
        matrix = design(stars.x.values, stars.y.values, stars.flux.values, n, 2, psf)
        for k in range(6):
            crowd = residual_scatter(st, sky, model, light)
            if reference is None and k in (2, 4):
                left = halo_image(st, model)
                light = saturated_light(left, found["halo_sources"], HALO_FLOOR * crowd)
                crowd = residual_scatter(st, sky, model, light)
            image, error = st["mean"] - light, np.hypot(st["error"], GLARE_ERROR * light)
            f, model, e = fit_fluxes(matrix, image - sky, error, st["empty"], f, crowd)
            sky = sky_map(image - model, st["empty"], box)
        d, j = cKDTree(stars[["x", "y"]].values).query(st["stars"][:, :2])
        ok = (
            (d < 0.5)
            & (f[j] > 50)
            & (stars.own_light.values[j] > 0.9)
            & outside_bright_areas(stars).to_numpy()[j]
        )
        njy = np.median(st["stars"][ok, 2] / f[j][ok])  # nJy per DN/s, from Roman's catalog
        i, j = [np.clip(np.round(cells(stars[c])).astype(int), 0, n - 1) for c in ("x", "y")]
        floor = (
            HALO_FLOOR * residual_scatter(st, sky, model, light)
            if reference is None
            else reference["halo_floor"]
        )
        halo_maps = {"psf": psf_grid, "light": light} if reference is None else {}
        return dict(
            mag=31.4 - 2.5 * np.log10(np.where(f > 0, f * njy, np.nan)),
            snr=f / e,
            halo=light[j, i],
            halo_floor=floor,
            checked=(light[j, i] < floor) & ~st["empty"][j, i],
            njy=njy,
            n=ok.sum(),
            **halo_maps,
        )

    return cached(f"{field}_{band}_{name}", key, build)


# ---------------------------------------------------------------- light curves
def _photometry(task):
    """Fit all stars in one exposure, or refit within 3 px with fixed neighbour fluxes."""
    i, x0, y0, start, usual, light = task
    sci, err, bad, (a, m) = (
        _EX["sci"][i].astype(float),
        _EX["err"][i].astype(float),
        _EX["bad"][i],
        _EX["maps"][i],
    )
    n = len(sci)
    yy, xx = np.indices((n, n))  # halo and spike light of the saturated stars, in this exposure
    u, v = np.linalg.inv(m) @ (np.vstack([xx.ravel(), yy.ravel()]) - a[:, None])
    glare = map_coordinates(light, [cells(v), cells(u)], order=1, mode="nearest").reshape(n, n)
    sci, err = sci - glare, np.hypot(err, GLARE_ERROR * glare)
    x, y = a[:, None] + m @ np.vstack([x0, y0])
    k = np.flatnonzero((x > -5) & (x < n + 5) & (y > -5) & (y < n + 5))
    matrix = design(x[k], y[k], start[k], n, 1, _EX["native"])
    f = start[k] if usual is None else usual[k]
    model = (matrix @ f).reshape(n, n)
    flux, error, lost = (np.full(len(x), np.nan) for _ in range(3))
    for _ in range(3 if usual is None else 1):
        sky = sky_map(sci - model, bad, 40)
        if usual is None:
            f, model, _ = fit_fluxes(matrix, sci - sky, err, bad, f)
    if usual is None:
        flux[k] = f
        return flux
    left = (sci - sky - model).ravel()
    w, columns, bad_flat = np.where(bad, 0, 1 / err**2).ravel(), matrix.tocsc(), bad.ravel()
    for c, star in enumerate(k):
        q = slice(columns.indptr[c], columns.indptr[c + 1])
        p, v = columns.indices[q], columns.data[q]
        near = np.hypot(p % n - x[star], p // n - y[star]) < 3
        p, v = p[near], v[near]
        h = (w[p] * v * v).sum()
        if h > 0:
            flux[star] = f[c] + (w[p] * v * left[p]).sum() / h
            error[star] = 1 / np.sqrt(h)
            lost[star] = v[bad_flat[p]].sum() / v.sum()
    return flux, error, lost


def light_curves(field, ex, found, stars):
    """Flux, error and share of light on bad pixels: arrays of (exposure, star)."""
    key = {"step": "light-curves-v2", "stars": stars.attrs["settings"], "inputs": ex["input_keys"]}

    def build():
        n, args = len(ex["stems"]), (stars.x.values, stars.y.values, stars.flux.values)
        first = np.array(
            run_parallel(field, _photometry, [(i, *args, None, found["light"]) for i in range(n)])
        )
        usual = np.nan_to_num(np.nanmedian(first, axis=0))
        out = run_parallel(
            field, _photometry, [(i, *args, usual, found["light"]) for i in range(n)]
        )
        flux, error, lost = (np.array(v, dtype="f4") for v in zip(*out, strict=True))
        return {"flux": flux, "error": error, "lost": lost}

    return cached(f"{field}_light_curves", key, build)


def noise(field, ex, stars, lc):
    """Add measured scatter, predicted noise, usable fraction and neighbour diagnostics."""
    flux = np.where(lc["lost"] <= LOST_LIMIT, lc["flux"], np.nan)
    ref = rp.quiet_nanmedian(flux, axis=0)
    stars = stars.copy()
    stars["scatter"] = rp.robust_scatter(flux, axis=0) / ref
    stars["expected"] = rp.quiet_nanmedian(lc["error"], axis=0) / ref
    stars["usable"] = np.isfinite(flux).mean(0)
    stars["nearest"] = cKDTree(stars[["x", "y"]].values).query(stars[["x", "y"]].values, k=2)[0][
        :, 1
    ]
    stars["clean"] = outside_bright_areas(stars) & (ref > 0)
    size = ex["sci"].shape[-1]
    edge = FIELDS[field]["noise_edge"]
    stars["clean"] &= stars.x.between(edge, size - edge) & stars.y.between(edge, size - edge)
    return stars


def white_dwarf_like(field, stars, predicted, predicted_colors):
    """Pick stars using model colors and compare their magnitudes to the simulated sample."""
    p = predicted_colors.set_index("f146_low").reindex(np.floor(stars.mag * 4) / 4)
    ok = stars.clean & stars.twice & (stars.usable > 0.8)
    for band in FIELDS[field]["color_bands"]:
        ok &= stars[f"checked_{band}"] & (stars[f"snr_{band}"] > 5)
        c, low = (stars[band] - stars.mag).values, f"{band.lower()}_minus_f146_p"
        ok &= (c > p[low + "5"].values) & (c < p[low + "95"].values)
    dx, dy = _reference_stamp_offset(field)
    picks = []
    for x, y, blended in FIELDS[field]["picks"]:
        x, y = x + dx, y + dy
        d = np.hypot(stars.x - x, stars.y - y).where(outside_bright_areas(stars))
        if not d.min() <= 0.7:
            raise ValueError(
                f"No star within 0.7 px of the {field} sample star at ({x:.1f}, {y:.1f}) "
                "in the middle-exposure stamp."
            )
        picks.append({"star": d.idxmin(), "blended": blended})
    picks = pd.DataFrame(picks).join(stars, on="star")
    picks["percent_brighter"] = np.interp(
        picks.mag, predicted.j_ab_high, predicted.percent_of_white_dwarfs.cumsum()
    )
    picks["neighbor_light"] = neighbor_light(field, stars, picks)
    picks["F087-F146"] = picks.F087 - picks.mag
    picks["F062-F146"] = picks.F062 - picks.mag
    return ok, picks


# ---------------------------------------------------------------- tables and light-curve export
def outside_bright_areas(stars):
    return ~stars.bright_area & ~stars.saturated & stars.point_like


def separated_stars(stars):
    return stars.clean & (stars.own_light > 0.7) & (stars.nearest > 2)


def catalog_comparison(ex, stars, found):
    """Count sources and compare magnitudes for separated matches in the same footprint."""
    cat = ex["catalog"]
    outside = ~inside(found["bright"], cat.x, cat.y)
    counted = stars[outside_bright_areas(stars)]
    d, j = cKDTree(counted[["x", "y"]].values).query(cat[["x", "y"]].values)
    iso = (
        (d < 0.5)
        & (np.abs(counted.glare.values[j]) < found["halo_floor"])
        & (counted.own_light.values[j] > 0.97)
        & outside
    )
    dm = counted.mag.values[j] - cat.mag.values
    offsets = {}
    for m in range(16, 23):
        selected = iso & cat.mag.between(m, m + 1)
        if selected.sum() > 4:
            offsets[m] = (np.median(dm[selected]), scatter(dm[selected]))
    return {
        "stars": int(stars.point_like.sum()),
        "outside": len(counted),
        "catalog": len(cat),
        "outside_catalog": int(outside.sum()),
        "matched_catalog": int((outside & (d < 1)).sum()),
        "offsets": offsets,
    }


def recovery_table(field, ex, found, injected, stars, bins):
    cat = ex["catalog"]
    outside = ~inside(found["bright"], cat.x, cat.y)
    rows = []
    for lo, hi in bins:
        s = outside_bright_areas(stars) & stars.mag.between(lo, hi)
        q = ~injected.bright_area & injected.mag.between(lo, hi)
        checked, seen = color_check(stars[s], FIELDS[field]["color_bands"])
        rows.append(
            (
                f"{lo:g}–{hi:g}",
                100 * injected.found[q].mean(),
                int(s.sum()),
                int((outside & cat.mag.between(lo, hi)).sum()),
                100 * stars.twice[s].mean(),
                100 * checked.mean() if len(checked) else np.nan,
                100 * seen[checked].mean() if checked.any() else np.nan,
            )
        )
    return pd.DataFrame(
        rows,
        columns=(
            "F146",
            "Injected stars found (%)",
            "Our stars",
            "In Roman's catalog",
            "Found in even and odd exposures (%)",
            "Checkable in F087 or F062 (%)",
            "Seen in F087 or F062 (%)",
        ),
    )


def noise_table(stars, bins):
    rows = []
    separated = separated_stars(stars)
    for lo, hi in bins:
        q = stars.mag.between(lo, hi)
        rows.append(
            (
                f"{lo:.1f}–{hi:.1f}",
                float(100 * stars.scatter[q & stars.clean].median()),
                float(100 * stars.scatter[q & separated].median()),
                float(100 * stars.expected[q & separated].median()),
            )
        )
    return pd.DataFrame(
        rows,
        columns=(
            "F146",
            "Scatter, all stars (% of the star's flux)",
            "Scatter, separated stars (% of the star's flux)",
            "Expected, separated stars (% of the star's flux)",
        ),
    )


def neighbor_light(field, stars, picks):
    """Light of all neighbors in a 0.22" (2 px) aperture, relative to the star's own light there."""
    psf, g = roman_model(field)[0], np.arange(-2, 2.01, 0.1)
    yy, xx = np.meshgrid(g, g, indexing="ij")
    disc, out = np.hypot(yy, xx) <= 2, []
    for p in picks.itertuples():
        dx, dy = stars.x - p.x, stars.y - p.y
        near = stars[np.hypot(dx, dy) < 40]
        light = [
            f * psf.ev(yy[disc] - b, xx[disc] - a).mean()
            for a, b, f in zip(near.x - p.x, near.y - p.y, near.flux, strict=True)
        ]
        own = p.flux * psf.ev(yy[disc], xx[disc]).mean()
        out.append(sum(light) / own - 1)
    return np.array(out)


def picks_table(picks):
    return pd.DataFrame(
        {
            "F146": [f"{p.mag:.2f}{', blended' if p.blended else ''}" for p in picks.itertuples()],
            "F087 − F146": picks["F087-F146"].round(2),
            "F062 − F146": picks["F062-F146"].round(2),
            "Scatter (%)": (100 * picks.scatter).round(1),
            "5σ dip in one exposure (%)": (500 * picks.scatter).round().astype(int),
            "Neighbors' light ÷ star's light": picks.neighbor_light.round(1),
            "Simulated white dwarfs brighter (%)": picks.percent_brighter.round().astype(int),
        }
    )


BLENDING_PERCENTILES = (16, 50, 84)
BLENDING_RADIUS = 2
BLENDING_EDGE = 20


def _aperture_response():
    """Fraction of one star's light in the aperture, versus its y and x offset in pixels."""
    psf = roman_model("lmc")[0]
    # Supersample the circular aperture. Convolution tabulates its integral over the
    # same PSF at all offsets, including the PSF's angular variation.
    radius = BLENDING_RADIUS * 10
    offset = np.arange(-radius, radius + 1) / 10
    aperture = np.hypot(offset[:, None], offset) <= BLENDING_RADIUS
    extent = BLENDING_EDGE * 10 + radius
    grid = np.arange(-extent, extent + 1) / 10
    weight = fftconvolve(psf(grid, grid), aperture, mode="valid")
    weight *= np.pi * BLENDING_RADIUS**2 / aperture.sum()
    centers = grid[radius:-radius]
    return RectBivariateSpline(centers, centers, weight)


def _neighbor_light_at(stars, positions, response):
    xy = stars[["x", "y"]].to_numpy()
    nearby = cKDTree(xy).query_ball_point(positions, BLENDING_EDGE)
    counts = np.array([len(indices) for indices in nearby], dtype=int)
    owners = np.repeat(np.arange(len(positions)), counts)
    indices = np.concatenate(nearby).astype(int)
    dx, dy = (positions[owners] - xy[indices]).T
    light = stars.flux.to_numpy()[indices] * response.ev(dy, dx)
    return np.bincount(owners, weights=light, minlength=len(positions))


def _blending_positions(found, n, seed):
    bright = found["bright"]
    size = len(bright) // 2
    margin = 2 * BLENDING_EDGE
    if size <= margin or bright[margin + 1 : -margin + 1, margin + 1 : -margin + 1].all():
        raise ValueError("No area is available for the blending measurement")
    if n <= 0:
        raise ValueError("The number of positions must be positive")
    rng = np.random.default_rng(seed)
    accepted = []
    remaining = n
    while remaining:
        trial = rng.uniform(BLENDING_EDGE, size - BLENDING_EDGE, (max(remaining, 256), 2))
        good = trial[~inside(bright, *trial.T)][:remaining]
        accepted.append(good)
        remaining -= len(good)
    return np.concatenate(accepted)


def random_neighbor_light(field, stars, found, n=5000, seed=1):
    """Neighbor light in DN/s at random clear positions. All fields use the in-focus PSF."""
    if field not in FIELDS:
        raise ValueError(f"Unknown field: {field}")
    return _neighbor_light_at(stars, _blending_positions(found, n, seed), _aperture_response())


def blending(light, field_magnitudes, color, n=200_000, seed=1):
    """Pair random neighbor light with simulated white dwarf light in the same aperture."""
    rng = np.random.default_rng(seed)
    weights = field_magnitudes.percent_of_white_dwarfs.to_numpy()
    bins = field_magnitudes.iloc[rng.choice(len(weights), n, p=weights / weights.sum())]
    f146 = rng.uniform(bins.j_ab_low, bins.j_ab_high) + color
    own_light = _aperture_response().ev(0, 0) * 10 ** (-0.4 * (f146 - F146_ZP))
    return rng.choice(light, n) / own_light


def _forecast_percentiles(histogram):
    """Interpolate within the forecast's logarithmic bins."""
    cumulative = histogram.percent.cumsum().to_numpy()
    targets = cumulative[-1] * np.asarray(BLENDING_PERCENTILES) / 100
    rows = np.searchsorted(cumulative, targets)
    bins = histogram.iloc[rows]
    weight = (targets - np.r_[0, cumulative][rows]) / bins.percent.to_numpy()
    lo, hi = bins.ratio_low.to_numpy(), bins.ratio_high.to_numpy()
    return lo * (hi / lo) ** weight


def blending_table(measured, forecast):
    """Summarize measured draws and forecast histograms from the plotted fields."""
    rows = []
    names = {"lmc": "LMC", "bulge": "Bulge", "galactic_center": "Galactic Center"}
    for field, name in names.items():
        if field in measured:
            values = np.percentile(measured[field], BLENDING_PERCENTILES)
            rows.append((f"{name}, measured", *values))
        if field in forecast:
            rows.append((f"{name}, forecast", *_forecast_percentiles(forecast[field])))
    return (
        pd.DataFrame(rows, columns=["Field", "Favorable", "Typical", "Unfavorable"])
        .set_index("Field")
        .map(lambda value: f"{float(f'{value:.2g}'):g}")
    )


def plot_blending(measured, forecast):
    """Compare measured and forecast blending on the forecast's shared bins."""
    titles = {"bulge": "Bulge fields", "galactic_center": "Galactic Center field"}
    fields = [field for field in titles if field in forecast]
    fig, axes = plt.subplots(
        1,
        len(fields),
        figsize=(6.5 * len(fields), 4.9),
        sharex=True,
        sharey=True,
        layout="constrained",
        squeeze=False,
    )
    colors = ("#808080", "#257de0", "#f47230")
    labels = ("Forecast", "Survey field, measured", "LMC field, measured")
    peak = 0
    handles = []
    for field, ax in zip(fields, axes[0], strict=True):
        model = forecast[field]
        bins = np.r_[model.ratio_low.to_numpy(), model.ratio_high.iloc[-1]]
        observed, lmc = measured[field], measured["lmc"]
        histograms = [model.percent.to_numpy()] + [
            100 * np.histogram(sample, bins)[0] / len(sample) for sample in (observed, lmc)
        ]
        quantiles = [_forecast_percentiles(model)] + [
            np.percentile(sample, BLENDING_PERCENTILES) for sample in (observed, lmc)
        ]
        handles = []
        for i, (hist, color) in enumerate(zip(histograms, colors, strict=True)):
            handles.append(
                ax.stairs(
                    hist, bins, color=color, fill=i == 0, alpha=0.4 if i == 0 else 1, linewidth=1.8
                )
            )
            peak = max(peak, hist.max())
        for i, (p, color) in enumerate(zip(quantiles, colors, strict=True)):
            y = 0.79 + 0.07 * i
            transform = ax.get_xaxis_transform()
            ax.plot(p[[0, 2]], [y, y], color=color, linewidth=1.4, transform=transform)
            ax.plot(p, [y] * 3, "o", color=color, markersize=4, transform=transform)
        ax.set(
            title=titles[field],
            xscale="log",
            xlim=(0.1, 5000),
            xlabel="Neighbors' light ÷ white dwarf's light",
        )
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set(ylim=(0, peak / 0.73), ylabel="Share of white dwarf positions (% per bin)")
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    rp.FIGURES.mkdir(exist_ok=True)
    rp.save(fig, "9_blending")
    return fig


def _exposure_times(field, ex):
    rows = pd.read_parquet(
        CACHE / FIELDS[field]["rows"], columns=["stem", "start_time", "end_time"]
    )
    times = rows.groupby("stem")[["start_time", "end_time"]].first().loc[ex["stems"]]
    start, end = (Time(times[k].astype(str).tolist(), scale="utc") for k in times)
    mid = Time(
        (start.mjd + end.mjd) / 2,
        format="mjd",
        scale="utc",
        location=EarthLocation.from_geocentric(0, 0, 0, unit="m"),
    )
    return mid, (mid.mjd - start.mjd[0]) * 24


def export_light_curves(field, ex, lc, picks):
    """Save the seven curves using geocentric exposure midpoints corrected to BJD_TDB."""
    times, _ = _exposure_times(field, ex)
    ra, dec = ex["sky_origin"]
    ref = ex["reference_plane"]
    sky_arcsec = (picks[["x", "y"]].values - ref[0]) @ np.linalg.inv(ref[1:])
    targets = SkyCoord(
        ra + sky_arcsec[:, 0] / (3600 * np.cos(np.radians(dec))),
        dec + sky_arcsec[:, 1] / 3600,
        unit="deg",
    )
    frames = []
    for p, coord in zip(picks.itertuples(), targets, strict=True):
        y, lost = lc["flux"][:, p.star], lc["lost"][:, p.star]
        delay = times.light_travel_time(coord, kind="barycentric", ephemeris="builtin")
        frames.append(
            pd.DataFrame(
                {
                    "star": p.star,
                    "f146": p.mag,
                    "bjd_tdb": (times.tdb + delay).jd,
                    "flux": y / np.nanmedian(y[lost <= LOST_LIMIT]),
                    "flux_err": p.scatter,
                    "lost_light_percent": 100 * lost,
                    "flag": lost > LOST_LIMIT,
                }
            )
        )
    curves = pd.concat(frames, ignore_index=True)
    path = CACHE / "white_dwarf_like_light_curves.csv"
    csv = curves.to_csv(index=False)
    if path.exists() and path.read_text() == csv:
        print(f"Using {path}.")
    else:
        with _atomic_output(path) as tmp:
            tmp.write_text(csv)
        print(f"Saved {len(curves):,} measurements to {path}.")
    return curves


# ---------------------------------------------------------------- figures
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"


def _prediction_panel(ax, predicted):
    ax.bar(
        predicted.j_ab_low,
        predicted.percent_of_white_dwarfs,
        width=predicted.j_ab_high - predicted.j_ab_low,
        align="edge",
        color=GREY,
        edgecolor="white",
        linewidth=0.5,
    )
    cutoff = predicted.j_ab_high.iloc[-1]
    ax.axvline(cutoff, color="black", linestyle="--", linewidth=1)
    ax.annotate(
        "simulation\nstops here",
        (cutoff, 1),
        xycoords=ax.get_xaxis_transform(),
        xytext=(5, -5),
        textcoords="offset points",
        va="top",
    )
    ax.set(
        xlabel=r"F146 magnitude (white dwarfs: $J_{\mathrm{AB}}$, about 0.1 mag brighter)",
        ylabel="% per 0.25 mag",
        title="Simulated white dwarfs in Roman's bulge fields (Lin & Daylan 2026)",
    )


def plot_catalog_depth(archive, field, predicted):
    """Compare one full detector catalog in each of three fields."""
    entries = FIELDS[field]["depth_catalogs"]
    edges = np.arange(14, 28.01, 0.25)

    def build():
        counts, sizes, limits = [], [], []
        for _, path, _ in entries:
            with archive.open(f"{ROOT}/{path}_wfi13_f146_cat.parquet", "rb") as stream:
                flux = pd.read_parquet(stream, columns=["psf_flux"]).psf_flux
            mag = 31.4 - 2.5 * np.log10(flux.where(flux > 0))
            counts.append(np.histogram(mag.dropna(), edges)[0])
            sizes.append(len(flux))
            limits.append(mag.quantile(0.95))
        return {"counts": counts, "sizes": sizes, "limits": limits}

    data = cached(
        f"{field}_catalog_depth", {"step": "catalog-depth-v1", "catalogs": entries}, build
    )
    fig, ax = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True, height_ratios=(1.7, 1), layout="constrained"
    )
    for (name, _, color), n, size, limit in zip(
        entries, data["counts"], data["sizes"], data["limits"], strict=True
    ):
        peak = n.argmax()
        print(
            f"{name}, {size:,} sources. Most common F146 {edges[peak]:.2f}–{edges[peak + 1]:.2f}. "
            f"95% brighter than {limit:.1f}."
        )
        ax[0].stairs(n, edges, color=color, lw=2, label=f"{name} ({size:,})")
    ax[0].set(
        yscale="log",
        ylim=(5, 2e5),
        ylabel="Sources per 0.25 mag",
        title="Roman's single-exposure catalogs\nSame detector, filter and 66 s exposure",
    )
    ax[0].legend(frameon=False, loc="upper left")
    _prediction_panel(ax[1], predicted)
    ax[1].set_xlim(14, 28)
    rp.save(fig, "1_catalog_depth")


def _extent(ex):
    end = ex["sci"].shape[-1] - 0.5
    return -0.5, end, -0.5, end


def plot_finding_stars(field, ex, st, found, stars):
    cat = ex["catalog"]
    ok = outside_bright_areas(stars)
    fig, ax = plt.subplots(2, 3, figsize=(16, 10.8), layout="constrained")
    mid = len(ex["stems"]) // 2
    images = (
        np.where(ex["bad"][mid], np.nan, ex["sci"][mid]) - 2,
        np.where(st["empty"], np.nan, st["mean"] - found["sky"]),
        np.where(st["empty"] | found["bright"], np.nan, st["mean"] - found["sky"] - found["model"]),
    )
    names = (
        "One exposure and its catalog",
        f"Stack of {len(ex['stems'])} exposures",
        "Stack after subtracting our stars",
    )
    grid = np.arange(len(st["mean"])) / 2 - 0.25
    searched = ~(st["empty"] | found["bright"])
    counted = ok & ~inside(st["empty"], stars.x, stars.y)
    for r, (x0, y0, width) in enumerate(FIELDS[field]["finding_views"]):
        x_cells = (grid >= x0) & (grid < x0 + width)
        y_cells = (grid >= y0) & (grid < y0 + width)
        area = (searched & np.outer(y_cells, x_cells)).sum() / 4
        in_view = (
            counted
            & (stars.x >= x0)
            & (stars.x < x0 + width)
            & (stars.y >= y0)
            & (stars.y < y0 + width)
        )
        density = 1000 * in_view.sum() / area if area else np.nan
        print(f"Figure 2, row {r + 1}: {density:.1f} stars per 1,000 searched square pixels.")
        for a, im, name in zip(ax[r], images, names, strict=True):
            a.imshow(np.arcsinh(im), cmap="gray", vmin=-0.5, vmax=4.5, extent=_extent(ex))
            a.set_facecolor("0.45")  # no data, or not searched
            a.set(xlim=(x0, x0 + width), ylim=(y0, y0 + width), title=name if r == 0 else "")
            a.contour(grid, grid, found["bright"], [0.5], colors="#f2a600", linewidths=1.5)
            a.set_xlabel("Reference x (pixels)")
        ax[r, 0].set_ylabel("Reference y (pixels)")
        ax[r, 0].scatter(
            cat.x, cat.y, s=90, fc="none", ec=GREEN, lw=1.5, label="In Roman's catalog"
        )
        s = ok & stars.in_catalog
        ax[r, 1].scatter(
            stars.x[s],
            stars.y[s],
            s=90,
            fc="none",
            ec=GREEN,
            lw=1.5,
        )
        s = ok & ~stars.in_catalog
        ax[r, 1].scatter(stars.x[s], stars.y[s], s=30, fc="none", ec=ORANGE, lw=1.1, label="New")
        ax[r, 1].scatter(
            found["holes"][:, 0],
            found["holes"][:, 1],
            s=200,
            marker="+",
            c=BLUE,
            lw=2.5,
            label="Saturated star",
        )
    ax[1, 0].plot([], [], c="#f2a600", label="Area not searched")
    catalog_handles, _ = ax[1, 0].get_legend_handles_labels()
    search_handles, _ = ax[0, 1].get_legend_handles_labels()
    fig.legend(
        handles=catalog_handles + search_handles,
        loc="outside upper center",
        ncols=4,
        frameon=False,
        fontsize=10,
    )
    rp.save(fig, "2_finding_stars")


def before_list(found):
    """Stars from the search before the halo and spike model is applied."""
    d = table({k[7:]: v for k, v in found.items() if k.startswith("before_")})
    d = d[~d.saturated].reset_index(drop=True)
    d["bright_area"] = False
    d["point_like"] = True
    d.attrs["settings"] = str(found["settings"]) + " before"
    return d


def color_check(stars, bands):
    """Return which stars could be checked and which were seen at 4 sigma."""
    checked = np.array([stars[f"checked_{b}"] for b in bands])
    seen = np.array([stars[f"snr_{b}"] > 4 for b in bands])
    return checked.any(axis=0), (checked & seen).any(axis=0)


def percent_seen(stars, bands):
    checked, seen = color_check(stars, bands)
    return 100 * seen[checked].mean() if checked.any() else np.nan


def spike_table(field, lists):
    """Detections of F146 24–26 along the three longest spikes, and the number expected there."""
    (x0, y0), angles = FIELDS[field]["spikes"]
    dx0, dy0 = _reference_stamp_offset(field)
    x0, y0 = x0 + dx0, y0 + dy0
    rows = []
    for name, s in lists:
        s = s[s.mag.between(24, 26) & outside_bright_areas(s)]
        dx, dy = s.x - x0, s.y - y0
        r, turn = np.hypot(dx, dy), np.degrees(np.arctan2(dy, dx))
        on, side = np.zeros(len(s), bool), np.zeros(len(s), bool)
        for a in angles:
            off = np.abs(np.sin(np.radians(turn - a))) * r
            near = (r > 150) & (np.abs(turn - a) < 10)
            on, side = on | (near & (off < 1.2)), side | (near & (off > 4) & (off < 14))
        bands = FIELDS[field]["color_bands"]
        rows.append(
            (
                name,
                on.sum(),
                round(side.sum() * 0.12),
                percent_seen(s[on], bands),
                percent_seen(s[side], bands),
            )
        )
    return pd.DataFrame(
        rows,
        columns=(
            "Search",
            "Detections on the spikes",
            "Expected there",
            "On the spikes: seen in another filter (%)",
            "Beside them: seen in another filter (%)",
        ),
    )


def gaia_positions(ex, gaia):
    """Propagate Gaia DR4 coordinates to the middle Roman exposure."""
    if ex["epoch"] is None:
        raise ValueError("An exposure date is required to propagate Gaia positions.")
    (ra, dec), years = ex["sky_origin"], ex["epoch"] - 2017.5
    pm = gaia[["pmra", "pmdec"]].fillna(gaia[["pmra", "pmdec"]].median()).to_numpy() * years / 1000
    sky = np.c_[
        np.ones(len(gaia)),
        (gaia.ra - ra) * 3600 * np.cos(np.radians(dec)) + pm[:, 0],
        (gaia.dec - dec) * 3600 + pm[:, 1],
    ]
    out = gaia.copy()
    out[["x", "y"]] = sky @ ex["reference_plane"]
    return out


def match_gaia(ex, stars, gaia):
    """Gaia DR4 sources matched to our stars within 0.7 px, at the epoch of the Roman images."""
    stars = stars[outside_bright_areas(stars)]
    out = gaia_positions(ex, gaia)
    d, index = cKDTree(stars[["x", "y"]].values).query(out[["x", "y"]].values)
    out["star"] = stars.index.to_numpy()[index]
    out = out[d < 0.7].sort_values("phot_g_mean_mag").drop_duplicates("star")
    out = out.join(stars[["mag", "bright_area"]], on="star")
    return out[~out.bright_area & ((out.mag - out.phot_g_mean_mag).abs() < 2.5)]  # no chance pairs


def plot_gaia(field, stars, gaia, matched, picks):
    """How deep Gaia reaches in this field, and the motions it measures."""
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5), layout="constrained")
    s, bins = stars[outside_bright_areas(stars)], np.arange(17, 27.1, 0.5)
    ax[0].hist(s.mag, bins, histtype="step", lw=2, color=ORANGE, label="All our stars")
    ax[0].hist(
        matched.mag, bins, histtype="stepfilled", color=BLUE, alpha=0.6, label="Also in Gaia DR4"
    )
    for i, m in enumerate(picks.mag):
        ax[0].axvline(m, 0, 0.12, c="k", lw=2, label="Seven sample stars" if i == 0 else None)
    ax[0].set(
        yscale="log",
        xlabel="F146 magnitude",
        ylabel="Stars per 0.5 mag",
        title="Gaia stops where our search begins",
    )
    ax[0].legend(loc="upper left", frameon=False)
    m = matched.dropna(subset=["pmra", "pmdec"])
    m = m[np.hypot(m.pmra_error, m.pmdec_error) < 1]
    ax[1].errorbar(
        m.pmra,
        m.pmdec,
        m.pmdec_error,
        m.pmra_error,
        fmt="o",
        ms=4,
        lw=0.7,
        c=BLUE,
        label="Stars in both",
    )
    w = gaia[gaia.source_id == KNOWN_WHITE_DWARF].iloc[0]
    ax[1].plot(w.pmra, w.pmdec, "*", ms=15, c=ORANGE, mec="k", label="Known white dwarf")
    ax[1].set(
        xlabel="Motion in right ascension (mas/yr)",
        ylabel="Motion in declination (mas/yr)",
        title="Motions across the sky",
    )
    ax[1].legend(frameon=False)
    rp.save(fig, "7_gaia")


def plot_before_after(field, ex, st, found, before, stars):
    """Two regions searched before and after fitting the halos and spikes."""
    fig, ax = plt.subplots(2, 2, figsize=(13, 13.4), layout="constrained")
    sky, e = st["mean"] - found["sky"], _extent(ex)
    views = zip(ax, FIELDS[field]["finding_views"], (26, 25), strict=True)
    for row, (x0, y0, width), limit in views:
        for a, image, s, name in (
            (
                row[0],
                np.where(st["empty"], np.nan, sky),
                before,
                "Halos left in",
            ),
            (
                row[1],
                np.where(found["bright"], np.nan, sky - found["light"]),
                stars[outside_bright_areas(stars)],
                "Halos subtracted",
            ),
        ):
            a.imshow(np.arcsinh(image), cmap="gray", vmin=-0.5, vmax=4.5, extent=e)
            a.set_facecolor("0.45")
            s = s[s.mag < limit]
            checked, seen = color_check(s, FIELDS[field]["color_bands"])
            for take, color, label_ in (
                (seen, GREEN, "Seen in another filter"),
                (checked & ~seen, ORANGE, "Seen in F146 only"),
                (~checked, "0.55", "Not checked"),
            ):
                a.scatter(s.x[take], s.y[take], s=34, fc="none", ec=color, lw=1.2, label=label_)
            a.set(
                xlim=(x0, x0 + width),
                ylim=(y0, y0 + width),
                title=name,
                xlabel="Reference x (pixels)",
            )
        grid = np.arange(len(st["mean"])) / 2 - 0.25
        row[1].contour(grid, grid, found["bright"], [0.5], colors="#f2a600", linewidths=1.5)
        row[0].set_ylabel("Reference y (pixels)")
    handles, _ = ax[0, 0].get_legend_handles_labels()
    fig.legend(handles=handles, loc="outside upper center", ncols=3, frameon=False)
    rp.save(fig, "3_before_after")


def plot_completeness(field, ex, found, stars, injected):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    cat = ex["catalog"]
    lo, hi = FIELDS[field]["injected_mags"]
    bins = np.arange(min(16, lo - 5), hi + 0.01, 0.5)
    ax[0].hist(
        cat.mag[~inside(found["bright"], cat.x, cat.y)],
        bins,
        histtype="step",
        lw=2,
        color=GREEN,
        label="Roman's catalog, one exposure",
    )
    ax[0].hist(
        stars.mag[outside_bright_areas(stars)],
        bins,
        histtype="step",
        lw=2,
        color=ORANGE,
        label=f"Our search, {len(ex['stems'])} exposures",
    )
    ax[0].set(
        yscale="log",
        xlabel="F146 magnitude",
        ylabel="Stars per 0.5 mag",
        title="Stars in the searched area",
    )
    ax[0].legend(loc="upper left", frameon=False)
    edges, q = np.arange(lo, hi + 0.01, 0.5), ~injected.bright_area
    selections = [injected.found[q & injected.mag.between(m, m + 0.5)] for m in edges[:-1]]
    p = np.array([v.mean() for v in selections])
    n = np.array([len(v) for v in selections])
    error = 100 * np.sqrt(p * (1 - p) / n)
    ax[1].errorbar(edges[:-1] + 0.25, 100 * p, error, color=ORANGE, marker="o")
    ax[1].set(
        xlabel="F146 of the injected star",
        ylabel="Found (%)",
        title="Share of injected stars found",
        ylim=(-3, 105),
    )
    rp.save(fig, "4_completeness")


def plot_light_curve_noise(field, stars, predicted, picks):
    fig, ax = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True, height_ratios=(2.2, 1), layout="constrained"
    )
    s = stars.clean
    separated = separated_stars(stars)
    lo, hi = FIELDS[field]["injected_mags"]
    edges = np.arange(lo - 2, hi - 1.24, 0.25)
    bins = [stars[separated & stars.mag.between(m, m + 0.25)] for m in edges]
    ax[0].plot(stars.mag[s], 100 * stars.scatter[s], ".", ms=2, c="0.75", label="All usable stars")
    ax[0].plot(
        edges + 0.125,
        [100 * v.scatter.median() for v in bins],
        c=BLUE,
        lw=2,
        label="Separated stars, median",
    )
    ax[0].plot(
        edges + 0.125,
        [100 * v.expected.median() for v in bins],
        c="k",
        ls="--",
        lw=1.5,
        label="Expected from the pixel errors",
    )
    for mask, marker, color, legend_text in (
        (~picks.blended, "o", ORANGE, "Separated sample stars"),
        (picks.blended, "D", GREEN, "Blended sample stars"),
    ):
        ax[0].plot(
            picks.mag[mask],
            100 * picks.scatter[mask],
            marker,
            color=color,
            ms=8,
            mec="white",
            label=legend_text,
        )
    ax[0].set(
        yscale="log",
        ylim=(0.5, 60),
        ylabel="Scatter per 66 s exposure (%)",
        title="Light-curve noise",
    )
    ax[0].set_yticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    ax[0].legend(loc="upper left", frameon=False)
    _prediction_panel(ax[1], predicted)
    ax[1].set_xlim(lo - 2.5, hi)
    rp.save(fig, "5_light_curve_noise")


def plot_colors(field, stars, similar, predicted_colors, picks):
    fig, ax = plt.subplots(1, 2, figsize=(12, 6.5), sharey=True, layout="constrained")
    for a, band in zip(ax, FIELDS[field]["color_bands"], strict=True):
        s = outside_bright_areas(stars) & stars[f"checked_{band}"] & (stars[f"snr_{band}"] > 5)
        a.plot(
            (stars[band] - stars.mag)[s], stars.mag[s], ".", ms=2, c="0.7", label="All LMC stars"
        )
        w = s & similar
        a.plot(
            (stars[band] - stars.mag)[w],
            stars.mag[w],
            ".",
            ms=2,
            c=BLUE,
            label="WD-like brightness and colors",
        )
        prefix = f"{band.lower()}_minus_f146_p"
        a.fill_betweenx(
            predicted_colors.f146_low + 0.125,
            predicted_colors[prefix + "5"],
            predicted_colors[prefix + "95"],
            color="0.2",
            alpha=0.12,
            label="Modeled bulge white dwarf colors (5th–95th percentile)",
        )
        a.plot(
            picks[f"{band}-F146"],
            picks.mag,
            "o",
            c=ORANGE,
            ms=8,
            mec="white",
            label="Seven sample stars",
        )
        a.set(
            xlim=(-1.5, 2.5), ylim=(26.5, 17), xlabel=f"{band} − F146", title=f"{band} − F146 color"
        )
    ax[0].set_ylabel("F146 magnitude")
    ax[0].legend(loc="upper left", fontsize=9)
    rp.save(fig, "6_colors")


def plot_white_dwarf_like_light_curves(field, ex, st, picks, curves):
    _, hours = _exposure_times(field, ex)
    fig = plt.figure(figsize=(13, 15.5), layout="constrained")
    groups = (
        ("Separated", picks[~picks.blended], BLUE, ORANGE),
        ("Blended", picks[picks.blended], GREEN, GREEN),
    )
    heights = [size for _, group, _, _ in groups for size in (0.28, *([1] * len(group)))]
    grid = fig.add_gridspec(len(heights), 2, width_ratios=(1, 8), height_ratios=heights)
    image = np.where(st["empty"], np.nan, st["mean"])
    row = 0
    for title, group, color, circle in groups:
        heading = fig.add_subplot(grid[row, :])
        heading.set_axis_off()
        if row:
            heading.plot([0, 1], [0.93, 0.93], transform=heading.transAxes, c="0.55", lw=0.8)
        heading.text(
            0.01, 0.33, title, transform=heading.transAxes, color=color, fontsize=13, weight="bold"
        )
        for p in group.itertuples():
            row += 1
            c, a = (fig.add_subplot(grid[row, col]) for col in range(2))
            c.imshow(image, cmap="gray", extent=_extent(ex), vmin=1, vmax=2 + 0.5 * p.flux)
            c.set(xlim=(p.x - 10, p.x + 10), ylim=(p.y - 10, p.y + 10), xticks=[], yticks=[])
            c.add_patch(plt.Circle((p.x, p.y), 2, fc="none", ec=circle, lw=1.5))
            curve = curves[curves.star == p.star]
            y, bad = 100 * curve.flux.to_numpy(), curve.flag.to_numpy()
            a.errorbar(hours[~bad], y[~bad], 100 * p.scatter, fmt="o", ms=3, lw=0.6, c=color)
            a.plot(hours[bad], y[bad], "x", ms=5, c=ORANGE)
            a.axhline(100, c="k", lw=0.6)
            a.axhline(100 - 500 * p.scatter, c="k", lw=1, ls="--")
            margin = 25 * p.scatter
            lower = min(100 - 650 * p.scatter, np.nanmin(y) - margin)
            upper = max(100 + 500 * p.scatter, np.nanmax(y) + margin)
            a.set_ylim(lower, upper)
            a.set_title(
                f"Star {p.star}, F146 {p.mag:.2f}  |  {100 * p.scatter:.1f}% scatter  |  "
                f"neighbors {p.neighbor_light:.1f} × the star's light",
                loc="left",
                fontsize=11,
            )
            if row < len(heights) - 1:
                a.tick_params(labelbottom=False)
            else:
                a.set_xlabel("Hours since the first exposure began (UTC)")
        row += 1
    handles = [
        a.errorbar(
            [],
            [],
            [],
            fmt="o",
            ms=3,
            lw=0.6,
            c="0.35",
            label="Used (error bar: measured scatter)",
        ),
        *a.plot([], [], "x", ms=5, c=ORANGE, label="Not used: over 5% of the light on bad pixels"),
        *a.plot([], [], "k-", lw=0.6, label="Median"),
        *a.plot([], [], "k--", lw=1, label="5 × scatter below the median"),
    ]
    fig.supylabel("Brightness (% of median)")
    fig.legend(handles=handles, loc="outside upper center", ncols=4, frameon=False)
    rp.save(fig, "8_white_dwarf_like_light_curves")
