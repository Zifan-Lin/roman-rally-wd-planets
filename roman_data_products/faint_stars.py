"""Find faint stars in aligned Roman exposures and measure their light curves.

The LMC and bulge use the same F146 code. Cached results store their own settings and those of
upstream steps. Positions are in pixels of the middle exposure. Fluxes are in DN/s.
"""

import json
import multiprocessing as mp
import os
import shutil
import struct
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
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
    binary_dilation,
    center_of_mass,
    convolve,
    gaussian_filter,
    label,
    map_coordinates,
    maximum_filter,
    percentile_filter,
)
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import lsmr
from scipy.spatial import cKDTree

CACHE = rp.CACHE
HERE = Path(__file__).resolve().parent
ROOT = "stpubdata/roman/public"
F146_ZP = 31.4 - 2.5 * np.log10(54.78)  # AB magnitude of 1 DN/s
DO_NOT_USE = 1
WORKERS = min(4, os.cpu_count() or 1)
LOST_LIMIT = 0.05

FIELDS = {
    "lmc": dict(
        stamps="stamps.npz",
        rows="catalog_rows.parquet",
        psf="roman_wfi_epsf_0420.asdf",
        psf_point=4,  # grid point of the PSF file nearest the field
        psf_mags=(18.3, 20.8),
        fake_mags=(21, 27),
        sky_box=60,  # stack cells
        noise_edge=20,
        sort_stems=True,
        prepare_inputs=True,
        color_bands=("F087", "F062"),
        picks=(
            (23.5, False),
            (24, False),
            (24.5, False),
            (25, False),
            (25.4, False),
            (24.5, True),
            (25, True),
        ),
        finding_views=((255, 225, 80), (30, 0, 200)),
        depth_catalogs=(
            ("Bulge survey field, 29 Sep", "1054/L4/r0105402002001002021_0003", "#f47230"),
            ("LMC, this field, 17 Nov", "1018/L4/r0101801003001001109_0001", "#257de0"),
            ("Outskirts of M13, 4 Nov", "1055/L4/r0105502001001011001_0088", "#00b894"),
        ),
    ),
    "bulge": dict(
        stamps="bulge_stamps.npz",
        rows="bulge_rows.parquet",
        psf="roman_wfi_epsf_0420.asdf",
        psf_point=4,
        psf_mags=(16.8, 18.8),
        fake_mags=(18, 25),
        sky_box=60,
        noise_edge=20,
        sort_stems=False,
        prepare_inputs=False,
    ),
}
LIMITS = (50, 20, 10, 7, 5, 5)  # detection limits of the successive rounds, in sigma
SPIKES = (
    (15, 7.5, 6),
    (30, 5, 5),
)  # line half-length (cells), angle step (deg), limit: strong, then faint spikes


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
    rows = rp.read_catalogs(archive)
    curves = rp.catalog_light_curves(rows)
    stamps = rp.cut_stamps(archive, curves)
    if CACHE / settings["psf"] in missing:
        rp.roman_psf(archive, stamps, rp.star_positions(curves, stamps), verbose=False)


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
        dict(
            x=c.x_psf - float(x0[middle]),
            y=c.y_psf - float(y0[middle]),
            mag=31.4 - 2.5 * np.log10(c.psf_flux.where(c.psf_flux > 0)),
            ra=c.ra_psf,
            dec=c.dec_psf,
        )
    )
    n = sci.shape[-1]
    catalog = catalog[catalog.x.between(0, n - 1) & catalog.y.between(0, n - 1)]
    return dict(
        sci=sci,
        err=err,
        bad=bad,
        maps=maps,
        stems=stems,
        catalog=catalog.reset_index(drop=True),
        sky_origin=(ra, dec),
        reference_plane=ref,
        input_keys=(_file_key(f["stamps"]), _file_key(f["rows"])),
    )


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
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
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
        dict(step="stack-v1", inputs=ex["input_keys"], stems=ex["stems"], bad_bit=DO_NOT_USE),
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


def design(x, y, flux, n, s, psf):
    """Sparse matrix: the PSF of every star (columns) on every pixel or cell (rows)."""
    half = np.where(flux > 2000, 44, np.where(flux > 200, 24, 12))
    cx, cy = (x + 0.5) * s - 0.5, (y + 0.5) * s - 0.5
    rows, cols, vals = [], [], []
    for h in np.unique(half):
        o = np.arange(-h * s, h * s + 1)
        for k in np.flatnonzero(half == h):
            i, j = int(round(cx[k])) + o, int(round(cy[k])) + o
            i, j = i[(i >= 0) & (i < n)], j[(j >= 0) & (j < n)]
            if len(i) and len(j):
                v = psf((j - cy[k]) / s, (i - cx[k]) / s)
                rows.append((j[:, None] * n + i).ravel().astype("i4"))
                cols.append(np.full(v.size, k, dtype="i4"))
                vals.append(v.ravel())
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


def search(st, psf, box, holes, limits=LIMITS):
    """Detect, fit all stars together, subtract them, look again."""
    image, error, empty = st["mean"], st["error"], st["empty"]
    n = len(image)
    x, y = holes[:, 0].copy(), holes[:, 1].copy()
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
    stars = pd.DataFrame(dict(x=x, y=y, flux=flux, flux_err=err, mag=magnitude(flux)))
    stars["own_light"] = flux / (
        flux + others
    )  # share of the light at the star's centre that is its own
    stars["saturated"] = np.arange(len(x)) < nsat
    return stars, sky, model


GRID = np.arange(-45, 45.01, 0.5)


def spline(values):
    return RectBivariateSpline(GRID, GRID, values)


def stack_psf(st, psf, mags, box, holes, zp=F146_ZP):
    """The stack's own PSF within 5 px, from bright separated stars; Roman's model farther out."""
    image, empty, n = st["mean"], st["empty"], len(st["mean"])
    g = np.arange(-7, 7.01, 0.5)
    yy, xx = np.meshgrid(g, g, indexing="ij")
    core = np.hypot(xx, yy) < 3
    for _ in range(2):
        stars, sky, model = search(st, psf, box, holes, limits=(50, 20))
        u = np.where(empty, np.nan, image - sky)
        x, y, f = stars.x.values, stars.y.values, stars.flux.values
        tree, ref, cut = cKDTree(np.c_[x, y]), psf(g, g)[core].sum(), []
        for k in np.flatnonzero(pd.Series(magnitude(f, zp)).between(*mags) & ~stars.saturated):
            cx, cy = cells(x[k]), cells(y[k])
            i0, j0 = int(round(cx)) - 18, int(round(cy)) - 18
            if i0 < 0 or j0 < 0 or i0 + 37 > n or j0 + 37 > n:
                continue
            near = [j for j in tree.query_ball_point((x[k], y[k]), 4) if j != k]
            if any(f[j] > 0.1 * f[k] for j in near):
                continue
            q = np.s_[j0 : j0 + 37, i0 : i0 + 37]
            own = f[k] * psf((np.arange(j0, j0 + 37) - cy) / 2, (np.arange(i0, i0 + 37) - cx) / 2)
            c = u[q] - (model[q] - own)
            if np.isnan(c[10:27, 10:27]).any():
                continue
            v = map_coordinates(np.nan_to_num(c), [yy * 2 + cy - j0, xx * 2 + cx - i0], order=3)
            cut.append(v / v[core].sum() * ref)
        z = psf(GRID, GRID)
        a = np.searchsorted(GRID, -7)
        q = np.s_[a : a + len(g), a : a + len(g)]
        w = np.clip((6 - np.hypot(yy, xx)) / 1.5, 0, 1)
        z[q] = w * np.median(cut, axis=0) + (1 - w) * z[q]
        s = np.abs(GRID) <= 12
        z /= z[np.ix_(s, s)].sum() / 4
        psf = spline(z)
    return z, len(cut)


def bright_areas(image, empty):
    """Find regions with a bright 20th percentile in a box or along a line.

    The 6.5-pixel boxes trace halos. The 15- and 30-pixel lines follow diffraction spikes.
    """
    u = np.where(empty, image.max(), image)

    def over(p, k):
        return p > np.median(p) + k * (np.median(p) - np.percentile(p, 16))

    def large(z):
        part, _ = label(z)
        size = np.bincount(part.ravel())
        size[0] = 0
        return (size >= 200)[part]

    halo, spike = large(over(percentile_filter(u, 20, size=13), 5)), np.zeros_like(empty)
    for half, step, k in SPIKES:
        r, found = np.arange(-half, half + 0.1, 0.5), np.zeros_like(empty)
        for a in np.radians(np.arange(0, 180, step)):
            line = np.zeros((2 * half + 1, 2 * half + 1), bool)
            line[
                np.round(half + r * np.sin(a)).astype(int),
                np.round(half + r * np.cos(a)).astype(int),
            ] = True
            found |= over(percentile_filter(u, 20, footprint=line), k)
        spike |= large(found)
    return binary_dilation(halo | spike, iterations=2)


def inside(mask, x, y):
    n = len(mask) - 1
    j, i = (np.clip(np.round(cells(np.asarray(v))).astype(int), 0, n) for v in (y, x))
    return mask[j, i]


def find_stars(field, ex, st):
    f = FIELDS[field]
    key = dict(
        step="stars-v1",
        stack=str(st["settings"]),
        model=_file_key(f["psf"]),
        psf_point=f["psf_point"],
        psf_mags=f["psf_mags"],
        sky_box=f["sky_box"],
        limits=LIMITS,
        spikes=SPIKES,
        zp=F146_ZP,
    )

    def build():
        holes = saturated_stars(st["empty"])
        psf, n_psf = stack_psf(st, roman_model(field)[1], f["psf_mags"], f["sky_box"], holes)
        stars, sky, model = search(st, spline(psf), f["sky_box"], holes)
        bright = bright_areas(st["mean"], st["empty"])
        stars["bright_area"] = inside(bright, stars.x, stars.y)
        d, _ = cKDTree(ex["catalog"][["x", "y"]].values).query(stars[["x", "y"]].values)
        stars["in_catalog"] = d < 1
        out = {f"star_{c}": stars[c].values for c in stars}
        return dict(psf=psf, n_psf=n_psf, sky=sky, model=model, bright=bright, holes=holes, **out)

    d = cached(f"{field}_stars", key, build)
    stars = table({k[5:]: v for k, v in d.items() if k.startswith("star_")})
    stars.attrs["settings"] = str(d["settings"])
    return stars, d


# ---------------------------------------------------------------- worker processes
_EX = {}


def _start(field):
    _EX.update(load_exposures(field), field=field, native=roman_model(field)[0])


def run_parallel(field, job, tasks):
    """Run tasks in worker processes with one numerical thread per process."""
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    before = {k: os.environ.get(k) for k in keys}
    os.environ.update({k: "1" for k in keys})
    try:
        with mp.get_context("spawn").Pool(
            min(4, WORKERS), initializer=_start, initargs=(field,)
        ) as pool:
            return list(pool.imap(job, tasks))
    finally:
        for k, v in before.items():
            os.environ.pop(k) if v is None else os.environ.update({k: v})


# ---------------------------------------------------------------- completeness
VARIANCE = 0.033  # (DN/s)^2 of photon noise per DN/s, from the err arrays


def _trial(task):
    """One fake-star run (seed is an integer) or one half of the exposures ("even" / "odd")."""
    seed, psf, holes, mags, box = task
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
        return search(st, spline(psf), box, holes)[0][["x", "y", "mag"]]
    rng = np.random.default_rng(seed)
    g = np.arange(22, size - 21, 20)
    x, y = (v.ravel() + rng.uniform(-6, 6, v.size) for v in np.meshgrid(g, g))
    mag = rng.uniform(*mags, x.size)
    flux = 10 ** (-0.4 * (mag - F146_ZP))
    sci, err, o = sci.copy(), err.copy(), np.arange(-12, 13)
    for i, (a, m) in enumerate(maps):
        for u, v, f in zip(*(a[:, None] + m @ np.vstack([x, y])), flux, strict=True):
            p, q = int(round(u)) + o, int(round(v)) + o
            if min(p[0], q[0]) < 0 or max(p[-1], q[-1]) >= size:
                continue
            s, z = f * np.clip(_EX["native"](q - v, p - u), 0, None), np.ix_(q, p)
            sci[i][z] += np.where(
                bad[i][z], 0, s + rng.normal(size=s.shape) * np.sqrt(s * VARIANCE)
            )
            err[i][z] = np.sqrt(err[i][z] ** 2 + s * VARIANCE)
    st = dict(zip(("mean", "error", "empty"), stack(sci, err, bad, maps, size), strict=True))
    stars = search(st, spline(psf), box, holes)[0]
    d, j = cKDTree(stars[["x", "y"]].values).query(np.c_[x, y])
    return pd.DataFrame(dict(x=x, y=y, mag=mag, found_mag=stars.mag.values[j], distance=d))


def completeness(field, ex, found, trials=4):
    """Repeat the search with injected stars and again on each half of the exposures."""
    f = FIELDS[field]
    key = dict(
        step="fakes-v1",
        stars=str(found["settings"]),
        trials=trials,
        fake_mags=f["fake_mags"],
        variance=VARIANCE,
    )

    def build():
        tasks = [
            (s, found["psf"], found["holes"], f["fake_mags"], f["sky_box"])
            for s in ["even", "odd", *range(1, trials + 1)]
        ]
        even, odd, *fakes = run_parallel(field, _trial, tasks)
        fakes = pd.concat(fakes)
        xy = np.c_[found["star_x"], found["star_y"]]
        twice = np.all(
            [cKDTree(h[["x", "y"]].values).query(xy)[0] < 0.75 for h in (even, odd)], axis=0
        )
        return dict(twice=twice, **{f"fake_{c}": fakes[c].values for c in fakes})

    d = cached(f"{field}_fakes", key, build)
    fakes = table({k[5:]: v for k, v in d.items() if k.startswith("fake_")})
    fakes["found"] = (fakes.distance < 0.75) & ((fakes.found_mag - fakes.mag).abs() < 0.5)
    fakes["bright_area"] = inside(found["bright"], fakes.x, fakes.y)
    return fakes, d["twice"]


# ---------------------------------------------------------------- colors
BOX = 420  # pixels cut from each color exposure: the field, rotated by about 12 degrees
COLOR_VERSION = "color-cut-v1"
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
    try:
        im = _read_color_rows(fs, file, x0, y0)
    except Exception as exc:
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
    key = dict(
        step="color-stack-v1",
        cut=COLOR_VERSION,
        band=band,
        stems=stems,
        inputs=ex["input_keys"],
        box=BOX,
        bad_bit=DO_NOT_USE,
    )
    digest = sha256(_settings_text(key).encode()).hexdigest()[:16]
    parts = CACHE / f"{field}_{band}_parts" / digest

    def build():
        parts.mkdir(parents=True, exist_ok=True)
        ref = ex["catalog"]
        middle = ref.iloc[int(np.argmin(np.hypot(ref.x - 182, ref.y - 182)))]
        paths = [parts / f"{s}.npz" for s in stems]
        todo = [
            (fs, s, ref, middle.ra, middle.dec, p)
            for s, p in zip(stems, paths, strict=True)
            if not p.exists()
        ]
        print(
            f"{band}: {len(paths) - len(todo)} of {len(paths)} cutouts already saved.", flush=True
        )
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda a: _color_exposure(*a), todo))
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


def add_color(field, band, st, stars):
    """Flux of every F146 star in another band, at its fixed F146 position."""
    key = dict(step="color-flux-v1", stack=str(st["settings"]), stars=stars.attrs["settings"])
    box = FIELDS[field]["sky_box"]

    def build():
        psf, _ = stack_psf(st, roman_model(field)[1], (19, 21.5), box, saturated_stars(st["empty"]))
        n, sky, model, f = len(st["mean"]), sky_map(st["mean"], st["empty"], box), 0, None
        matrix = design(stars.x.values, stars.y.values, stars.flux.values, n, 2, spline(psf))
        for _ in range(4):
            crowd = scatter((st["mean"] - sky - model)[~st["empty"]])
            f, model, e = fit_fluxes(matrix, st["mean"] - sky, st["error"], st["empty"], f, crowd)
            sky = sky_map(st["mean"] - model, st["empty"], box)
        d, j = cKDTree(stars[["x", "y"]].values).query(st["stars"][:, :2])
        ok = (
            (d < 0.5)
            & (f[j] > 50)
            & (stars.own_light.values[j] > 0.9)
            & ~stars.bright_area.values[j]
        )
        njy = np.median(st["stars"][ok, 2] / f[j][ok])  # nJy per DN/s, from Roman's catalog
        return dict(
            mag=31.4 - 2.5 * np.log10(np.where(f > 0, f * njy, np.nan)),
            snr=f / e,
            njy=njy,
            n=ok.sum(),
        )

    return cached(f"{field}_{band}_flux", key, build)


# ---------------------------------------------------------------- light curves
def _photometry(task):
    """Fit all stars in one exposure, or refit within 3 px with fixed neighbour fluxes."""
    i, x0, y0, start, usual = task
    sci, err, bad, (a, m) = (
        _EX["sci"][i].astype(float),
        _EX["err"][i].astype(float),
        _EX["bad"][i],
        _EX["maps"][i],
    )
    n = len(sci)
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
    w, columns, hidden = np.where(bad, 0, 1 / err**2).ravel(), matrix.tocsc(), bad.ravel()
    for c, star in enumerate(k):
        q = slice(columns.indptr[c], columns.indptr[c + 1])
        p, v = columns.indices[q], columns.data[q]
        near = np.hypot(p % n - x[star], p // n - y[star]) < 3
        p, v = p[near], v[near]
        h = (w[p] * v * v).sum()
        if h > 0:
            flux[star] = f[c] + (w[p] * v * left[p]).sum() / h
            error[star] = 1 / np.sqrt(h)
            lost[star] = v[hidden[p]].sum() / v.sum()
    return flux, error, lost


def light_curves(field, ex, stars):
    """Flux, error and share of light on bad pixels: arrays of (exposure, star)."""
    key = dict(step="light-curves-v1", stars=stars.attrs["settings"], inputs=ex["input_keys"])

    def build():
        n, args = len(ex["stems"]), (stars.x.values, stars.y.values, stars.flux.values)
        first = np.array(run_parallel(field, _photometry, [(i, *args, None) for i in range(n)]))
        usual = np.nan_to_num(np.nanmedian(first, axis=0))
        out = run_parallel(field, _photometry, [(i, *args, usual) for i in range(n)])
        flux, error, lost = (np.array(v, dtype="f4") for v in zip(*out, strict=True))
        return dict(flux=flux, error=error, lost=lost)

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
    stars["clean"] = ~stars.bright_area & ~stars.saturated & (ref > 0)
    size = ex["sci"].shape[-1]
    edge = FIELDS[field]["noise_edge"]
    stars["clean"] &= stars.x.between(edge, size - edge) & stars.y.between(edge, size - edge)
    return stars


def white_dwarf_like(field, stars, predicted, predicted_colors):
    """Pick stars using model colors and compare their magnitudes to the simulated sample."""
    p = predicted_colors.set_index("f146_low").reindex(np.floor(stars.mag * 4) / 4)
    ok = stars.clean & stars.twice & (stars.usable > 0.8)
    for band in FIELDS[field]["color_bands"]:
        ok &= stars[f"snr_{band}"] > 5
        c, low = (stars[band] - stars.mag).values, f"{band.lower()}_minus_f146_p"
        ok &= (c > p[low + "5"].values) & (c < p[low + "95"].values)
    picks = []
    for mag, blended in FIELDS[field]["picks"]:
        kind = stars.own_light.between(0.2, 0.5) if blended else clear_stars(stars)
        s = stars[ok & kind & stars.mag.between(mag - 0.1, mag + 0.1)]
        k = (s.scatter - s.scatter.median()).abs().idxmin()
        picks.append(dict(star=k, asked=mag, blended=blended, similar=len(s)))
    picks = pd.DataFrame(picks).join(stars, on="star")
    picks["percent_brighter"] = np.interp(
        picks.mag, predicted.j_ab_high, predicted.percent_of_white_dwarfs.cumsum()
    )
    picks["F087-F146"] = picks.F087 - picks.mag
    picks["F062-F146"] = picks.F062 - picks.mag
    return ok, picks


# ---------------------------------------------------------------- tables and light-curve export
def outside_bright_areas(stars):
    return ~stars.bright_area & ~stars.saturated


def clear_stars(stars):
    return stars.clean & (stars.own_light > 0.7) & (stars.nearest > 2)


def catalog_comparison(ex, stars, found):
    """Count sources and compare magnitudes for separated matches in the same footprint."""
    cat = ex["catalog"]
    outside = ~inside(found["bright"], cat.x, cat.y)
    d, j = cKDTree(stars[["x", "y"]].values).query(cat[["x", "y"]].values)
    iso = (d < 0.5) & (stars.own_light.values[j] > 0.97) & ~stars.bright_area.values[j]
    dm = stars.mag.values[j] - cat.mag.values
    offsets = {}
    for m in range(16, 23):
        selected = iso & cat.mag.between(m, m + 1)
        if selected.sum() > 4:
            offsets[m] = (np.median(dm[selected]), scatter(dm[selected]))
    return dict(
        stars=len(stars),
        outside=int(outside_bright_areas(stars).sum()),
        catalog=len(cat),
        outside_catalog=int(outside.sum()),
        offsets=offsets,
    )


def recovery_table(ex, found, fakes, stars, bins):
    cat = ex["catalog"]
    outside = ~inside(found["bright"], cat.x, cat.y)
    rows = []
    for lo, hi in bins:
        s = outside_bright_areas(stars) & stars.mag.between(lo, hi)
        q = ~fakes.bright_area & fakes.mag.between(lo, hi)
        rows.append(
            (
                f"{lo:g}–{hi:g}",
                100 * fakes.found[q].mean(),
                int(s.sum()),
                int((outside & cat.mag.between(lo, hi)).sum()),
                100 * stars.twice[s].mean(),
            )
        )
    return pd.DataFrame(
        rows,
        columns=(
            "F146",
            "Fake stars found (%)",
            "Our stars",
            "In Roman's catalog",
            "Seen in both halves (%)",
        ),
    )


def noise_table(stars, bins):
    rows = []
    clear = clear_stars(stars)
    for lo, hi in bins:
        q = stars.mag.between(lo, hi)
        rows.append(
            (
                f"{lo:.1f}–{hi:.1f}",
                100 * stars.scatter[q & stars.clean].median(),
                100 * stars.scatter[q & clear].median(),
                100 * stars.expected[q & clear].median(),
            )
        )
    return pd.DataFrame(
        rows, columns=("F146", "All stars (%)", "Clear stars (%)", "Expected from pixel errors (%)")
    )


def picks_table(picks):
    return pd.DataFrame(
        {
            "F146": [f"{p.mag:.2f}{', blended' if p.blended else ''}" for p in picks.itertuples()],
            "F087 − F146": picks["F087-F146"].round(2),
            "F062 − F146": picks["F062-F146"].round(2),
            "Scatter (%)": (100 * picks.scatter).round(1),
            "5σ dip in one exposure (%)": (500 * picks.scatter).round().astype(int),
            "Simulated white dwarfs brighter (%)": picks.percent_brighter.round().astype(int),
        }
    )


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
                dict(
                    star=p.star,
                    f146=p.mag,
                    bjd_tdb=(times.tdb + delay).jd,
                    flux=y / np.nanmedian(y[lost <= LOST_LIMIT]),
                    flux_err=p.scatter,
                    lost_light_percent=100 * lost,
                    flag=lost > LOST_LIMIT,
                )
            )
        )
    curves = pd.concat(frames, ignore_index=True)
    path = CACHE / "white_dwarf_like_light_curves.csv"
    with _atomic_output(path) as tmp:
        curves.to_csv(tmp, index=False)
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
        return dict(counts=counts, sizes=sizes, limits=limits)

    data = cached(f"{field}_catalog_depth", dict(step="catalog-depth-v1", catalogs=entries), build)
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
        np.where(st["empty"], np.nan, st["mean"] - found["sky"] - found["model"]),
    )
    names = (
        "One exposure and its catalog",
        f"Stack of {len(ex['stems'])} exposures",
        "Stack after subtracting our stars",
    )
    grid = np.arange(len(st["mean"])) / 2 - 0.25
    for r, (x0, y0, width) in enumerate(FIELDS[field]["finding_views"]):
        for a, im, name in zip(ax[r], images, names, strict=True):
            a.imshow(np.arcsinh(im), cmap="gray", vmin=-0.5, vmax=4.5, extent=_extent(ex))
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
            label="Also in Roman's catalog",
        )
        s = ok & ~stars.in_catalog
        ax[r, 1].scatter(stars.x[s], stars.y[s], s=30, fc="none", ec=ORANGE, lw=1.1, label="New")
        ax[r, 1].scatter(
            stars.x[stars.saturated],
            stars.y[stars.saturated],
            s=200,
            marker="+",
            c=BLUE,
            lw=2.5,
            label="Saturated star",
        )
    ax[1, 0].plot([], [], c="#f2a600", label="Flagged bright area")
    for a in ax[:, :2].ravel():
        a.legend(loc="upper left", fontsize=9)
    rp.save(fig, "2_finding_stars")


def plot_completeness(field, ex, found, stars, fakes):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    cat = ex["catalog"]
    lo, hi = FIELDS[field]["fake_mags"]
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
        title="Stars outside the bright areas",
    )
    ax[0].legend(loc="upper left", frameon=False)
    for q, color, name in (
        (~fakes.bright_area, ORANGE, "Outside bright areas"),
        (fakes.bright_area, GREY, "Inside bright areas"),
    ):
        edges = np.arange(lo, hi + 0.01, 0.5)
        selections = [fakes.found[q & fakes.mag.between(m, m + 0.5)] for m in edges[:-1]]
        p = np.array([v.mean() for v in selections])
        n = np.array([len(v) for v in selections])
        ax[1].errorbar(
            edges[:-1] + 0.25,
            100 * p,
            100 * np.sqrt(p * (1 - p) / n),
            color=color,
            marker="o",
            label=name,
        )
    ax[1].set(
        xlabel="F146 of the fake star",
        ylabel="Found (%)",
        title="Share of fake stars found",
        ylim=(-3, 105),
    )
    ax[1].legend(frameon=False)
    rp.save(fig, "3_completeness")


def plot_light_curve_noise(field, stars, predicted, picks):
    fig, ax = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True, height_ratios=(2.2, 1), layout="constrained"
    )
    s = stars.clean
    clear = clear_stars(stars)
    lo, hi = FIELDS[field]["fake_mags"]
    edges = np.arange(lo - 2, hi - 1.24, 0.25)
    bins = [stars[clear & stars.mag.between(m, m + 0.25)] for m in edges]
    ax[0].plot(stars.mag[s], 100 * stars.scatter[s], ".", ms=2, c="0.75", label="All usable stars")
    ax[0].plot(
        edges + 0.125,
        [100 * v.scatter.median() for v in bins],
        c=BLUE,
        lw=2,
        label="Clear stars, median",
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
        (~picks.blended, "o", ORANGE, "Clear stand-ins"),
        (picks.blended, "D", GREEN, "Blended stand-ins"),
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
    rp.save(fig, "4_light_curve_noise")


def plot_colors(field, stars, predicted_colors, picks):
    fig, ax = plt.subplots(1, 2, figsize=(12, 6.5), sharey=True, layout="constrained")
    for a, band in zip(ax, FIELDS[field]["color_bands"], strict=True):
        s = outside_bright_areas(stars) & (stars[f"snr_{band}"] > 5)
        a.plot((stars[band] - stars.mag)[s], stars.mag[s], ".", ms=2, c=GREY, label="LMC stars")
        prefix = f"{band.lower()}_minus_f146_p"
        a.fill_betweenx(
            predicted_colors.f146_low + 0.125,
            predicted_colors[prefix + "5"],
            predicted_colors[prefix + "95"],
            color=BLUE,
            alpha=0.2,
            label="Modeled bulge white dwarf colors (5th–95th percentile)",
        )
        a.plot(
            picks[f"{band}-F146"],
            picks.mag,
            "o",
            c=ORANGE,
            ms=8,
            mec="white",
            label="Seven stand-ins",
        )
        a.set(
            xlim=(-1.5, 2.5), ylim=(26.5, 17), xlabel=f"{band} − F146", title=f"{band} − F146 color"
        )
    ax[0].set_ylabel("F146 magnitude")
    ax[0].legend(loc="upper left", fontsize=9)
    rp.save(fig, "5_colors")


def plot_white_dwarf_like_light_curves(field, ex, st, picks, curves):
    _, hours = _exposure_times(field, ex)
    fig, axes = plt.subplots(
        len(picks), 2, figsize=(13, 15), width_ratios=(1, 8), layout="constrained"
    )
    image = np.where(st["empty"], np.nan, st["mean"])
    for (c, a), p in zip(axes, picks.itertuples(), strict=True):
        c.imshow(image, cmap="gray", extent=_extent(ex), vmin=1, vmax=2 + 0.5 * p.flux)
        c.set(xlim=(p.x - 10, p.x + 10), ylim=(p.y - 10, p.y + 10), xticks=[], yticks=[])
        c.add_patch(plt.Circle((p.x, p.y), 2, fc="none", ec=ORANGE, lw=1.5))
        curve = curves[curves.star == p.star]
        y, bad = 100 * curve.flux.to_numpy(), curve.flag.to_numpy()
        a.errorbar(hours[~bad], y[~bad], 100 * p.scatter, fmt="o", ms=3, lw=0.6, c=BLUE)
        a.plot(hours[bad], y[bad], "x", ms=5, c=ORANGE)
        a.axhline(100, c="k", lw=0.6)
        a.axhline(100 - 500 * p.scatter, c="k", lw=1, ls="--")
        margin = 25 * p.scatter
        lower = min(100 - 650 * p.scatter, np.nanmin(y) - margin)
        upper = max(100 + 500 * p.scatter, np.nanmax(y) + margin)
        a.set_ylim(lower, upper)
        kind = ", blended" if p.blended else ""
        a.set_title(
            f"Star {p.star}, F146 {p.mag:.2f}{kind}  |  {100 * p.scatter:.1f}% scatter",
            loc="left",
            fontsize=11,
        )
    axes[-1, 1].set_xlabel("Hours since the first exposure began (UTC)")
    fig.supylabel("Brightness (% of median)")
    rp.save(fig, "6_white_dwarf_like_light_curves")
