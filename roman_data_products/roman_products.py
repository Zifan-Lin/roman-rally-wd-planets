"""Helpers for explore_roman_products.ipynb: Roman's data products and light-curve precision.

Field: Roman program 1018, LMC, 17 November 2026, detector WFI13, 216 F146 exposures of 66 s.
Target: the saturated DB white dwarf Gaia DR4 4657977695738959104 and the stars around it.
Every file is read from the public anonymous S3 bucket ``stpubdata``.
"""

import importlib
import inspect
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import asdf
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import s3fs
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.nddata import NoOverlapError, PartialOverlapError, overlap_slices
from astropy.stats import sigma_clipped_stats
from astropy.table import QTable
from astropy.time import Time
from astropy.timeseries import LombScargle
from matplotlib.colors import AsinhNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from photutils.aperture import CircularAnnulus, CircularAperture, aperture_photometry
from photutils.background import LocalBackground, MMMBackground
from photutils.psf import (
    EPSFBuilder,
    EPSFStar,
    EPSFStars,
    ImagePSF,
    PSFPhotometry,
    SourceGrouper,
)
from roman_datamodels.dqflags import pixel as PIXEL_FLAGS
from scipy.ndimage import binary_dilation, gaussian_filter, map_coordinates, maximum_filter
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

ROOT = "stpubdata/roman/public"
SERIES = ROOT + "/1018/{level}/r0101801003001001{n:03d}_0001_wfi13_f146"
VISIT = ROOT + "/1018/{level}/r01018_p_v01003001001{n:03d}_082m68x30y41_f146"
N_SERIES = 216
EXAMPLE = 109  # exposure 109 of 216, near the middle of the series
WD = SkyCoord(
    80.556625, -69.764018, unit="deg"
)  # Gaia DR4 4657977695738959104 carried to 17 Nov 2026
PIXEL = 0.11  # arcsec per WFI pixel
HALF = 182  # stamp half-width in pixels: 365 px = 40 arcsec
STAR_RADIUS = 150  # stars used lie within this many pixels of the white dwarf
BACKGROUND = (12, 20)  # sky annulus radii in pixels
RADII = (1.5, 2.0, 3.0, 4.0, 6.0)  # aperture radii in pixels tried for the light curves
ROMAN_RADII = (1.83, 3.67, 7.34)  # the catalog's 0.2, 0.4, 0.8″ apertures, in pixels (metadata)
ISOLATED = 0.5  # arcsec: a star counts as isolated if its nearest catalog neighbour is farther
CATALOG_COLUMNS = [
    "label",
    "x_psf",
    "y_psf",
    "x_psf_err",
    "y_psf_err",
    "ra_psf",
    "dec_psf",
    "psf_flux",
    "psf_flux_err",
    "aper_bkg_flux",
    "aper01_flux",
    "aper01_flux_err",
    "aper02_flux",
    "aper02_flux_err",
    "aper04_flux",
    "aper04_flux_err",
    "aper08_flux",
    "aper08_flux_err",
    "segment_flux",
    "kron_flux",
    "kron_abmag",
    "psf_flags",
    "psf_gof",
    "image_flags",
    "warning_flags",
    "is_extended",
    "nn_distance",
    "sharpness",
    "fwhm",
]
DO_NOT_USE = int(PIXEL_FLAGS.DO_NOT_USE)
SATURATED = int(PIXEL_FLAGS.SATURATED)
FIGURES = Path("figures")
CACHE = Path("cache")
WORKERS = 8  # Lower this to cap the automatic worker count.
MEMORY_PER_WORKER = 4 * 1024**3

CATALOG_PSF_LABEL = "Roman catalog PSF flux"
EMPIRICAL_PSF_LABEL = "Our empirical PSF fit"
ROMAN_MODEL_PSF_LABEL = "Our fit with Roman's PSF model"


# ---------------------------------------------------------------- small helpers
def setup():
    """Print package versions, set the plotting style and connect to the public Roman bucket."""
    for name in (
        "numpy",
        "pandas",
        "matplotlib",
        "astropy",
        "asdf",
        "roman_datamodels",
        "s3fs",
        "photutils",
        "pyarrow",
    ):
        print(f"{name:17s} {importlib.import_module(name).__version__}")
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": True,
            "legend.framealpha": 1,
            "legend.edgecolor": "0.6",
            "image.origin": "lower",
        }
    )
    FIGURES.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    return s3fs.S3FileSystem(anon=True)


@contextmanager
def open_asdf(fs, path):
    with (
        fs.open(path, "rb", block_size=4 * 1024**2) as handle,
        asdf.open(handle, memmap=False) as document,
    ):
        yield document["roman"]


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.show()


def robust_scatter(values, axis=None):
    """Standard deviation estimated from the median absolute deviation (insensitive to outliers).
    Pixels with no value at all give NaN without a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(values, axis=axis, keepdims=True)
        return 1.4826 * np.nanmedian(np.abs(values - med), axis=axis)


def sky_level(values):
    """3-sigma-clipped median of the finite values (bad pixels are NaN and are left out)."""
    values = np.asarray(values, dtype=float)
    return sigma_clipped_stats(values[np.isfinite(values)], sigma=3)[1]


def quiet_nanmedian(values, axis):
    """np.nanmedian without the warning for pixels that have no value at all (they give NaN)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(values, axis=axis)


def ab_mag(flux_njy):
    return 31.4 - 2.5 * np.log10(flux_njy)


def stretch(image, lo=5, hi=99.5):
    finite = image[np.isfinite(image)]
    return dict(zip(("vmin", "vmax"), np.percentile(finite, (lo, hi)), strict=False))


def flag_names(value):
    return [name for name, bit in PIXEL_FLAGS.__members__.items() if bit and int(value) & int(bit)]


def flag_counts(dq):
    """Number of pixels carrying each flag."""
    return {
        name: int(np.count_nonzero(dq & int(bit)))
        for name, bit in PIXEL_FLAGS.__members__.items()
        if bit
    }


def bad_aperture_chance(dq, radius=3):
    """Share of positions where a circle of this radius (centred on a pixel) holds a DO_NOT_USE
    pixel: the DO_NOT_USE mask grown by a disk of that radius."""
    r = int(np.ceil(radius))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    return float(binary_dilation((dq & DO_NOT_USE) > 0, np.hypot(xx, yy) <= radius).mean())


def psf_photometry(epsf, fit_size, grouper=None):
    """photutils PSF photometry with the sky from the 12-20 px ring. photutils 3 renamed
    `localbkg_estimator` to `local_bkg_estimator`; use whichever this version has. A `grouper`
    fits sources closer than its separation together, as one model."""
    params = inspect.signature(PSFPhotometry).parameters
    key = "local_bkg_estimator" if "local_bkg_estimator" in params else "localbkg_estimator"
    return PSFPhotometry(
        epsf,
        fit_shape=(fit_size, fit_size),
        aperture_radius=3,
        grouper=grouper,
        **{key: LocalBackground(*BACKGROUND, bkg_estimator=MMMBackground())},
    )


def _available_cpus():
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        try:
            return len(affinity(0))
        except OSError:
            pass
    return getattr(os, "process_cpu_count", lambda: None)() or os.cpu_count() or 1


def _physical_memory():
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and size > 0:
            return pages * size
    except (AttributeError, OSError, ValueError):
        pass
    if sys.platform == "darwin":
        try:
            return int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], timeout=2))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return None


def _kernel_path(value):
    """Decode octal escapes in mountinfo paths."""
    return Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), value))


def _cgroup_dirs(proc=Path("/proc/self")):
    """Yield controller, version and ancestor paths for the process's Linux cgroups."""
    try:
        membership = (proc / "cgroup").read_text().splitlines()
        mounts = (proc / "mountinfo").read_text().splitlines()
    except OSError:
        return
    groups = {}
    for line in membership:
        _, controllers, name = line.split(":", 2)
        groups.update({controller: Path(name) for controller in controllers.split(",")})
    for line in mounts:
        location, _, filesystem = line.partition(" - ")
        kind, _, options = filesystem.split()
        if kind not in ("cgroup", "cgroup2"):
            continue
        _, _, _, root, mount, *_ = location.split()
        root, mount = _kernel_path(root), _kernel_path(mount)
        v2 = kind == "cgroup2"
        for controller in ("cpu", "memory"):
            group = groups.get("" if v2 else controller)
            if group is None or (not v2 and controller not in options.split(",")):
                continue
            if group.is_relative_to(root):
                relative = group.relative_to(root)
            elif group == Path("/"):
                # In a private cgroup namespace the mounted subtree can appear as process root.
                relative = Path(".")
            else:
                continue
            path = mount / relative
            if ".." in relative.parts:
                path = mount
            yield controller, v2, path
            for parent in path.parents:
                if not parent.is_relative_to(mount):
                    break
                yield controller, v2, parent


def _kernel_value(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _cgroup_limits(proc=Path("/proc/self")):
    """Return the strictest whole-worker CPU quota and hard memory limit, if present."""
    cpus, memory = [], []
    for controller, v2, path in _cgroup_dirs(proc):
        try:
            if controller == "memory":
                limit = int(_kernel_value(path / ("memory.max" if v2 else "memory.limit_in_bytes")))
                if 0 <= limit < 2**60:  # v1 represents unlimited with a very large integer
                    memory.append(limit)
            else:
                if v2:
                    quota, period = map(int, _kernel_value(path / "cpu.max").split())
                else:
                    quota = int(_kernel_value(path / "cpu.cfs_quota_us"))
                    period = int(_kernel_value(path / "cpu.cfs_period_us"))
                if quota > 0 and period > 0:
                    cpus.append(quota // period)
        except ValueError:  # missing files and unlimited v2 values
            continue
    return min(cpus, default=None), min(memory, default=None)


def worker_count():
    """Recheck CPU and RAM limits at each pool creation, with at least one worker."""
    cpus, memory = _available_cpus(), _physical_memory()
    if sys.platform.startswith("linux"):
        quota, memory_limit = _cgroup_limits()
        if quota is not None:
            cpus = min(cpus, quota)
        if memory is not None and memory_limit is not None:
            memory = min(memory, memory_limit)
    memory_slots = 1 if memory is None else memory // MEMORY_PER_WORKER
    # Keep the faint-star notebook's documented cap when the module is in use.
    faint = sys.modules.get("faint_stars")
    cap = getattr(faint, "WORKERS", 8)
    return max(1, min(8, WORKERS, cap, cpus, memory_slots))


@contextmanager
def process_pool(*, initializer=None, initargs=()):
    """Spawn ordered CPU workers with one numerical thread per process."""
    workers = worker_count()
    print(f"Using {workers} worker process{'es' if workers != 1 else ''}.", flush=True)
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    before = {k: os.environ.get(k) for k in keys}
    os.environ.update(dict.fromkeys(keys, "1"))
    try:
        with mp.get_context("spawn").Pool(
            workers, initializer=initializer, initargs=initargs
        ) as pool:
            yield pool
    finally:
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------- 1.1 observations and archive
LEVEL_NOTES = {
    "cal.asdf": "calibrated detector image: count rate, uncertainty and quality flags for every "
    "pixel",
    "wcs.asdf": "the mapping between detector pixels and sky coordinates, alone",
    "preview.png": "quick-look picture",
    "thumb.png": "small quick-look picture",
    "coadd.asdf": "one visit resampled onto a fixed sky grid (skycell), from every detector "
    "that overlaps it",
    "asn.json": "list of the detector images that went into the coadd",
    "cat.parquet": "source catalog: positions, catalog PSF and aperture fluxes, flags",
    "segm.asdf": "segmentation map: which pixels belong to which catalog source",
}


def archive_tour(fs, n=EXAMPLE):
    """List every public file made from one exposure, level by level."""
    rows = []
    for level in ("L1", "L2", "L3", "L4"):
        if not fs.exists(f"{ROOT}/1018/{level}"):
            rows.append(
                dict(
                    level=level,
                    file="(not in the public bucket)",
                    MB=np.nan,
                    contents="raw up-the-ramp reads",
                )
            )
            continue
        exposure = Path(SERIES.format(level=level, n=n)).name
        visit = Path(VISIT.format(level=level, n=n)).name
        for path in sorted(
            fs.glob(f"{ROOT}/1018/{level}/{exposure}_*") + fs.glob(f"{ROOT}/1018/{level}/{visit}_*")
        ):
            suffix = Path(path).name.split("_")[-1]
            rows.append(
                dict(
                    level=level,
                    file=Path(path).name,
                    MB=round(fs.size(path) / 1e6, 2),
                    contents=LEVEL_NOTES.get(suffix, ""),
                )
            )
    table = pd.DataFrame(rows)
    detectors = fs.glob(SERIES.format(level="L2", n=n).replace("wfi13", "wfi*") + "_cal.asdf")
    series = fs.glob(f"{ROOT}/1018/L2/r0101801003001001*_0001_wfi13_f146_cal.asdf")
    print(
        f"Exposure {n} was taken by all {len(detectors)} WFI detectors at once; each has its "
        "own L2 and L4 files. "
        f"The table lists detector WFI13 only. The series has {len(series)} WFI13 exposures."
    )
    with pd.option_context("display.max_colwidth", 95, "display.width", 220):
        print(table.to_string(index=False))
    return table


# ---------------------------------------------------------------- 1.2–1.3 one exposure
def read_pattern(fs, n=EXAMPLE):
    """Draw how the 66 s exposure was read out, from the file's own metadata."""
    with open_asdf(fs, SERIES.format(level="L2", n=n) + "_cal.asdf") as cal:
        exposure = {
            k: cal["meta"]["exposure"][k]
            for k in (
                "ma_table_name",
                "nresultants",
                "frame_time",
                "exposure_time",
                "read_pattern",
                "start_time",
                "end_time",
            )
        }
    pattern, frame = (
        [list(map(int, group)) for group in exposure["read_pattern"]],
        float(exposure["frame_time"]),
    )
    fig, ax = plt.subplots(figsize=(10, 2.2), layout="constrained")
    last = max(max(g) for g in pattern)
    ax.scatter(
        np.arange(1, last + 1) * frame,
        np.zeros(last),
        s=30,
        c="0.85",
        label="read, not sent to the ground",
    )
    for k, group in enumerate(pattern):
        t = np.array(group) * frame
        ax.scatter(
            t,
            np.zeros(len(t)),
            s=60,
            c=f"C{k}",
            label=f"resultant {k + 1}: mean of {len(group)} read(s)",
        )
    ax.set(
        yticks=[],
        xlabel="time since the detector reset (s)",
        ylim=(-1, 1),
        title=f"Read pattern {exposure['ma_table_name']}: one read every {frame:.2f} s",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.15), fontsize=9)
    save(fig, "2_read_pattern")
    mid = (Time(exposure["start_time"]).mjd + Time(exposure["end_time"]).mjd) / 2
    print(
        f"Exposure time {float(exposure['exposure_time']):.1f} s; start {exposure['start_time']}, "
        f"end {exposure['end_time']} (UTC); mid-time MJD {mid:.6f}."
    )
    return exposure


def one_exposure(fs, n=EXAMPLE):
    """Load the calibrated image of exposure n and show the detector, the white dwarf and the
    pixel errors."""
    path = SERIES.format(level="L2", n=n)
    with open_asdf(fs, path + "_cal.asdf") as cal:
        x, y = (float(v) for v in cal["meta"]["wcs"].world_to_pixel_values(WD.ra.deg, WD.dec.deg))
        data = np.asarray(cal["data"], dtype=np.float32)
        err = np.asarray(cal["err"], dtype=np.float32)
        dq = np.asarray(cal["dq"])
        var_poisson = np.asarray(cal["var_poisson"], dtype=np.float32)
        units = str(getattr(cal["data"], "unit", "DN/s"))
        photometry = {k: float(v) for k, v in dict(cal["meta"]["photometry"]).items()}
    x0, y0 = int(round(x)) - HALF, int(round(y)) - HALF
    box = np.s_[y0 : y0 + 2 * HALF + 1, x0 : x0 + 2 * HALF + 1]
    ex = dict(
        n=n,
        x=x - x0,
        y=y - y0,
        x0=x0,
        y0=y0,
        sci=data[box].copy(),
        err=err[box].copy(),
        dq=dq[box].copy(),
        var_poisson=var_poisson[box].copy(),
        # whole-detector summaries, kept as plain numbers so the full arrays can be freed. L2
        # images are already trimmed of the 4-pixel reference border (4096 -> 4088 pixels).
        detector_pixels=dq.size,
        detector_flags=flag_counts(dq),
        detector_bad_aperture=bad_aperture_chance(dq),
    )

    binned = quiet_nanmedian(
        data[: 4088 // 8 * 8, : 4088 // 8 * 8].reshape(511, 8, 511, 8), axis=(1, 3)
    )
    fig, ax = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    ax[0].imshow(binned, cmap="gray", **stretch(binned, 5, 99))
    ax[0].add_patch(plt.Rectangle((x0 / 8, y0 / 8), 365 / 8, 365 / 8, fill=False, ec="C1", lw=1.5))
    ax[0].set(
        title="Detector WFI13, 4088 × 4088 pixels (7.5′ across)", xlabel="x / 8", ylabel="y / 8"
    )
    ax[1].imshow(np.log10(np.clip(ex["sci"], 1, None)), cmap="magma")
    ax[1].plot(ex["x"], ex["y"], "o", ms=18, mfc="none", mec="C0", mew=1.5)
    ax[1].set(
        title="40″ around the white dwarf (orange box), log scale",
        xlabel="x (pixels)",
        ylabel="y (pixels)",
    )
    zoom = np.s_[HALF - 12 : HALF + 13, HALF - 12 : HALF + 13]
    im = ax[2].imshow(
        ex["err"][zoom], cmap="viridis", extent=(HALF - 12.5, HALF + 12.5, HALF - 12.5, HALF + 12.5)
    )
    ax[2].set(title="Uncertainty of each pixel, 2.7″ zoom", xlabel="x (pixels)")
    fig.colorbar(im, ax=ax[2], label=units)
    save(fig, "2_exposure")

    clean = ex["dq"] == 0
    sky = sky_level(ex["sci"][clean])
    sky_err = np.nanmedian(ex["err"][clean])
    poisson_share = np.nanmedian(ex["var_poisson"][clean] / ex["err"][clean].astype(float) ** 2)
    print(
        f"Units: {units} (detector counts per second; the step that converts to MJy/sr was not "
        "applied)."
    )
    print(
        f"To convert: 1 DN/s = {photometry['conversion_megajanskys']:.4f} MJy/sr; one pixel covers "
        f"{photometry['pixel_area']:.3e} sr."
    )
    print(f"Sky: {sky:.2f} DN/s per pixel, i.e. {sky * 66.4:.0f} DN collected in the exposure.")
    print(
        f"A sky pixel's uncertainty is {sky_err:.3f} DN/s; photon noise makes "
        f"{100 * poisson_share:.0f} % of its variance, "
        "read noise the rest."
    )
    return ex


def flag_maps(ex):
    """Count the quality flags in the stamp and map the two that matter most near the white
    dwarf."""
    dq = ex["dq"]
    stamp, detector = flag_counts(dq), ex["detector_flags"]
    table = pd.DataFrame(
        [
            (
                name,
                int(PIXEL_FLAGS[name]),
                n,
                100 * n / dq.size,
                100 * detector[name] / ex["detector_pixels"],
            )
            for name, n in stamp.items()
            if n > 0 or detector[name] > 0
        ],
        columns=["flag", "bit value", "pixels in the 40″ stamp", "% of stamp", "% of detector"],
    )
    print(
        f"The stamp has {dq.shape[0]} × {dq.shape[1]} = {dq.size:,} pixels; the whole detector "
        f"{ex['detector_pixels']:,}."
    )
    print(table.round(3).to_string(index=False))
    print(
        "Chance that a 3-pixel-radius aperture placed at random holds a DO_NOT_USE pixel: "
        f"{100 * bad_aperture_chance(dq):.1f} % in the stamp, "
        f"{100 * ex['detector_bad_aperture']:.1f} % on the whole detector."
    )
    zoom = np.s_[HALF - 10 : HALF + 11, HALF - 10 : HALF + 11]
    q = dq[zoom]
    code = np.where(q & DO_NOT_USE, 2, np.where(q & SATURATED, 1, 0))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    ext = (HALF - 10.5, HALF + 10.5, HALF - 10.5, HALF + 10.5)
    ax[0].imshow(np.log10(np.clip(ex["sci"][zoom], 1, None)), cmap="magma", extent=ext)
    ax[0].set(title="White dwarf, 2.3″ zoom (log scale)", xlabel="x (pixels)", ylabel="y (pixels)")
    ax[1].imshow(
        code, cmap=ListedColormap(["0.92", "#4c8ccf", "#c0392b"]), vmin=0, vmax=2, extent=ext
    )
    ax[1].set(title="Quality flags of the same pixels", xlabel="x (pixels)")
    ax[1].legend(
        handles=[
            Line2D([], [], marker="s", ls="", ms=10, c=c, label=lab)
            for c, lab in (
                ("0.92", "no flag"),
                ("#4c8ccf", "SATURATED, still measured"),
                ("#c0392b", "DO_NOT_USE"),
            )
        ],
        loc="upper right",
        fontsize=9,
    )
    save(fig, "2_flags")
    print(
        f"In the 21 × 21 zoom: {int(((q & SATURATED) > 0).sum())} saturated pixels, "
        f"{int(((q & DO_NOT_USE) > 0).sum())} marked DO_NOT_USE."
    )
    return table


# Kinds of flagged pixel, in order of priority: a pixel takes the first kind it matches.
# The first five are DO_NOT_USE (permanent detector defects), the last three are not.
BAD_PIXEL_KINDS = (
    ("dead", "DEAD", "black"),
    ("hot or warm", "HOT|WARM", "#d62728"),
    ("telegraph", "TELEGRAPH", "#ff7f0e"),
    ("low QE or no linearity correction", "LOW_QE|NO_LIN_CORR", "#9467bd"),
    ("other bad pixel", "", "#8c564b"),
    ("saturated, still measured", "SATURATED", "#1f77b4"),
    ("cosmic-ray jump (JUMP_DET)", "JUMP_DET", "#17becf"),
    ("flagged but still used\n(mostly bad, warm or hot,\nnot DO_NOT_USE)", "", "#bcbd22"),
)


def bad_pixel_kinds(dq):
    """Kind of each pixel: index into BAD_PIXEL_KINDS, or -1 for a pixel with no flag."""
    kind = np.full(dq.shape, -1)
    dnu = (dq & DO_NOT_USE) > 0
    for k, (_, names, _) in enumerate(BAD_PIXEL_KINDS):
        group = dnu if k < 5 else ~dnu & (dq > 0)
        if names:  # "other bad pixel" and the last kind take whatever is left in their group
            group = group & ((dq & sum(int(PIXEL_FLAGS[n]) for n in names.split("|"))) > 0)
        kind[(kind < 0) & group] = k
    return kind


def bad_pixel_census(ex, radius=10):
    """List the DO_NOT_USE pixels near the white dwarf with every flag each one carries, and map
    every flagged pixel of the stamp by kind."""
    yy, xx = np.nonzero(ex["dq"] & DO_NOT_USE)
    d = np.hypot(xx - ex["x"], yy - ex["y"])
    near = d <= radius
    table = pd.DataFrame(
        {
            "x": xx[near],
            "y": yy[near],
            "distance (px)": d[near].round(1),
            "flags": [" + ".join(flag_names(v)) for v in ex["dq"][yy[near], xx[near]]],
        }
    ).sort_values("distance (px)")
    print(
        f"{len(table)} DO_NOT_USE pixels within {radius} pixels of the white dwarf in exposure "
        f"{ex['n']}, grouped by the flags they carry:"
    )
    print(table.groupby("flags").size().rename("pixels").to_string())

    kind = bad_pixel_kinds(ex["dq"])
    colors = [c for _, _, c in BAD_PIXEL_KINDS]
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.8), layout="constrained")
    ax[0].imshow(np.log10(np.clip(ex["sci"], 1, None)), cmap="gray_r", vmin=0, vmax=3, alpha=0.35)
    handles = []
    for k, (label, _, color) in enumerate(BAD_PIXEL_KINDS):
        yy, xx = np.nonzero(kind == k)
        ax[0].scatter(xx, yy, s=4 if k < 5 else 2, color=color, marker="s", lw=0)
        handles.append(
            Line2D([], [], marker="s", ls="", ms=8, c=color, label=f"{label}: {len(xx)}")
        )
    ax[0].plot(ex["x"], ex["y"], "o", ms=18, mfc="none", mec="k", mew=1.2)
    ax[0].set(
        title="Flagged pixels in the 40″ stamp (white dwarf circled)",
        xlabel="x (pixels)",
        ylabel="y (pixels)",
        xlim=(-0.5, 364.5),
        ylim=(-0.5, 364.5),
    )
    h = 20
    cx, cy = int(round(ex["x"])), int(round(ex["y"]))
    ax[1].imshow(
        kind[cy - h : cy + h + 1, cx - h : cx + h + 1],
        cmap=ListedColormap(["0.93", *colors]),
        vmin=-1.5,
        vmax=len(colors) - 0.5,
        extent=(cx - h - 0.5, cx + h + 0.5, cy - h - 0.5, cy + h + 0.5),
    )
    for r, style in ((4, "-"), (BACKGROUND[0], "--"), (BACKGROUND[1], "--")):
        ax[1].add_patch(plt.Circle((ex["x"], ex["y"]), r, fill=False, ec="k", ls=style, lw=1.2))
    ax[1].set(
        title="41 × 41 pixels around the white dwarf:\n4-px aperture and 12-20 px sky ring",
        xlabel="x (pixels)",
    )
    fig.legend(
        handles=[
            Line2D([], [], marker="s", ls="", ms=8, c="0.93", mec="0.6", label="no flag"),
            *handles,
        ],
        title="Pixels in the stamp\n(the first five kinds\nare DO_NOT_USE)",
        loc="outside right upper",
        fontsize=9,
    )
    save(fig, "2_bad_pixel_types")
    return table


# ---------------------------------------------------------------- 1.4–1.6 catalogs and coadds
def detector_catalog(fs, ex):
    """Open the catalog Roman made from this one exposure and overlay it on the image."""
    path = SERIES.format(level="L4", n=ex["n"]) + "_cat.parquet"
    with fs.open(path, "rb") as handle:
        pf = pq.ParquetFile(handle)
        meta = pf.schema_arrow.metadata
        names = pf.schema_arrow.names
        cat = pf.read(columns=CATALOG_COLUMNS).to_pandas()
    radii = np.array(
        meta[b"source_catalog.aperture_radii.circle_pix"].decode().strip("[]").split(), dtype=float
    )
    ee = np.array(meta[b"source_catalog.ee_fractions"].decode().strip("[]").split(), dtype=float)
    print(f"{len(cat):,} sources on the whole detector; {len(names)} columns per source.")
    print(
        "Apertures: radius 0.1, 0.2, 0.4, 0.8, 1.6″ = "
        + ", ".join(f"{r:.2f}" for r in radii)
        + " pixels, holding "
        + ", ".join(f"{100 * e:.0f}" for e in ee)
        + " % of a star's light."
    )
    near = cat[
        (cat.x_psf - ex["x0"]).between(0, 364) & (cat.y_psf - ex["y0"]).between(0, 364)
    ].copy()
    near["mag"] = ab_mag(near.psf_flux)
    sep = SkyCoord(cat.ra_psf.values, cat.dec_psf.values, unit="deg").separation(WD).arcsec
    wd = cat.iloc[int(np.nanargmin(sep))]
    print(
        f"\nThe white dwarf's row, {np.nanmin(sep):.3f}″ from its Gaia position: catalog PSF flux "
        f"{wd.psf_flux:,.0f} nJy "
        f"(F146 = {ab_mag(wd.psf_flux):.2f} AB), 0.4″ aperture flux {wd.aper04_flux:,.0f} nJy."
    )
    print(
        f"  image_flags {int(wd.image_flags)} = {flag_names(wd.image_flags)} (flags of the "
        "pixels under the source)"
    )
    print(f"  psf_flags {int(wd.psf_flags)}, is_extended {bool(wd.is_extended)}")
    fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
    ax.imshow(np.log10(np.clip(ex["sci"], 1, None)), cmap="gray", vmin=0, vmax=2.5)
    good = near[(near.psf_flags == 0) & (near.image_flags == 0) & (near.mag < 22)]
    flagged = near[((near.psf_flags != 0) | (near.image_flags != 0)) & (near.mag < 22)]
    ax.scatter(
        good.x_psf - ex["x0"],
        good.y_psf - ex["y0"],
        s=40,
        fc="none",
        ec="C2",
        label="catalog star, no flags",
    )
    ax.scatter(
        flagged.x_psf - ex["x0"],
        flagged.y_psf - ex["y0"],
        s=40,
        fc="none",
        ec="C1",
        label="catalog star with a pixel or fit flag",
    )
    ax.plot(
        wd.x_psf - ex["x0"],
        wd.y_psf - ex["y0"],
        "o",
        ms=22,
        mfc="none",
        mec="C0",
        mew=2,
        label="the white dwarf",
    )
    ax.set(
        title="Exposure catalog, F146 < 22, on the 40″ stamp",
        xlabel="x (pixels)",
        ylabel="y (pixels)",
    )
    ax.legend(loc="upper right", fontsize=9)
    save(fig, "3_catalog")
    return cat


def _coadd_cut(tree, size_arcsec=40):
    wcs = tree["meta"]["wcs"]
    step = float(tree["meta"]["wcsinfo"]["pixel_scale"]) * 3600
    x, y = (float(v) for v in wcs.world_to_pixel_values(WD.ra.deg, WD.dec.deg))
    h = int(round(size_arcsec / step / 2))
    x0, y0 = int(round(x)) - h, int(round(y)) - h
    box = np.s_[y0 : y0 + 2 * h + 1, x0 : x0 + 2 * h + 1]
    return box, np.array([x - x0, y - y0]), wcs, np.array([x0, y0]), step


def coadd_view(fs, n=EXAMPLE):
    """Show the visit coadd around the white dwarf, its weight map, and what the skycell
    catalog lists there."""
    with fs.open(VISIT.format(level="L3", n=n) + "_asn.json", "rb") as handle:
        asn = json.load(handle)
    members = [m["expname"] for p in asn["products"] for m in p["members"]]
    print(
        f"Coadd of visit {n} on skycell {asn['target']}, built from {len(members)} detector images:"
    )
    for m in members:
        print("   ", m)
    with open_asdf(fs, VISIT.format(level="L3", n=n) + "_coadd.asdf") as coadd:
        box, pos, wcs, origin, step = _coadd_cut(coadd)
        image, weight = np.array(coadd["data"][box]), np.array(coadd["weight"][box])
        units = str(getattr(coadd["data"], "unit", ""))
    with fs.open(VISIT.format(level="L4", n=n) + "_cat.parquet", "rb") as handle:
        sky = pq.read_table(handle, columns=["ra_psf", "dec_psf", "psf_flux"]).to_pandas().dropna()
    sep = SkyCoord(sky.ra_psf.values, sky.dec_psf.values, unit="deg").separation(WD).arcsec
    k = int(np.argmin(sep))
    print(
        f"Coadd pixels are {step:.3f}″ ({PIXEL / step:.0f} per detector pixel side); units "
        f"{units or 'not stated'}."
    )
    print(
        f"Skycell catalog: {len(sky):,} sources. The nearest to the white dwarf is "
        f"{sep[k]:.1f}″ away "
        f"(F146 {ab_mag(sky.psf_flux.values[k]):.1f}): the white dwarf itself is not listed."
    )
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.6), layout="constrained")
    ax[0].imshow(np.arcsinh(image / np.nanpercentile(image, 99) * 5), cmap="gray")
    ax[0].plot(*pos, "o", ms=24, mfc="none", mec="C0", mew=1.5)
    ax[0].set(
        title="Visit coadd, 40″, white dwarf circled", xlabel=f"x ({step:.3f}″ pixels)", ylabel="y"
    )
    h = int(2.5 / step)
    z = np.s_[int(pos[1]) - h : int(pos[1]) + h + 1, int(pos[0]) - h : int(pos[0]) + h + 1]
    im = ax[1].imshow(weight[z], cmap="viridis", extent=(-2.5, 2.5, -2.5, 2.5))
    ax[1].set(title="Coadd weight, 5″ around the white dwarf", xlabel="arcsec", ylabel="arcsec")
    fig.colorbar(im, ax=ax[1], label="weight (inverse variance)")
    save(fig, "3_coadd_weight")
    print(
        f"Weight at the white dwarf's core: {np.nanmin(weight[z]):.1f}; median over the 40″: "
        f"{np.nanmedian(weight):.0f}."
    )


def color_image(fs, bands=(("f184", "006035"), ("f106", "003035"), ("f062", "002035"))):
    """Color picture of the field from three program 1006 coadds (9-10 November): red, green and
    blue in that order, given as (filter, visit). The white dwarf is circled."""
    cuts = {}
    for band, visit in bands:
        path = f"{ROOT}/1006/L3/r01006_p_v01001001{visit}_082m68x30y41_{band}_coadd.asdf"
        with open_asdf(fs, path) as coadd:
            box, pos, wcs, origin, step = _coadd_cut(coadd)
            cuts[band] = (np.array(coadd["data"][box]), wcs, origin, pos)
    first = bands[0][0]
    grid, wcs_r, origin_r, pos = cuts[first]
    yy, xx = np.indices(grid.shape, dtype=float)
    ra, dec = wcs_r.pixel_to_world_values(xx + origin_r[0], yy + origin_r[1])
    channels = []
    for band, _ in bands:
        image, wcs, origin, _ = cuts[band]
        if band != first:  # resample onto the first filter's pixel grid
            bx, by = np.asarray(wcs.world_to_pixel_values(ra, dec)) - origin[:, None, None]
            image = map_coordinates(image, [by, bx], order=1, cval=np.nan)
        scaled = np.nan_to_num(np.clip(image / np.nanpercentile(image, 99.5), 0, 1))
        channels.append(np.arcsinh(10 * scaled) / np.arcsinh(10))
    fig, ax = plt.subplots(figsize=(6.5, 6.5), layout="constrained")
    ax.imshow(np.clip(np.stack(channels, axis=-1), 0, 1))
    ax.plot(*pos, "o", ms=26, mfc="none", mec="w", mew=1.2)
    names = [b.upper() for b, _ in bands]
    ax.set(
        title=f"{names[2]} (blue), {names[1]} (green), {names[0]} (red); white dwarf circled",
        xlabel=f"x ({step:.3f}″ pixels)",
        ylabel="y",
    )
    save(fig, "3_three_color")


# -------------------------------------------------------------- 2.2 light curves from the catalogs
def _one_catalog(fs, n):
    path = SERIES.format(level="L4", n=n) + "_cat.parquet"
    with fs.open(path, "rb", block_size=4 * 1024**2) as handle:
        pf = pq.ParquetFile(handle)
        meta = pf.schema_arrow.metadata
        cat = pf.read(columns=CATALOG_COLUMNS).to_pandas()
    d = np.hypot((cat.ra_psf - WD.ra.deg) * np.cos(WD.dec.radian), cat.dec_psf - WD.dec.deg) * 3600
    wd = cat.iloc[int(np.nanargmin(d))]
    keep = cat[np.hypot(cat.x_psf - wd.x_psf, cat.y_psf - wd.y_psf) < 200].copy()
    keep["stem"] = Path(path).name.removesuffix("_cat.parquet")
    keep["start_time"] = meta[b"roman.meta.exposure.start_time"].decode()
    keep["end_time"] = meta[b"roman.meta.exposure.end_time"].decode()
    return keep


def read_catalogs(fs, n_exposures=N_SERIES, cache=CACHE / "catalog_rows.parquet"):
    """Read the exposure catalogs: only the columns needed, only sources within 200 px of the
    white dwarf."""
    if Path(cache).exists():
        rows = pd.read_parquet(cache)
        if rows.stem.nunique() >= n_exposures:
            print(f"Using {cache}: {rows.stem.nunique()} exposures.")
            return rows[rows.stem.isin(sorted(rows.stem.unique())[:n_exposures])]
    with ThreadPoolExecutor(8) as pool:
        rows = pd.concat(
            list(pool.map(lambda n: _one_catalog(fs, n), range(1, n_exposures + 1))),
            ignore_index=True,
        )
    rows.to_parquet(cache)
    print(
        f"Read {n_exposures} catalogs; kept {len(rows):,} rows near the white dwarf; saved to "
        f"{cache}."
    )
    return rows


def catalog_light_curves(rows):
    """Choose stars near the white dwarf and line up their catalog measurements exposure by
    exposure."""
    stems = sorted(rows.stem.unique())
    first = rows.groupby("stem")[["start_time", "end_time"]].first().loc[stems]
    mjd = (Time(list(first.start_time)).mjd + Time(list(first.end_time)).mjd) / 2
    ref = rows[rows.stem == stems[len(stems) // 2]].dropna(subset=["ra_psf", "dec_psf"])
    d_wd = SkyCoord(ref.ra_psf.values, ref.dec_psf.values, unit="deg").separation(WD).arcsec
    wd_row = ref.iloc[int(np.argmin(d_wd))]
    r = np.hypot(ref.x_psf - wd_row.x_psf, ref.y_psf - wd_row.y_psf)
    mag = ab_mag(ref.psf_flux)
    stars = ref[
        (r < STAR_RADIUS)
        & (r > 0)
        & mag.between(18, 22.5)
        & (ref.psf_flags == 0)
        & (ref.image_flags == 0)
        & ~ref.is_extended.astype(bool)
    ]
    stars = pd.concat([wd_row.to_frame().T, stars], ignore_index=True)
    stars["mag"] = ab_mag(stars.psf_flux.astype(float))
    stars["nn_distance"] = stars.nn_distance.astype(float)
    stars["is_wd"] = np.arange(len(stars)) == 0
    target = SkyCoord(
        stars.ra_psf.astype(float).values, stars.dec_psf.astype(float).values, unit="deg"
    )
    cols = [
        "psf_flux",
        "psf_flux_err",
        "aper02_flux",
        "aper02_flux_err",
        "aper04_flux",
        "aper04_flux_err",
        "aper08_flux",
        "aper08_flux_err",
        "x_psf",
        "y_psf",
        "image_flags",
        "psf_flags",
    ]
    lc = {c: np.full((len(stems), len(stars)), np.nan) for c in cols}
    for i, stem in enumerate(stems):
        t = rows[rows.stem == stem].dropna(subset=["ra_psf", "dec_psf"])
        idx, sep, _ = target.match_to_catalog_sky(
            SkyCoord(t.ra_psf.values, t.dec_psf.values, unit="deg")
        )
        ok = sep.arcsec < 0.1
        for c in cols:
            lc[c][i, ok] = t[c].values[idx[ok]].astype(float)
    lc.update(stems=stems, mjd=mjd, hours=(mjd - mjd[0]) * 24, stars=stars.reset_index(drop=True))
    found = np.isfinite(lc["psf_flux"]).mean(axis=0)
    print(
        f"{len(stars) - 1} stars of F146 18-22.5 within {STAR_RADIUS * PIXEL:.0f}″ of the white "
        "dwarf, plus the "
        f"white dwarf; each is found in a median {100 * np.median(found):.0f} % of the "
        f"{len(stems)} catalogs."
    )
    return lc


def catalog_white_dwarf_preview(lc):
    """Plot the two catalog light curves for star 0 on the same time and brightness scales."""
    curves = (
        ("psf_flux", CATALOG_PSF_LABEL),
        ("aper04_flux", "Roman catalog 0.4″ aperture flux"),
    )
    hours = lc["hours"]
    fig, axes = plt.subplots(
        2, 1, figsize=(10, 5.5), sharex=True, sharey=True, layout="constrained"
    )
    for ax, (key, label) in zip(axes, curves, strict=True):
        flux = lc[key][:, 0]
        finite = np.isfinite(hours) & np.isfinite(flux)
        values = flux[finite]
        if values.size:
            relative = 100 * (values / np.median(values) - 1)
            ax.plot(hours[finite], relative, ".", c="C0", ms=4)
        ax.axhline(0, c="0.6", lw=0.8)
        ax.set_title(label, loc="left")
    axes[-1].set_xlabel("Hours since the first exposure on 17 November 2026")
    fig.supylabel("Change from each median (%)")
    fig.suptitle("White dwarf light curves from the single-exposure catalogs")
    save(fig, "2_catalog_white_dwarf_preview")


# ---------------------------------------------------------------- 2.3–2.5 light curves from images
def _stamp(fs, n, x_det, y_det, part):
    """Cut one exposure's box and save it to its own small file. np.array copies the box, so
    the full 4088 × 4088 arrays (about 200 MB per exposure) are freed once the file closes."""
    x0, y0 = int(round(x_det)) - HALF, int(round(y_det)) - HALF
    box = np.s_[y0 : y0 + 2 * HALF + 1, x0 : x0 + 2 * HALF + 1]
    with open_asdf(fs, SERIES.format(level="L2", n=n) + "_cal.asdf") as cal:
        sci = np.array(cal["data"][box], dtype=np.float32)
        err = np.array(cal["err"][box], dtype=np.float32)
        dq = np.array(cal["dq"][box])
    np.savez(part, sci=sci, err=err, dq=dq, x0=x0, y0=y0)


def cut_stamps(fs, lc, cache=CACHE / "stamps.npz", threads=4):
    """Keep a 40″ box around the white dwarf from every calibrated image.

    Each exposure is saved to cache/stamps/ as soon as it is cut, so an interrupted run
    resumes where it stopped. When all are done they are combined into one file.
    """
    if Path(cache).exists():
        s = dict(np.load(cache))
        if len(s["sci"]) >= len(lc["stems"]):
            print(f"Using {cache}: {len(s['sci'])} stamps.")
            return {k: v[: len(lc["stems"])] for k, v in s.items()}
    parts = Path(cache).with_suffix("")
    parts.mkdir(parents=True, exist_ok=True)
    todo = [
        (int(stem.split("_")[0][-3:]), x, y, parts / f"{stem}.npz")
        for stem, x, y in zip(lc["stems"], lc["x_psf"][:, 0], lc["y_psf"][:, 0], strict=True)
    ]
    todo = [t for t in todo if not t[3].exists()]
    print(f"{len(lc['stems']) - len(todo)} stamps already cut; cutting {len(todo)}.")
    with ThreadPoolExecutor(threads) as pool:
        for k, _ in enumerate(pool.map(lambda a: _stamp(fs, *a), todo)):
            if (k + 1) % 20 == 0:
                print(f"  {k + 1} of {len(todo)}", flush=True)
    files = [dict(np.load(parts / f"{stem}.npz")) for stem in lc["stems"]]
    s = {k: np.array([f[k] for f in files]) for k in ("sci", "err", "dq", "x0", "y0")}
    np.savez(cache, **s)
    for stem in lc["stems"]:
        (parts / f"{stem}.npz").unlink()
    parts.rmdir()
    print(
        f"Cut {len(files)} stamps of 365 × 365 pixels; saved to {cache} "
        f"({Path(cache).stat().st_size / 1e6:.0f} MB)."
    )
    return s


def star_positions(lc, stamps):
    """Each star's position in each stamp: its catalog position when found, else its usual
    offset from the white dwarf."""
    x = lc["x_psf"] - stamps["x0"][:, None]
    y = lc["y_psf"] - stamps["y0"][:, None]
    dx = np.nanmedian(x - x[:, :1], axis=0)
    dy = np.nanmedian(y - y[:, :1], axis=0)
    x = np.where(np.isfinite(x), x, x[:, :1] + dx)
    y = np.where(np.isfinite(y), y, y[:, :1] + dy)
    return np.stack([x, y], axis=-1)


def bad_pixels(stamps):
    """Pixels with no value or marked DO_NOT_USE. Pixels flagged only SATURATED are kept:
    Roman measured them from the reads taken before they filled."""
    return (
        ~np.isfinite(stamps["sci"])
        | ~np.isfinite(stamps["err"])
        | ((stamps["dq"] & DO_NOT_USE) > 0)
    )


def aperture_light_curves(stamps, pos, radii=RADII, bad=None):
    """Sum the light inside circles; sky from a 12-20 px ring. A circle touching a bad pixel
    gives NaN."""
    bad = bad_pixels(stamps) if bad is None else bad
    n, s = pos.shape[:2]
    flux = np.full((len(radii), n, s), np.nan)
    err = flux.copy()
    for i in range(n):
        image = np.where(bad[i], np.nan, stamps["sci"][i])
        sky = np.array(
            [
                sky_level(
                    CircularAnnulus(p, *BACKGROUND).to_mask(method="center").get_values(image)
                )
                for p in pos[i]
            ]
        )
        clean = np.where(bad[i], 0, stamps["sci"][i])
        noise = np.where(bad[i], 0, stamps["err"][i])
        for k, r in enumerate(radii):
            ap = CircularAperture(pos[i], r)
            t = aperture_photometry(clean, ap, error=noise)
            hit = np.array(aperture_photometry(bad[i].astype(float), ap)["aperture_sum"]) > 0
            flux[k, i] = np.where(hit, np.nan, np.array(t["aperture_sum"]) - sky * ap.area)
            err[k, i] = np.where(hit, np.nan, np.array(t["aperture_sum_err"]))
    if s > 1:  # star 0 is the white dwarf; the rest are the comparison stars
        print("Comparison-star measurements lost because the aperture touches a DO_NOT_USE pixel:")
        for k, r in enumerate(radii):
            print(f"   r = {r:g} px: {100 * np.isnan(flux[k, :, 1:]).mean():.1f} %")
    return flux, err


def sky_background(stamps, pos, lc):
    """Compare local and stamp-wide sky estimates and illustrate how the sky is measured."""
    comparison = 1 + np.argmin(np.abs(lc["stars"].mag.to_numpy()[1:] - 20))
    stars = [0, comparison]
    names = ["White dwarf ring", f"F146 = {lc['stars'].mag.iloc[comparison]:.2f} star ring"]
    methods = ("Mean", "Clipped median", "Most common value")
    bad = bad_pixels(stamps)
    mid = len(bad) // 2
    mode = MMMBackground()
    stamp_sky = []
    ring_sky = []
    for i, sci in enumerate(stamps["sci"]):
        image = np.where(bad[i], np.nan, sci)
        stamp_sky.append(sky_level(image))
        estimates = []
        for centre in pos[i, stars]:
            pixels = CircularAnnulus(centre, *BACKGROUND).to_mask(method="center").get_values(image)
            pixels = pixels[np.isfinite(pixels)]
            estimates.append([pixels.mean(), sky_level(pixels), mode(pixels)])
        ring_sky.append(estimates)

    ring_sky = np.array(ring_sky)
    stamp_sky = np.array(stamp_sky)
    levels = np.column_stack((ring_sky.reshape(len(bad), -1), stamp_sky))
    summary = [
        f"{median:.2f} ({scatter:.2f})"
        for median, scatter in zip(
            np.median(levels, axis=0), robust_scatter(levels, axis=0), strict=True
        )
    ]
    table = pd.DataFrame(
        [summary[:3], summary[3:6], ["–", summary[6], "–"]],
        index=[*names, "Whole stamp"],
        columns=methods,
    )
    print("Sky level (DN/s per pixel), median over exposures (robust scatter)")
    print(table.to_string())
    for star, name in zip(stars, ("white dwarf", names[1].removesuffix(" ring")), strict=True):
        aperture_flux, _ = aperture_light_curves(
            stamps, pos[:, star : star + 1], radii=(3.0,), bad=bad
        )
        percent = 100 * 0.1 * np.pi * 3**2 / np.nanmedian(aperture_flux)
        print(f"0.1 DN/s per pixel of sky error in a 3-px aperture, {name}   {percent:.2f}%")

    image = np.where(bad[mid], np.nan, stamps["sci"][mid])
    centre = pos[mid, 0]
    x, y = np.round(centre).astype(int)
    pixels = CircularAnnulus(centre, *BACKGROUND).to_mask(method="center").get_values(image)
    pixels = pixels[np.isfinite(pixels)]
    fig, ax = plt.subplots(
        1,
        3,
        figsize=(16, 4.3),
        layout="constrained",
        width_ratios=(1.15, 1.1, 1.45),
        gridspec_kw={"wspace": 0.11},
    )
    cutout = image[y - 30 : y + 31, x - 30 : x + 31]
    masked_color = "#c75b99"
    sky_cmap = plt.get_cmap("gray").with_extremes(bad=masked_color)
    shown = ax[0].imshow(
        cutout,
        extent=(-30.5, 30.5, -30.5, 30.5),
        cmap=sky_cmap,
        vmin=1.5,
        vmax=8,
        interpolation="nearest",
    )
    offset = centre - [x, y]
    ax[0].add_patch(Circle(offset, 3, fill=False, ec="C0", label="3-px aperture"))
    for radius in BACKGROUND:
        ax[0].add_patch(Circle(offset, radius, fill=False, ec="C1", ls="--"))
    ax[0].legend(
        handles=[
            ax[0].patches[0],
            Line2D([], [], color="C1", ls="--", label="12–20 px sky ring"),
            Patch(facecolor=masked_color, label="Masked pixel"),
        ],
        loc="upper right",
        fontsize=9,
    )
    ax[0].set(title="White dwarf in the middle exposure", xlabel="x (px)", ylabel="y (px)")
    fig.colorbar(
        shown,
        ax=ax[0],
        label="Count rate (DN/s per pixel)",
        shrink=0.8,
        extend="both",
        ticks=(2, 4, 6, 8),
    )

    low, high = np.percentile(pixels, (0, 98))
    ax[1].hist(pixels, bins=np.linspace(low, high, 50), color="0.8")
    for value, method, color, style in zip(
        ring_sky[mid, 0], methods, ("C3", "C0", "C2"), ("-", "--", "-."), strict=True
    ):
        ax[1].axvline(value, color=color, ls=style, label=f"{method} ({value:.2f})")
    ax[1].set(
        title="White dwarf's ring in that exposure",
        xlabel="Count rate (DN/s per pixel)",
        ylabel="Pixel count",
    )
    ax[1].legend(fontsize=9, title="Brightest 2% off scale", title_fontsize=9)

    hours = lc["hours"]
    ax[2].plot(hours, ring_sky[:, 0, 1], color="C0", label=names[0])
    ax[2].plot(hours, ring_sky[:, 1, 1], color="C2", label=names[1])
    ax[2].plot(hours, stamp_sky, color="0.35", ls="--", label="Whole stamp")
    ax[2].set(
        title="Sky from the clipped median",
        xlabel="Hours since first exposure",
        ylabel="Count rate (DN/s per pixel)",
    )
    ax[2].legend(loc="center right", fontsize=9)
    save(fig, "4_sky_background")
    return table


class PSFStarImage(NamedTuple):
    exposure: int
    star: int
    cutout: EPSFStar
    raw: np.ndarray
    neighbors: int
    sky: float


def psf_candidates(rows, lc):
    """Bright isolated stars, and the subset with little catalog neighbor light."""
    stars = lc["stars"]
    candidates = np.flatnonzero(
        ~stars.is_wd & stars.mag.between(18, 20.5) & (stars.nn_distance > ISOLATED)
    )
    ref = rows[rows.stem == lc["stems"][len(lc["stems"]) // 2]]
    centers = stars.loc[candidates, ["x_psf", "y_psf"]].to_numpy(float)
    dx = centers[:, None, 0] - ref.x_psf.to_numpy(float)
    dy = centers[:, None, 1] - ref.y_psf.to_numpy(float)
    distance = np.hypot(dx, dy)
    flux = ref.psf_flux.to_numpy(float)
    neighbors = (distance > 0) & (distance <= 10.6) & np.isfinite(flux) & (flux > 0)
    target_flux = stars.psf_flux.iloc[candidates].to_numpy(float)
    ratio = np.where(neighbors, flux, 0).sum(axis=1) / target_flux
    return candidates, candidates[ratio < 0.5], ratio


def _clean_psf_star(image, error, bad, center, catalog, phot, model, background):
    """Fit the star and catalog neighbors; keep only the star's light in its cutout."""
    if not np.isfinite(center).all():
        return None
    x, y = center
    try:
        cut, _ = overlap_slices(image.shape, (15, 15), (y, x), mode="strict")
    except (NoOverlapError, PartialOverlapError):
        return None
    if bad[cut].any():
        return None

    # The crop includes the entire 12–20 px sky annulus when the stamp permits.
    region, _ = overlap_slices(image.shape, (41, 41), (y, x))
    offset = np.array([region[1].start, region[0].start])
    xy = center - offset
    raw = image[region]
    mask = bad[region]
    distance = np.linalg.norm(catalog - center, axis=1)
    neighbors = catalog[(distance > 0) & (distance <= 12)] - offset
    cleaned = raw.copy()
    if len(neighbors):
        sources = np.vstack((xy, neighbors))
        # Fit against one provisional sky so overlapping fit boxes do not subtract it twice.
        sky = background(raw, *xy, mask=mask)
        params = QTable(
            {"x": sources[:, 0], "y": sources[:, 1], "local_bkg": np.zeros(len(sources))}
        )
        result = phot(raw - sky, error=error[region], mask=mask, init_params=params)
        yy, xx = np.indices(raw.shape)
        for fit in result[result["id"] != 1]:
            x_fit, y_fit, flux = (fit[key] for key in ("x_fit", "y_fit", "flux_fit"))
            if np.isfinite([x_fit, y_fit, flux]).all():
                model.x_0, model.y_0, model.flux = x_fit, y_fit, flux
                cleaned -= model(xx, yy)
    sky = background(cleaned, *xy, mask=mask)
    local, _ = overlap_slices(raw.shape, (15, 15), (xy[1], xy[0]), mode="strict")
    cut_center = xy - np.array([local[1].start, local[0].start])
    cutout = EPSFStar(cleaned[local] - sky, cutout_center=cut_center)
    return cutout, image[cut], len(neighbors), sky


def prepare_psf_stars(rows, stamps, lc, pos, roman):
    """Prepare each star image once so grid and exposure-split fits share the same inputs."""
    candidates, keep, ratio = psf_candidates(rows, lc)
    print(f"PSF stars: {len(keep)} of {len(candidates)} candidates pass the neighbor light cut.")
    if len(keep) < 12:
        raise ValueError(f"Only {len(keep)} PSF stars pass the neighbor light cut. Need 12.")
    bad = bad_pixels(stamps)
    catalogs = rows.dropna(subset=["x_psf", "y_psf"]).groupby("stem", sort=False)
    model = roman.copy()
    # A 25 px separation puts every source within 12 px of the target in a single joint fit.
    phot = psf_photometry(roman, 5, SourceGrouper(25))
    background = LocalBackground(*BACKGROUND, bkg_estimator=MMMBackground())
    images = []
    for i, stem in enumerate(lc["stems"]):
        xy = catalogs.get_group(stem)[["x_psf", "y_psf"]].to_numpy(float)
        xy = xy - [stamps["x0"][i], stamps["y0"][i]]
        for star in keep:
            cleaned = _clean_psf_star(
                stamps["sci"][i], stamps["err"][i], bad[i], pos[i, star], xy, phot, model,
                background,
            )
            if cleaned is not None:
                images.append(PSFStarImage(i, star, *cleaned))
    return candidates, keep, ratio, images


def fit_epsf(images, oversampling):
    """Return the ePSF and fitted star cutouts on the requested detector subpixel grid."""
    # Photutils 3.1 applies an additional smoothing step to the final wings by default.
    kwargs = {}
    if "wing_smoothing" in inspect.signature(EPSFBuilder).parameters:
        kwargs["wing_smoothing"] = False
    builder = EPSFBuilder(
        oversampling=oversampling, smoothing_kernel=None, maxiters=15, progress_bar=False, **kwargs
    )
    # Photutils 3.1 and 2.3 both support unpacking the model and fitted stars.
    epsf, fitted = builder.build_epsf(EPSFStars([image.cutout for image in images]))
    return epsf, fitted


def build_psf(rows, stamps, lc, pos, roman, oversampling=3, *, diagnostics=False):
    """Build the empirical LMC PSF on a grid with `oversampling` steps per detector pixel.

    With `diagnostics`, also plot the training cutouts and compare even and odd exposures.
    """
    candidates, keep, _, images = prepare_psf_stars(rows, stamps, lc, pos, roman)
    epsf, fitted = fit_epsf(images, oversampling)
    good = {id(star) for star in fitted.all_good_stars}
    used_stars = {
        image.star for image, star in zip(images, fitted.all_stars, strict=True) if id(star) in good
    }
    print(
        f"Empirical PSF: {len(good)} of {len(images)} clean images used, "
        f"from {len(used_stars)} of {len(keep)} eligible stars."
    )
    plot_epsf(epsf, oversampling)
    if diagnostics:
        mid = len(pos) // 2
        plot_psf_diagnostics(stamps["sci"][mid], pos[mid], candidates, keep, images, fitted, epsf)
        psf_repeatability(images, oversampling)
    return epsf


def plot_epsf(epsf, oversampling):
    profile = epsf.data[epsf.data.shape[0] // 2]
    c = len(profile) // 2
    half = epsf.data.shape[0] / oversampling / 2
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    ax[0].imshow(
        np.log10(np.clip(epsf.data / epsf.data.max(), 1e-4, None)),
        cmap="magma",
        extent=(-half, half, -half, half),
    )
    ax[0].set(title="Empirical PSF (log scale)", xlabel="detector pixels", ylabel="detector pixels")
    ax[1].plot((np.arange(len(profile)) - c) / oversampling, profile / profile.max(), "k.-")
    ax[1].axvspan(-0.5, 0.5, color="0.88", label="one detector pixel")
    ax[1].axhline(0.5, color="0.6", lw=0.8, ls="--")
    ax[1].set(
        title="Cut through the empirical PSF",
        xlabel="detector pixels",
        ylabel="relative brightness",
        xlim=(-4, 4),
    )
    ax[1].legend(loc="upper right")
    save(fig, "5_psf")


def psf_repeatability(images, oversampling):
    """Compare the PSFs from even- and odd-numbered exposures."""
    results = {}
    for name, parity in (("Even", 1), ("Odd", 0)):  # exposure indices start at zero
        subset = [image for image in images if image.exposure % 2 == parity]
        model, fitted = fit_epsf(subset, oversampling)
        results[name] = {"Star images used": len(fitted.all_good_stars), **psf_numbers(model)}
    results = pd.DataFrame(results)
    print(results.round(3).to_string())
    return results


def plot_psf_diagnostics(field, xy, candidates, keep, images, fitted, epsf):
    """Show the star selection, a deblending example, phase coverage and mean residual."""
    fig = plt.figure(figsize=(13, 9), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1, 1.35])
    left_axes = left.subplot_mosaic([["field"], ["phase"]])
    right_axes = right.subplot_mosaic([["before", "after"], ["residual", "residual"]])
    axes = left_axes | right_axes
    pairs = list(zip(images, fitted.all_stars, strict=True))
    good = {id(star) for star in fitted.all_good_stars}
    pairs = [(image, star) for image, star in pairs if id(star) in good]
    used = np.unique([image.star for image, _ in pairs])
    field = np.arcsinh(field)
    ax = axes["field"]
    ax.imshow(field, cmap="gray", **stretch(field))
    for subset, marker, color, label in (
        (used, "o", "#63e6e2", "Used"),
        (np.setdiff1d(candidates, keep), "x", "#ffaf62", "Neighbor light cut"),
        (np.setdiff1d(keep, used), "s", "#e891d9", "No usable images"),
    ):
        color_arg = (
            {"color": color} if marker == "x" else {"facecolors": "none", "edgecolors": color}
        )
        ax.scatter(*xy[subset].T, s=50, marker=marker, label=label, **color_arg)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncols=3, fontsize=8)
    ax.set(title="A · PSF stars in the 40″ cutout", xlabel="Stamp x (px)", ylabel="Stamp y (px)")

    yy, xx = np.indices(pairs[0][1].shape)

    def example_score(image):
        cleaned = image.cutout.data
        cx, cy = image.cutout.cutout_center
        off_center = np.hypot(xx - cx, yy - cy) >= 3
        removed = (image.raw - image.sky - cleaned)[off_center]
        pixel = np.argmax(removed)
        peak = cleaned.max()
        # Prefer a visible, moderate neighbor whose peak is well removed.
        return abs(removed[pixel] / peak - 0.20) + abs(cleaned[off_center][pixel] / peak)

    example = min(
        (image for image, _ in pairs if image.neighbors), key=example_score, default=pairs[0][0]
    )
    clean = example.cutout.data + example.sky
    print(f"Deblending example: exposure {example.exposure + 1}, catalog comparison row "
          f"{example.star}.")
    norm = AsinhNorm(
        linear_width=1, vmin=min(example.raw.min(), clean.min()), vmax=example.raw.max()
    )
    for key, data, title in (
        ("before", example.raw, "B · Before subtraction"),
        ("after", clean, "After subtracting neighbors"),
    ):
        ax = axes[key]
        im = ax.imshow(data, cmap="magma", norm=norm)
        ax.set(title=title, xlabel="Cutout x (px)")
    axes["before"].set_ylabel("Cutout y (px)")
    right.colorbar(im, ax=[axes["before"], axes["after"]], label="Count rate (DN/s)", shrink=0.65)

    ax = axes["phase"]
    phase = np.asarray([star.cutout_center for _, star in pairs]) % 1
    ax.scatter(*phase.T, s=5, alpha=0.28, linewidths=0, color="C0")
    ax.set(
        title=f"C · Subpixel centers ({len(phase):,} star images)",
        xlabel="Fractional x (px)", ylabel="Fractional y (px)", xlim=(0, 1), ylim=(0, 1),
        aspect="equal",
    )

    # Average the residuals in cells on the model grid, centered on the fitted positions.
    over = int(epsf.oversampling[0])
    n = epsf.data.shape[0] // 2
    edges = (np.arange(-n, n + 2) - 0.5) / over
    total = np.zeros(epsf.data.shape)
    count = np.zeros_like(total)
    for _, star in pairs:
        cx, cy = star.cutout_center
        coordinates = ((yy - cy).ravel(), (xx - cx).ravel())
        residual = 100 * star.compute_residual_image(epsf) / (star.flux * epsf.data.max())
        total += np.histogram2d(*coordinates, bins=edges, weights=residual.ravel())[0]
        count += np.histogram2d(*coordinates, bins=edges)[0]
    average = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)
    lim = np.nanmax(np.abs(average))
    ax = axes["residual"]
    im = ax.imshow(
        average, cmap="RdBu_r", vmin=-lim, vmax=lim, extent=(edges[0], edges[-1]) * 2,
    )
    ax.set(
        title="D · Mean residual after the PSF fit", xlabel="Offset x (px)", ylabel="Offset y (px)"
    )
    right.colorbar(im, ax=ax, label="Residual (% of fitted peak)", shrink=0.8, panchor=False)
    save(fig, "5_psf_diagnostics")


_PSF_PHOTOMETRY = None


def _init_psf_photometry(epsf, fit_size, grouper):
    global _PSF_PHOTOMETRY
    _PSF_PHOTOMETRY = psf_photometry(epsf, fit_size, grouper)


def _fit_psf_exposure(phot, exposure):
    image, error, mask, xy = exposure
    result = phot(image, mask=mask, error=error, init_params=QTable({"x": xy[:, 0], "y": xy[:, 1]}))
    return np.column_stack((result["flux_fit"], result["flux_err"]))


def _fit_psf_worker(exposure):
    return _fit_psf_exposure(_PSF_PHOTOMETRY, exposure)


def psf_light_curves(stamps, pos, epsf, bad=None, fit_size=5, grouper=None, *, parallel=True):
    """Fit flux and position in each exposure, with error weights and bad pixels skipped."""
    bad = bad_pixels(stamps) if bad is None else bad
    exposures = zip(stamps["sci"], stamps["err"], bad, pos, strict=True)
    if parallel and len(pos) > 1 and worker_count() > 1:
        with process_pool(
            initializer=_init_psf_photometry, initargs=(epsf, fit_size, grouper)
        ) as pool:
            out = list(pool.imap(_fit_psf_worker, exposures))
    else:
        phot = psf_photometry(epsf, fit_size, grouper)
        out = [_fit_psf_exposure(phot, exposure) for exposure in exposures]
    result = np.asarray(out).reshape(*pos.shape[:2], 2)
    return result[..., 0], result[..., 1]


# ------------------------------------------------- 2.5 Roman's own PSF model
CRDS = "https://roman-crds.stsci.edu/unchecked_get/references/roman/"


def roman_psf(fs, stamps, pos, half=12, verbose=True, detector=13):
    """The PSF model Roman's pipeline used for the catalog PSF fluxes of these images.

    Its name is in the L2 file (meta.ref_file.epsf); the file is public on Roman's calibration
    reference server (CRDS) and is downloaded once to cache/. It holds a grid of models across
    the detector. We take the one nearest the supplied position, at the pipeline's default focus and
    spectral type, and keep the central 2 × `half` + 1 pixels (the file normalises its models
    within 12 px).
    """
    stem = SERIES.format(level="L2", n=EXAMPLE).replace("_wfi13_", f"_wfi{detector:02d}_")
    with open_asdf(fs, stem + "_cal.asdf") as cal:
        name = str(cal["meta"]["ref_file"]["epsf"]).removeprefix("crds://")
    path = CACHE / name
    if not path.exists():
        urllib.request.urlretrieve(CRDS + name, path)
    with asdf.open(path, memmap=False) as f:
        meta, cube = f["roman"]["meta"], np.array(f["roman"]["psf"])
        instrument = dict(meta["instrument"])
        over = int(meta["oversample"])
        grid_x, grid_y = np.array(meta["pixel_x"]), np.array(meta["pixel_y"])
        types, focus = list(meta["spectral_type"]), list(meta["defocus"])
        jitter = [float(meta[k]) for k in ("jitter_major", "jitter_minor")]
        about = str(meta["description"]).split(". ")[0]
    x_det = np.median(pos[:, 0, 0] + stamps["x0"])
    y_det = np.median(pos[:, 0, 1] + stamps["y0"])
    k = int(np.argmin(np.hypot(grid_x - x_det, grid_y - y_det)))
    spectral = 1 if len(types) > 1 else 0  # romancal's default: G2V when there are several
    same = all(np.array_equal(cube[0, 0, k], cube[0, j, k]) for j in range(len(types)))
    c, h = cube.shape[-1] // 2, half * over
    model = ImagePSF(cube[0, spectral, k, c - h : c + h + 1, c - h : c + h + 1], oversampling=over)
    if not verbose:
        return model
    print(f"{name}: {about}.")
    print(
        f"Detector {instrument['detector']}, filter {instrument['optical_element']}; "
        f"model grid {over} times finer than the pixels; array (focus, spectral type, "
        f"position, y, x) = {cube.shape}."
    )
    print(
        f"{len(grid_x)} positions on the detector, x = {sorted(set(grid_x))}, "
        f"y = {sorted(set(grid_y))}. Spectral types {types}; focus offsets {focus}."
    )
    print(
        f"Pointing jitter built into the model: {jitter[0]:.1f} × {jitter[1]:.1f} mas, "
        f"against a PSF about 120 mas wide."
    )
    print(
        f"{'White dwarf' if detector == 13 else 'Target'} at detector "
        f"({x_det:.0f}, {y_det:.0f}); nearest grid point "
        f"({grid_x[k]:g}, {grid_y[k]:g}), {np.hypot(grid_x[k] - x_det, grid_y[k] - y_det):.0f} "
        f"px away. Using focus {focus[0]} and spectral type {types[spectral]}, the pipeline's "
        "default" + (" (all three spectral types hold the same image)." if same else ".")
    )
    return model


def psf_on_grid(model, step=0.5, half=7.5):
    """Model on a square grid of spacing `step` pixels out to `half` px, centred on its light
    within 2 px and scaled to unit sum within `half` px. Both models are effective PSFs (already
    integrated over a pixel), so they can be compared value by value."""
    m = model.copy()
    m.flux = 1.0
    c = np.arange(-half, half + step / 2, step)
    xx, yy = np.meshgrid(c, c)
    x0 = y0 = 0.0
    for _ in range(5):
        m.x_0, m.y_0 = x0, y0
        image = m(xx, yy)
        w = np.where(np.hypot(xx, yy) <= 2, image, 0)
        x0 -= (w * xx).sum() / w.sum()
        y0 -= (w * yy).sum() / w.sum()
    m.x_0, m.y_0 = x0, y0
    image = m(xx, yy)
    r = np.hypot(xx, yy)
    return c, image / image[r <= half].sum(), r


def psf_numbers(model):
    """Width at half maximum along x and y, light inside 1.5-6 px, and elongation from second
    moments inside 3 px, on a grid 10 times finer than the pixels."""
    c, image, r = psf_on_grid(model, step=0.1)
    xx, yy = np.meshgrid(c, c)
    mid = len(c) // 2
    out = {}
    finer = np.linspace(c[0], c[-1], 20 * len(c))
    for axis, cut in (("x", image[mid]), ("y", image[:, mid])):
        level = np.interp(finer, c, cut / cut.max())
        out[f"FWHM along {axis} (px)"] = np.ptp(finer[level >= 0.5])
    for radius in (1.5, 2, 3, 4, 6):
        out[f"light within {radius:g} px (%)"] = 100 * image[r <= radius].sum()
    w = np.where(r <= 3, np.clip(image, 0, None), 0)
    mxx, myy = (w * xx**2).sum() / w.sum(), (w * yy**2).sum() / w.sum()
    mxy = (w * xx * yy).sum() / w.sum()
    big, small = np.linalg.eigvalsh([[mxx, mxy], [mxy, myy]])[::-1]
    out["elongation (long ÷ short axis)"] = np.sqrt(big / small)
    out["long axis (deg from +x)"] = np.degrees(0.5 * np.arctan2(2 * mxy, mxx - myy)) % 180
    return out


def compare_psfs(epsf, roman):
    """Our empirical PSF against Roman's model, on the same grid, centre and normalisation."""
    c, ours, r = psf_on_grid(epsf)
    _, theirs, _ = psf_on_grid(roman)
    empirical_name, roman_name = "Our empirical PSF", "Roman's PSF model"
    ext = (c[0] - 0.25, c[-1] + 0.25, c[0] - 0.25, c[-1] + 0.25)
    top = np.log10(max(ours.max(), theirs.max()))
    fig, ax = plt.subplot_mosaic(
        [["ours", "roman", "diff"], ["cut", "cut", "ee"]],
        figsize=(15, 9.5),
        layout="constrained",
        height_ratios=(1, 0.8),
    )
    for key, image, title in (
        ("ours", ours, empirical_name),
        ("roman", theirs, roman_name),
    ):
        im = ax[key].imshow(
            np.log10(np.clip(image, 1e-9, None)), cmap="magma", vmin=top - 4, vmax=top, extent=ext
        )
        ax[key].set(title=f"{title} (log scale)", xlabel="x (pixels)", ylabel="y (pixels)")
    fig.colorbar(
        im, ax=[ax["ours"], ax["roman"]], label="log10 share of the light per cell", shrink=0.8
    )
    diff = 100 * (ours - theirs) / theirs.max()
    lim = np.abs(diff).max()
    im = ax["diff"].imshow(diff, cmap="RdBu_r", vmin=-lim, vmax=lim, extent=ext)
    ax["diff"].set(title="Empirical PSF − Roman's PSF model", xlabel="x (pixels)")
    fig.colorbar(im, ax=ax["diff"], label="% of Roman's peak", shrink=0.8)
    mid = len(c) // 2
    for image, color, name in ((ours, "k", empirical_name), (theirs, "C0", roman_name)):
        ax["cut"].plot(c, image[mid], "-", c=color, label=f"{name}, along x")
        ax["cut"].plot(c, image[:, mid], "--", c=color, label=f"{name}, along y")
    ax["cut"].set(
        yscale="log",
        ylim=(10 ** (top - 4.5), 10 ** (top + 0.3)),
        xlim=(c[0], c[-1]),
        xlabel="distance from the centre (pixels)",
        ylabel="share of the light per cell",
        title="Cuts through the centre",
    )
    ax["cut"].legend(loc="upper right", fontsize=9)
    radii = np.arange(0.5, 7.51, 0.25)
    fine = {
        name: psf_on_grid(model, step=0.1)
        for name, model in ((empirical_name, epsf), (roman_name, roman))
    }
    for (name, (_, image, rr)), color in zip(fine.items(), ("k", "C0"), strict=True):
        ax["ee"].plot(radii, [100 * image[rr <= x].sum() for x in radii], c=color, label=name)
    ax["ee"].set(
        xlabel="radius (pixels)",
        ylabel="light inside the radius (%)",
        title="Encircled light (100 % at 7.5 px)",
        ylim=(0, 102),
    )
    ax["ee"].legend(loc="lower right")
    fig.text(
        0.01,
        -0.01,
        "Grid twice as fine as the pixels (one cell = 0.5 × 0.5 px); each model centred on its "
        "light within 2 px and scaled to unit sum within 7.5 px.",
        fontsize=9,
    )
    save(fig, "5_psf_compare")
    table = pd.DataFrame({empirical_name: psf_numbers(epsf), roman_name: psf_numbers(roman)})
    print(table.round(2).to_string())
    return table


def psf_model_test(lc, stamps, pos, ours, epsf, roman, bins=(18, 19, 20, 21, 22, 22.5)):
    """Repeat the PSF photometry of section 2.5 with Roman's model. Use a 5 × 5 fit box for
    comparison stars and the 9 × 9 fit box of section 2.8 for the white dwarf."""
    flux, err = psf_light_curves(stamps, pos, roman)
    table = precision_table(lc, {EMPIRICAL_PSF_LABEL: ours, ROMAN_MODEL_PSF_LABEL: (flux, err)})
    rows = {}
    for a, b in zip(bins[:-1], bins[1:], strict=True):
        sel = table.mag.between(a, b)
        rows[f"{a}-{b}"] = {
            "stars": int(sel.sum()),
            f"{EMPIRICAL_PSF_LABEL} (%)": 100 * np.nanmedian(table[EMPIRICAL_PSF_LABEL][sel]),
            f"{ROMAN_MODEL_PSF_LABEL} (%)": 100 * np.nanmedian(table[ROMAN_MODEL_PSF_LABEL][sel]),
            "predicted (%)": 100 * np.nanmedian(table[f"{EMPIRICAL_PSF_LABEL} predicted"][sel]),
        }
    print("Median scatter per 66 s exposure, comparison stars, by F146 magnitude:")
    print(pd.DataFrame.from_dict(rows, orient="index").round(2).to_string())
    better = np.mean(table[ROMAN_MODEL_PSF_LABEL] < table[EMPIRICAL_PSF_LABEL])
    print(f"Stars where our fit with Roman's PSF model gives lower scatter: {100 * better:.0f} %.")
    print("\nThe white dwarf, 9 × 9 fit box, DO_NOT_USE pixels skipped:")
    for name, model in ((EMPIRICAL_PSF_LABEL, epsf), (ROMAN_MODEL_PSF_LABEL, roman)):
        f = psf_light_curves(stamps, pos[:, :1], model, fit_size=9)[0][:, 0]
        rel = 100 * (f / np.nanmedian(f) - 1)
        print(
            f"   {name}: scatter {robust_scatter(rel):.2f} %, lowest point "
            f"{np.nanmin(rel):+.1f} %, highest {np.nanmax(rel):+.1f} %"
        )
    return flux, err


# ------------------------------------------------- 2.6 comparing photometric precision
def precision_table(lc, methods):
    """Robust scatter of every star's normalised light curve for each method, with the noise
    the errors predict."""
    stars = lc["stars"]
    rows = []
    for s in np.where(~stars.is_wd)[0]:
        row = dict(mag=stars.mag[s])
        for name, (flux, err) in methods.items():
            f = flux[:, s]
            if np.isfinite(f).sum() < 0.5 * len(f):
                continue
            row[name] = robust_scatter(f / np.nanmedian(f))
            row[name + " predicted"] = np.nanmedian(err[:, s] / f)
        rows.append(row)
    return pd.DataFrame(rows)


def precision_plot(table, show, title, name, bins=(18, 19, 20, 21, 22, 22.5)):
    """Left: median scatter per magnitude bin for the chosen methods; dotted line: noise predicted
    by the error array. Right: for each method, the median over stars of measured scatter divided
    by that method's own predicted scatter."""
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4), layout="constrained", width_ratios=(1.2, 1))
    centers = 0.5 * (np.array(bins[1:]) + np.array(bins[:-1]))
    in_bin = [table.mag.between(a, b) for a, b in zip(bins[:-1], bins[1:], strict=True)]
    summary, ratios = {}, {}
    for k, m in enumerate(show):
        ax[0].scatter(table.mag, 100 * table[m], s=8, color=f"C{k}", alpha=0.25)
        med = [np.nanmedian(table[m][b]) for b in in_bin]
        ax[0].plot(centers, 100 * np.array(med), "o-", color=f"C{k}", lw=2, label=m)
        summary[m] = med
        ratio = table[m] / table[m + " predicted"]
        ratios[m] = [np.nanmedian(ratio[b]) for b in in_bin]
        ax[1].plot(centers, ratios[m], "o-", color=f"C{k}", lw=2)
    pred = [np.nanmedian(table[show[0] + " predicted"][b]) for b in in_bin]
    ax[0].plot(
        centers,
        100 * np.array(pred),
        "k:",
        lw=2,
        label=f"predicted from the error array ({show[0]})",
    )
    ax[0].set(
        yscale="log",
        ylim=(0.15, 15),
        xlabel="F146 (AB mag)",
        ylabel="scatter per 66 s exposure (%)",
        title=title,
    )
    ax[0].legend(loc="upper left", fontsize=9)
    ax[1].axhline(1, color="k", ls=":", lw=2)
    ax[1].set(
        ylim=(0, max(4.0, 1.1 * np.nanmax(list(ratios.values())))),
        xlabel="F146 (AB mag)",
        ylabel="measured ÷ predicted scatter",
        title="How far each method sits above its own prediction",
    )
    save(fig, name)
    index = [f"{a}-{b}" for a, b in zip(bins[:-1], bins[1:], strict=True)]
    out = pd.DataFrame(summary, index=index).T * 100
    out.loc["predicted"] = 100 * np.array(pred)
    print("Median scatter per exposure (%), by F146 magnitude:")
    print(out.round(2).to_string())
    print("\nMedian of measured ÷ predicted scatter (each method against its own error array):")
    print(pd.DataFrame(ratios, index=index).T.round(2).to_string())
    return out


def ensemble_check(lc, flux):
    """Divide each star by the median of the other stars, exposure by exposure. Does the
    scatter drop?"""
    stars = lc["stars"]
    comps = np.where(~stars.is_wd & stars.mag.between(18.5, 21))[0]
    rel = flux / np.nanmedian(flux, axis=0)
    before, after = [], []
    for s in comps:
        others = np.nanmedian(rel[:, comps[comps != s]], axis=1)
        before.append(robust_scatter(rel[:, s]))
        after.append(robust_scatter(rel[:, s] / others))
    common = np.nanmedian(rel[:, comps], axis=1)
    print(
        f"Change shared by all {len(comps)} stars of F146 18.5-21, exposure to exposure: "
        f"{100 * robust_scatter(common):.2f} %."
    )
    print(
        f"Median scatter of those stars: {100 * np.median(before):.2f} % alone, "
        f"{100 * np.median(after):.2f} % after dividing by the other stars."
    )


def example_light_curves(lc, methods, mag=19.5):
    """One isolated star's light curve from each method."""
    stars = lc["stars"]
    cand = stars[~stars.is_wd & (stars.nn_distance > ISOLATED)]
    s = int((cand.mag - mag).abs().idxmin())
    fig, ax = plt.subplots(
        len(methods),
        1,
        figsize=(10, 1.9 * len(methods)),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for a, (name, (flux, _)) in zip(ax, methods.items(), strict=False):
        f = 100 * (flux[:, s] / np.nanmedian(flux[:, s]) - 1)
        a.plot(lc["hours"], f, ".", ms=4, c="k")
        a.axhline(0, c="0.6", lw=0.8)
        a.text(
            0.01,
            0.82,
            f"{name}: scatter {robust_scatter(f):.2f} %",
            transform=a.transAxes,
            fontsize=10,
            bbox=dict(fc="w", ec="0.7"),
        )
    ax[0].set(
        ylim=(-5, 5), title=f"One star, F146 = {stars.mag[s]:.2f}, {len(lc['hours'])} exposures"
    )
    ax[-1].set_xlabel("hours since the first exposure, 17 November 2026")
    fig.supylabel("brightness − median (%)")
    save(fig, "6_example_star")


# ---------------------------------------------------------------- 2.7 understanding the noise
def median_image(stamps):
    """Median of all stamps, pixel by pixel, with bad pixels left out. The stamps follow the
    white dwarf to the nearest pixel, so this is a deep image of the static field. A pixel that
    is bad in every exposure stays NaN."""
    return quiet_nanmedian(np.where(bad_pixels(stamps), np.nan, stamps["sci"]), axis=0)


def aperture_budget(stamps, pos, lc, epsf, mag=20.0, half=20):
    """Split the light inside each aperture, ours and Roman's catalog apertures, into the star's
    own light, sky, and everything else, on the median image. Done for the white dwarf and for
    the isolated star closest to F146 = `mag`.

    The star's own light is the ePSF of section 2.5, placed and scaled by a PSF fit to the median
    image. Sky is the ring's level times the aperture's area. Everything else (neighbours,
    spikes, and the star's own light beyond the model's edge) is what remains.
    """
    image = median_image(stamps)
    never = np.isnan(image)  # DO_NOT_USE in every exposure
    stars = lc["stars"]
    cand = stars[~stars.is_wd & (stars.nn_distance > ISOLATED)]
    s = int((cand.mag - mag).abs().idxmin())
    targets = {
        f"White dwarf, F146 = {stars.mag[0]:.2f}": 0,
        f"Isolated star, F146 = {stars.mag[s]:.2f}": s,
    }
    apertures = [(f"{r:g} px", r) for r in RADII] + [
        (f"{a}″\n({r:.2f} px)", r) for a, r in zip((0.2, 0.4, 0.8), ROMAN_RADII, strict=True)
    ]
    phot = psf_photometry(epsf, 5)
    yy, xx = np.indices(image.shape)
    fig, ax = plt.subplots(2, 2, figsize=(14, 11), layout="constrained", width_ratios=(1, 1.45))
    tables, always_bad = {}, {}
    for row, (label, k) in enumerate(targets.items()):
        start = np.median(pos[:, k], axis=0)
        fit = phot(image, mask=never, init_params=QTable({"x": [start[0]], "y": [start[1]]}))
        x, y, flux = (float(fit[c][0]) for c in ("x_fit", "y_fit", "flux_fit"))
        model = epsf.copy()
        model.x_0, model.y_0, model.flux = x, y, flux
        star = model(xx, yy)
        sky = sky_level(
            CircularAnnulus((x, y), *BACKGROUND).to_mask(method="center").get_values(image)
        )
        other = np.where(never, 0.0, image - sky - star)
        rows = []
        for name, r in apertures:
            ap = CircularAperture((x, y), r)
            rows.append(
                {
                    "aperture": name.replace("\n", " "),
                    "star (DN/s)": float(aperture_photometry(star, ap)["aperture_sum"][0]),
                    "sky (DN/s)": sky * ap.area,
                    "other (DN/s)": float(aperture_photometry(other, ap)["aperture_sum"][0]),
                }
            )
        t = pd.DataFrame(rows).set_index("aperture")
        t["star's light caught (%)"] = 100 * t["star (DN/s)"] / star.sum()
        t["star's share of the aperture (%)"] = 100 * t["star (DN/s)"] / t.iloc[:, :3].sum(axis=1)
        tables[label] = t

        cx, cy = int(round(x)), int(round(y))
        zoom = np.s_[cy - half : cy + half + 1, cx - half : cx + half + 1]
        a = ax[row, 0]
        a.imshow(
            np.log10(np.clip(image[zoom] - sky, 0.1, None)),
            cmap="magma",
            vmin=-1,
            vmax=np.log10(np.nanmax(image[zoom]) - sky),
            extent=(cx - half - 0.5, cx + half + 0.5, cy - half - 0.5, cy + half + 0.5),
        )
        for r in RADII:
            a.add_patch(plt.Circle((x, y), r, fill=False, ec="w", lw=1))
        for r in ROMAN_RADII:
            a.add_patch(plt.Circle((x, y), r, fill=False, ec="#4fc3f7", lw=1.4, ls="--"))
        for r in BACKGROUND:
            a.add_patch(plt.Circle((x, y), r, fill=False, ec="#7cfc00", lw=1.2, ls=":"))
        ny, nx = np.nonzero(never[zoom])
        always_bad[label] = len(nx)
        a.plot(nx + cx - half, ny + cy - half, "x", c="#7cfc00", ms=6, mew=1.5)
        a.set(title=f"{label}: median image (log scale)", xlabel="x (pixels)", ylabel="y (pixels)")

        b = ax[row, 1]
        at = np.arange(len(t))
        b.bar(at, t["star (DN/s)"], color="C0", label="starlight from our empirical PSF")
        b.bar(
            at,
            t["sky (DN/s)"],
            bottom=t["star (DN/s)"],
            color="0.7",
            label="sky (ring level × area)",
        )
        up = t["other (DN/s)"].clip(lower=0)
        b.bar(
            at,
            t["other (DN/s)"],
            bottom=np.where(up > 0, t["star (DN/s)"] + t["sky (DN/s)"], 0),
            color="C3",
            label="other sources, spikes, light beyond 7.5 px",
        )
        b.axhline(0, color="k", lw=0.8)
        b.axvline(len(RADII) - 0.5, color="0.5", lw=0.8, ls="--")
        b.set_xticks(at, [n for n, _ in apertures], fontsize=9)
        b.set(
            ylim=(0, 1.45 * t.iloc[:, :3].clip(lower=0).sum(axis=1).max()),  # room for the legend
            ylabel="DN/s in the aperture",
            xlabel="aperture radius: ours, then Roman's catalog (right of the dashed line)",
            title=f"{label}: what each aperture collects",
        )
        c = b.twinx()
        c.spines["right"].set_visible(True)
        c.plot(at, t["star's light caught (%)"], "ko-", label="share of the star model's light")
        c.set(
            ylim=(0, 150),
            yticks=range(0, 101, 20),
            ylabel="share of the star model's light caught (%)",
        )
        if row == 0:
            lines = b.get_legend_handles_labels()[0] + c.get_legend_handles_labels()[0]
            b.legend(handles=lines, loc="upper left", fontsize=9)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                c="w",
                mec="0.3",
                lw=1.5,
                label=f"our apertures {', '.join(f'{r:g}' for r in RADII)} px",
            ),
            Line2D([], [], c="#4fc3f7", lw=1.5, ls="--", label="Roman's 0.2, 0.4, 0.8″ apertures"),
            Line2D([], [], c="#7cfc00", lw=1.5, ls=":", label="sky ring, 12-20 px"),
            Line2D(
                [],
                [],
                c="#7cfc00",
                marker="x",
                ls="",
                mew=1.5,
                label="DO_NOT_USE in every exposure",
            ),
        ],
        loc="outside lower left",
        ncols=4,
        fontsize=9,
        facecolor="0.25",
        labelcolor="w",
    )
    save(fig, "7_aperture_budget")
    print(
        "Our empirical PSF was built from 15-pixel cutouts and ends 7.5 px from the centre: "
        "light beyond that counts as 'other'."
    )
    print(
        f"{int(never.sum())} stamp pixels are DO_NOT_USE in every exposure and have no value in "
        "the median image; there the star model alone is counted."
    )
    with pd.option_context("display.width", 200):
        for label, t in tables.items():
            print(f"\n{label} ({always_bad[label]} always-DO_NOT_USE pixels in the zoom):")
            print(t.round(1).to_string())
    return tables


def psf_changes(lc, ap_flux, pos, stamps):
    """Track the PSF's sharpness and the pointing through the series, and the error pattern
    inside a pixel."""
    stars = lc["stars"]
    good = np.where(~stars.is_wd & stars.mag.between(18, 20.5) & (stars.nn_distance > ISOLATED))[0]
    small, big = ap_flux[RADII.index(1.5)], ap_flux[RADII.index(4.0)]
    sharp = np.nanmedian(small[:, good] / big[:, good], axis=1)
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.3), layout="constrained")
    ax[0].plot(lc["hours"], 100 * sharp, ".", c="k", ms=4)
    ax[0].set(
        xlabel="hours since the first exposure",
        ylabel="light within 1.5 px ÷ within 4 px (%)",
        title="Image sharpness from aperture fluxes",
    )
    det_x, det_y = pos[:, 0, 0] + stamps["x0"], pos[:, 0, 1] + stamps["y0"]
    sc = ax[1].scatter(det_x - det_x[0], det_y - det_y[0], c=lc["hours"], s=10, cmap="viridis")
    fig.colorbar(sc, ax=ax[1], label="hours")
    ax[1].set(
        xlabel="Δx (pixels)",
        ylabel="Δy (pixels)",
        title="Where the white dwarf fell on the detector",
    )
    R, FX, FY = [], [], []
    for s in good:
        rel = small[:, s] / np.nanmedian(small[:, s]) - 1
        ok = np.isfinite(rel) & (np.abs(rel) < 4 * robust_scatter(rel))
        R.append(rel[ok])
        FX.append((pos[ok, s, 0] + stamps["x0"][ok] + 0.5) % 1)
        FY.append((pos[ok, s, 1] + stamps["y0"][ok] + 0.5) % 1)
    R, FX, FY = map(np.concatenate, (R, FX, FY))
    grid = np.array(
        [
            [
                100
                * np.mean(
                    R[
                        (np.minimum((FY * 4).astype(int), 3) == i)
                        & (np.minimum((FX * 4).astype(int), 3) == j)
                    ]
                )
                for j in range(4)
            ]
            for i in range(4)
        ]
    )
    im = ax[2].imshow(grid, cmap="RdBu_r", vmin=-1, vmax=1, extent=(0, 1, 0, 1))
    ax[2].set(
        title="1.5-px aperture: mean error by where the\nstar's centre falls inside a pixel",
        xlabel="x within the pixel (0 = left edge)",
        ylabel="y within the pixel",
    )
    fig.colorbar(im, ax=ax[2], label="mean brightness error (%)")
    save(fig, "7_psf_changes")
    print(
        f"Sharpness ranges {100 * np.nanmin(sharp):.1f}-{100 * np.nanmax(sharp):.1f} %, scatter "
        f"{100 * robust_scatter(sharp / np.nanmedian(sharp)):.1f} % between exposures."
    )
    print(
        f"Pointing: the white dwarf moved over {np.ptp(det_x):.0f} × {np.ptp(det_y):.0f} pixels "
        "during the series."
    )
    print(
        f"Inside-pixel pattern for the 1.5-px aperture: {np.nanmin(grid):+.2f} to "
        f"{np.nanmax(grid):+.2f} %."
    )


def sky_noise(stamps, radius=3.0, n=150):
    """Measure the noise in apertures on empty sky and compare it with the error array's
    prediction."""
    bad = bad_pixels(stamps)
    med = quiet_nanmedian(stamps["sci"], axis=0)
    anybad = bad.any(axis=0)
    rng = np.random.default_rng(1)
    spots = []
    for x, y in rng.uniform(30, 335, size=(5000, 2)):
        b = np.s_[int(y) - 6 : int(y) + 7, int(x) - 6 : int(x) + 7]
        if not anybad[b].any() and med[b].max() < np.nanpercentile(med, 90):
            spots.append((x, y))
        if len(spots) == n:
            break
    spots = np.array(spots)
    F = np.zeros((len(stamps["sci"]), len(spots)))
    E = F.copy()
    for i in range(len(F)):
        sky = sky_level(stamps["sci"][i][~bad[i]])
        t = aperture_photometry(
            stamps["sci"][i] - sky, CircularAperture(spots, radius), error=stamps["err"][i]
        )
        F[i], E[i] = t["aperture_sum"], t["aperture_sum_err"]
    measured, predicted = np.median(robust_scatter(F, axis=0)), np.median(E)
    print(
        f"Empty sky, {radius:.0f}-pixel apertures at {len(spots)} spots: measured scatter "
        f"{measured:.2f} DN/s, "
        f"predicted {predicted:.2f} DN/s: {measured / predicted:.1f} times the prediction."
    )
    return measured / predicted


# ---------------------------------------------------------------- 2.8–2.9 the white dwarf
def bad_pixel_map(stamps, pos, lc, radius=4.0):
    """Map permanent flags along the white dwarf's path and count bad pixels in its aperture."""
    n = len(stamps["sci"])
    tx, ty = pos[:, 0, 0] + stamps["x0"], pos[:, 0, 1] + stamps["y0"]
    x_lo, x_hi = int(tx.min()) - 12, int(tx.max()) + 13
    y_lo, y_hi = int(ty.min()) - 12, int(ty.max()) + 13
    flags = np.stack(
        [
            dq[y_lo - y : y_hi - y, x_lo - x : x_hi - x]
            for dq, x, y in zip(stamps["dq"], stamps["x0"], stamps["y0"], strict=True)
        ]
    )
    flagged = np.count_nonzero(flags & DO_NOT_USE, axis=0)
    kinds = bad_pixel_kinds(np.bitwise_and.reduce(flags, axis=0))
    combos = {"always": {}, "sometimes": {}}
    yy, xx = np.indices(stamps["sci"].shape[1:])
    inside = np.array(
        [
            int(
                ((stamps["dq"][i] & DO_NOT_USE) > 0)[
                    np.hypot(xx - pos[i, 0, 0], yy - pos[i, 0, 1]) <= radius
                ].sum()
            )
            for i in range(n)
        ]
    )
    i = int(np.argmax(inside))  # an exposure with bad pixels under the star, to read their flags
    sub = flags[i]
    always, sometimes = flagged == n, (flagged > 0) & (flagged < n)
    for kind, sel in (("always", always), ("sometimes", sometimes)):
        for v in sub[sel & ((sub & DO_NOT_USE) > 0)]:
            key = " + ".join(flag_names(v))
            combos[kind][key] = combos[kind].get(key, 0) + 1
    distance = np.hypot(tx - 2353, ty - 2345)
    closest = np.argmin(distance)
    flux = lc["aper04_flux"][:, 0]
    low = flux / np.nanmedian(flux) < 0.97

    fig, ax = plt.subplots(1, 2, figsize=(14, 6), layout="constrained", width_ratios=(1, 1.4))
    ext = (x_lo - 0.5, x_hi - 0.5, y_lo - 0.5, y_hi - 0.5)
    colors = ListedColormap([color for _, _, color in BAD_PIXEL_KINDS])
    ax[0].imshow(
        np.ma.masked_less(kinds, 0),
        cmap=colors,
        vmin=-0.5,
        vmax=colors.N - 0.5,
        extent=ext,
        interpolation="nearest",
    )
    sc = ax[0].scatter(tx, ty, c=lc["hours"], s=6, cmap="viridis")
    ax[0].add_patch(Circle((tx[closest], ty[closest]), 4, fill=False, edgecolor="k", lw=1))
    fig.colorbar(sc, ax=ax[0], label="hours", shrink=0.8)
    handles = [
        Line2D([], [], marker="s", ls="", ms=7, color=color, label=f"{label}: {count}")
        for k, (label, _, color) in enumerate(BAD_PIXEL_KINDS)
        if (count := np.count_nonzero(kinds == k))
    ]
    ax[0].legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2, fontsize=9
    )
    ax[0].set(
        title="Bad pixels along the white dwarf's path", xlabel="detector x", ylabel="detector y"
    )
    ax[1].plot(lc["hours"], inside, ".", c="k", ms=4)
    ax[1].set(
        title=f"DO_NOT_USE pixels within {radius:g} px of the white dwarf",
        xlabel="hours since the first exposure",
        ylabel="pixels",
    )
    save(fig, "8_bad_pixel_map")
    for kind, sel in (("always", always), ("sometimes", sometimes)):
        count = int(sel.sum())
        label = "every exposure" if kind == "always" else "only some exposures"
        print(
            f"Pixels in this box flagged DO_NOT_USE in {label}: {count}."
            + (" Their flags:" if count else "")
        )
        for key, k in sorted(combos[kind].items(), key=lambda kv: -kv[1]):
            print(f"   {k:4d} × {key}")
    print(
        f"The white dwarf's {radius:g}-px aperture holds a DO_NOT_USE pixel in "
        f"{int((inside > 0).sum())} of {n} exposures."
    )
    print(
        f"Roman's 0.4″ aperture flux is more than 3 % below its median in {low.sum()} exposures. "
        f"In {np.count_nonzero(low & (distance <= 4))} of those, pixel (2353, 2345) is within 4 px."
    )


def deep_reference(stamps, pos):
    """Show the deep image used in sections 2.7 and 2.9. Align the exposures on the white dwarf
    to the nearest pixel and leave bad pixels out of the median."""
    image = median_image(stamps)
    single = stamps["sci"][len(stamps["sci"]) // 2]
    pixel_noise = np.nanmedian(robust_scatter(stamps["sci"], axis=0))  # one exposure
    ref_noise = 1.253 * pixel_noise / np.sqrt(len(stamps["sci"]))  # a median is 1.25× noisier
    print(
        f"Pixel noise: {pixel_noise:.2f} DN/s in one exposure, about {ref_noise:.3f} DN/s in the "
        f"median of {len(stamps['sci'])}: {2.5 * np.log10(pixel_noise / ref_noise):.1f} mag deeper."
    )
    print(
        f"The white dwarf's sub-pixel position varies by up to "
        f"{np.ptp(pos[:, 0, 0]):.1f} × {np.ptp(pos[:, 0, 1]):.1f} px, which slightly blurs stars."
    )
    zoom = np.s_[HALF - 70 : HALF + 71, HALF - 70 : HALF + 71]
    fig, ax = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    for a, im, title in (
        (ax[0], single, "One exposure"),
        (ax[1], image, "Median of all exposures"),
    ):
        a.imshow(
            np.arcsinh((im[zoom] - 3.2) / 1.0),
            cmap="gray",
            vmin=-1,
            vmax=7,
            extent=(HALF - 70.5, HALF + 70.5, HALF - 70.5, HALF + 70.5),
        )
        a.plot(HALF, HALF, "o", ms=30, mfc="none", mec="C0", mew=1.5)
        a.set(title=f"{title}, 15″", xlabel="x (pixels)")
    ax[0].set_ylabel("y (pixels)")
    save(fig, "8_deep_reference")
    return image


def _polar(image, centre, r, angle_deg):
    t = np.radians(angle_deg)
    xy = [centre[1] + r * np.sin(t), centre[0] + r * np.cos(t)]
    return map_coordinates(image, xy, order=1, cval=np.nan)


def spike_angles(ref, star, radii=(60, 110)):
    """Angles of the diffraction spikes of `star`: strong peaks in its brightness against angle
    that have a partner 180° away (each spike has one on the opposite side of the star)."""
    angles = np.arange(-180, 180, 0.2)
    rr = np.arange(*radii, 1.0)
    profile = np.array([quiet_nanmedian(_polar(ref, star, rr, a), axis=None) for a in angles])
    profile = np.nan_to_num(profile - np.nanmedian(profile))
    peaks, _ = find_peaks(profile, height=0.2 * profile.max(), distance=10)
    found = angles[peaks]
    return np.array([a for a in found if np.min(np.abs((found - a) % 360 - 180)) < 1.0])


def spike_variation(stamps, pos, star, angles, along=(25, 60)):
    """Light in the spikes of `star`, 25-60 px out, in each exposure relative to its median.
    Stamps follow the white dwarf, and the star moves with it."""
    shift = pos[:, 0, :] - np.median(pos[:, 0, :], axis=0)
    offsets, a = np.arange(-8, 8.01, 0.5), np.arange(*along, 0.5)
    series = []
    for angle in angles:
        t = np.radians(angle)
        u, n = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
        light = []
        for i in range(len(stamps["sci"])):
            image = np.where(stamps["dq"][i] & DO_NOT_USE, np.nan, stamps["sci"][i])
            c = star + shift[i]
            cut = np.array(
                [
                    np.nanmedian(
                        map_coordinates(
                            image,
                            (c[:, None] + u[:, None] * a + n[:, None] * o)[::-1],
                            order=1,
                            cval=np.nan,
                        )
                    )
                    for o in offsets
                ]
            )
            light.append(
                np.nansum(cut[np.abs(offsets) < 3] - np.nanmedian(cut[np.abs(offsets) >= 5]))
            )
        series.append(np.array(light) / np.median(light))
    return np.mean(series, axis=0)


def light_in_aperture(ref, rows, lc, stamps, pos, radius=4.0, min_peak=300, neighbour_px=25):
    """Estimate how much light the diffraction spikes of the bright stars add to the white
    dwarf's aperture, after the same sky subtraction as our photometry, and list the catalogued
    stars around it.

    All stars share the same spike pattern. The spikes' angles and their brightness at each
    distance are measured on the brightest star in the stamp, and scaled to the other bright
    stars by the brightness of their halos 8-20 pixels out.
    """
    wd = np.array([np.median(pos[:, 0, 0]), np.median(pos[:, 0, 1])])
    aperture, ring = CircularAperture(wd, radius), CircularAnnulus(wd, *BACKGROUND)
    sky = sky_level(ring.to_mask(method="center").get_values(ref))
    wd_flux = aperture_photometry(ref, aperture)["aperture_sum"][0] - sky * aperture.area
    smooth = gaussian_filter(np.where(np.isfinite(ref), ref, np.nanmax(ref)), 2)
    ys, xs = np.nonzero((smooth == maximum_filter(smooth, 15)) & (smooth > min_peak))
    stars = [
        np.array([x, y], float)
        for x, y in zip(xs, ys, strict=True)
        if np.hypot(x - wd[0], y - wd[1]) > 8
    ]
    stars.sort(key=lambda st: -smooth[int(st[1]), int(st[0])])
    reference = stars[0]
    angles = spike_angles(ref, reference)
    background = sky_level(ref)
    halo_r, halo_a = np.arange(8, 21), np.arange(-180, 180, 1.0)

    def halo(star):
        return np.array([np.nanmedian(_polar(ref, star, r, halo_a)) for r in halo_r]) - background

    ref_halo = halo(reference)
    yy, xx = np.indices(ref.shape)
    near = (np.abs(xx - wd[0]) < 25) & (np.abs(yy - wd[1]) < 25)
    offsets = np.arange(-10, 10.01, 0.5)
    rows_out, drawn = [], []
    for star in stars:
        ratio = 1.0 if star is reference else float(np.median(halo(star) / ref_halo))
        for angle in angles:
            t = np.radians(angle)
            u, n = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
            along, perp = np.dot(wd - star, u), np.dot(wd - star, n)
            if along <= 0 or abs(perp) > radius + 4:
                continue
            # the reference star's spike at the same angle and distance, across the ridge
            a = np.arange(along - 5, along + 5.01, 0.5)
            cut = np.array(
                [
                    np.nanmedian(
                        map_coordinates(
                            ref,
                            (reference[:, None] + u[:, None] * a + n[:, None] * o)[::-1],
                            order=1,
                            cval=np.nan,
                        )
                    )
                    for o in offsets
                ]
            )
            if star is reference:  # the white dwarf sits on this cut: use the far side only
                cut = np.array(
                    [
                        np.nanmedian(
                            map_coordinates(
                                ref,
                                (
                                    reference[:, None]
                                    + u[:, None] * (along + 15 + a - a[0])
                                    + n[:, None] * o
                                )[::-1],
                                order=1,
                                cval=np.nan,
                            )
                        )
                        for o in offsets
                    ]
                )
            if not np.isfinite(cut).all():
                continue  # the reference star's spike leaves the stamp at that distance
            cut = ratio * (cut - np.median(cut[np.abs(offsets) >= 6]))
            p = (xx - star[0]) * n[0] + (yy - star[1]) * n[1]
            model = np.where(near & (np.abs(p) < 6), np.interp(p, offsets, cut), 0.0)
            net = aperture_photometry(model, aperture)["aperture_sum"][0] - aperture.area * (
                sky_level(ring.to_mask(method="center").get_values(model))
            )
            drawn.append((star, t, perp, cut))
            rows_out.append(
                {
                    "bright star at": f"({star[0]:.0f}, {star[1]:.0f})",
                    "brightness vs brightest": round(ratio, 3),
                    "spike angle (deg)": round(angle, 1),
                    "distance (px)": round(along, 1),
                    "passes at (px)": round(abs(perp), 1),
                    "% of the white dwarf's light": round(100 * net / wd_flux, 2),
                }
            )
    table = pd.DataFrame(rows_out)
    print(f"White dwarf in the deep image: {wd_flux:.0f} DN/s inside {radius:g} px after the sky.")
    print(f"Spike angles of the brightest star: {', '.join(f'{a:.1f}' for a in angles)} deg.")
    print("Spikes passing within 8 px of the white dwarf:")
    print(table.to_string(index=False))
    total = table[table.columns[-1]].sum() if len(table) else 0.0
    change = spike_variation(stamps, pos, reference, angles)
    print(
        f"Total: {total:.2f} % of the white dwarf's light. The spikes' brightness changes by "
        f"{100 * robust_scatter(change):.1f} % between exposures (measured on the brightest star), "
        f"so their light in the aperture changes by about "
        f"{total * robust_scatter(change):.3f} % of the white dwarf's light."
    )
    mid = len(stamps["sci"]) // 2
    cat = rows[rows.stem == sorted(rows.stem.unique())[mid]]
    d = np.hypot(
        cat.x_psf - (pos[mid, 0, 0] + stamps["x0"][mid]),
        cat.y_psf - (pos[mid, 0, 1] + stamps["y0"][mid]),
    )
    wd_cat = cat.psf_flux.values[int(np.nanargmin(d))]
    close = cat[(d > 1) & (d < neighbour_px)].assign(distance=d).sort_values("distance")
    print(
        f"\nCatalogued stars within {neighbour_px} px: the nearest is "
        f"{close.distance.min():.1f} px away (aperture radius {radius:g} px, "
        f"sky ring {BACKGROUND[0]}-{BACKGROUND[1]} px)."
    )
    print(
        pd.DataFrame(
            {
                "distance (px)": close.distance.round(1).values,
                "F146": ab_mag(close.psf_flux).round(1).values,
                "flux vs white dwarf (%)": (100 * close.psf_flux / wd_cat).round(1).values,
            }
        ).to_string(index=False)
    )
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.5), layout="constrained")
    ax[0].imshow(
        np.arcsinh((ref - sky) / 1.0),
        cmap="gray",
        vmin=-1,
        vmax=5,
        extent=(-0.5, ref.shape[1] - 0.5, -0.5, ref.shape[0] - 0.5),
    )
    z = 30
    ax[0].set(
        xlim=(wd[0] - z, wd[0] + z),
        ylim=(wd[1] - z, wd[1] + z),
        title="Deep image around the white dwarf",
        xlabel="x (pixels)",
        ylabel="y (pixels)",
    )
    for r, style in ((radius, "-"), (BACKGROUND[0], "--"), (BACKGROUND[1], "--")):
        ax[0].add_patch(plt.Circle(wd, r, fill=False, ec="C0", ls=style))
    for k, (star, t, perp, cut) in enumerate(drawn):
        ends = star[:, None] + np.array([np.cos(t), np.sin(t)])[:, None] * np.array([0, 1000])
        ax[0].plot(*ends, c=f"C{k + 1}", lw=0.8)
        ax[1].plot(
            offsets,
            cut,
            c=f"C{k + 1}",
            label=f"star at ({star[0]:.0f}, {star[1]:.0f}), {np.degrees(t):.0f}°",
        )
        ax[1].axvline(perp, color=f"C{k + 1}", ls=":", lw=1)
    ax[1].set(
        title="Each spike across its ridge, at the white dwarf (dotted: its centre)",
        xlabel="distance from the ridge (pixels)",
        ylabel="DN/s above the sky",
    )
    if drawn:
        ax[1].legend(loc="upper right", fontsize=8)
    ax[2].plot(lc["hours"], 100 * (change - 1), ".", c="k", ms=4)
    ax[2].set(
        title="Brightness of the spikes in each exposure",
        xlabel="hours since the first exposure",
        ylabel="change from the median (%)",
    )
    save(fig, "8_light_in_aperture")
    return table


def white_dwarf(lc, stamps, pos, epsf):
    """The saturated white dwarf four ways: the two catalog fluxes, an aperture that uses every
    recorded pixel, and our empirical PSF fit that skips the pixels marked DO_NOT_USE."""
    near = np.s_[:, HALF - 3 : HALF + 4, HALF - 3 : HALF + 4]
    flagged = ((stamps["dq"][near] & DO_NOT_USE) > 0).reshape(len(stamps["dq"]), -1).any(axis=1)
    no_value = ~np.isfinite(stamps["sci"]) | ~np.isfinite(stamps["err"])
    ap, _ = aperture_light_curves(stamps, pos[:, :1], radii=(4.0,), bad=no_value)
    fit, fit_err = psf_light_curves(stamps, pos[:, :1], epsf, fit_size=9)
    curves = {
        CATALOG_PSF_LABEL: lc["psf_flux"][:, 0],
        "Roman catalog, 0.4″ aperture": lc["aper04_flux"][:, 0],
        "4-px aperture, every recorded pixel used": ap[0, :, 0],
        EMPIRICAL_PSF_LABEL: fit[:, 0],
    }
    fig, ax = plt.subplots(
        len(curves), 1, figsize=(10, 8), sharex=True, sharey=True, layout="constrained"
    )
    for a, (name, f) in zip(ax, curves.items(), strict=False):
        rel = 100 * (f / np.nanmedian(f) - 1)
        a.plot(
            lc["hours"][~flagged],
            rel[~flagged],
            ".",
            c="k",
            ms=4,
            label="no DO_NOT_USE pixel within 3 px",
        )
        a.plot(
            lc["hours"][flagged],
            rel[flagged],
            ".",
            c="C3",
            ms=5,
            label="DO_NOT_USE pixel within 3 px",
        )
        a.axhline(0, c="0.6", lw=0.8)
        caption = name.replace("every recorded pixel used", "flags ignored")
        a.text(
            0.01,
            0.08,
            f"{caption}: scatter {robust_scatter(rel):.2f} %, lowest point {np.nanmin(rel):+.1f} %",
            transform=a.transAxes,
            fontsize=10,
            bbox=dict(fc="w", ec="0.7"),
        )
    ax[0].legend(loc="upper right", fontsize=9)
    ax[0].set(
        ylim=(-12, 10), title=f"The white dwarf (F146 = {lc['stars'].mag[0]:.2f}, core saturated)"
    )
    ax[-1].set_xlabel("hours since the first exposure, 17 November 2026")
    fig.supylabel("brightness − median (%)")
    save(fig, "8_white_dwarf")
    print(
        f"{flagged.sum()} of {len(flagged)} exposures have a DO_NOT_USE pixel within 3 px of "
        "the white dwarf."
    )
    print(
        "Noise predicted for our empirical PSF fit from the error array: "
        f"{100 * np.nanmedian(fit_err[:, 0] / fit[:, 0]):.2f} %."
    )
    return curves


def without_neighbours(rows, lc, stamps, pos, epsf, radius=4.0, within=25):
    """Fit and subtract the PSF of every catalogued star within `within` px of the white dwarf,
    then repeat the white dwarf's aperture photometry. Returns both light curves."""
    bad = bad_pixels(stamps)
    phot = psf_photometry(epsf, 5)
    before, after, sky_change = [], [], []
    for i, stem in enumerate(lc["stems"]):
        cat = rows[rows.stem == stem].dropna(subset=["x_psf", "y_psf"])
        x, y = cat.x_psf.values - stamps["x0"][i], cat.y_psf.values - stamps["y0"][i]
        d = np.hypot(x - pos[i, 0, 0], y - pos[i, 0, 1])
        near = (d > 2) & (d < within)
        image = stamps["sci"][i]
        cleaned = image
        if near.any():
            phot(image, mask=bad[i], init_params=QTable({"x": x[near], "y": y[near]}))
            cleaned = phot.make_residual_image(image)
        flux = []
        for im in (image, cleaned):
            sky = sky_level(
                CircularAnnulus(pos[i, 0], *BACKGROUND).to_mask(method="center").get_values(im)
            )
            ap = CircularAperture(pos[i, 0], radius)
            flux.append(aperture_photometry(im, ap)["aperture_sum"][0] - sky * ap.area)
            sky_change.append(sky)
        before.append(flux[0])
        after.append(flux[1])
    before, after = np.array(before), np.array(after)
    sky_change = np.array(sky_change).reshape(-1, 2)
    print(
        f"Subtracting {within}-px neighbours lowers the sky under the white dwarf by "
        f"{np.median(sky_change[:, 0] - sky_change[:, 1]):.2f} DN/s per pixel, raising its "
        f"flux by {100 * np.median(after / before - 1):.2f} %."
    )
    for name, f in (("as measured", before), ("neighbours subtracted", after)):
        print(f"   {name:22s} scatter {100 * robust_scatter(f / np.median(f)):.2f} %")
    return before, after


# The central 91 × 91 pixels contain the white dwarf and its sky ring in every exposure.
_SEARCH_CROP_START = HALF - 45
_SEARCH_CROP = np.s_[_SEARCH_CROP_START : HALF + 46, _SEARCH_CROP_START : HALF + 46]


def search_light_curve(rows, lc, stamps, pos, roman_psf):
    """Subtract neighbours, fit the white dwarf and save its normalized light curve."""
    n = len(lc["stems"])
    coordinates = ["ra_psf", "dec_psf", "x_psf", "y_psf"]
    catalogues = rows.dropna(subset=coordinates).groupby("stem", sort=False)
    middle = catalogues.get_group(lc["stems"][n // 2])
    white_dwarf = lc["stars"].iloc[0]
    separation = distance(middle, white_dwarf.ra_psf, white_dwarf.dec_psf) / PIXEL
    neighbours = middle.loc[(separation > 2) & (separation < 25), ["ra_psf", "dec_psf"]]
    print(f"{len(neighbours)} catalogued neighbours 2–25 px from the white dwarf")

    fit_neighbours = psf_photometry(roman_psf, 5)
    fit_star = psf_photometry(roman_psf, 9)
    model = roman_psf.copy()
    bad = bad_pixels(stamps)
    raw_flux, clean_flux, fit_error, raw_sky, clean_sky, masked, unsaturated_flux = np.empty((7, n))
    cleaned = np.empty((n, 91, 91))
    for i, stem in enumerate(lc["stems"]):
        catalog = catalogues.get_group(stem)
        xy = np.array([fixed_pixel(catalog, ra, dec) for ra, dec in neighbours.to_numpy()])
        xy -= [stamps["x0"][i], stamps["y0"][i]]
        image, error, dq = (stamps[key][i] for key in ("sci", "err", "dq"))
        x, y = pos[i, 0]
        star = QTable({"x": [x], "y": [y]})

        raw = fit_star(image, mask=bad[i], error=error, init_params=star)
        raw_flux[i], raw_sky[i] = raw["flux_fit"][0], raw["local_bkg"][0]
        fit_neighbours(
            image, mask=bad[i], error=error, init_params=QTable({"x": xy[:, 0], "y": xy[:, 1]})
        )
        clean = fit_neighbours.make_residual_image(image, psf_shape=(49, 49))
        cleaned[i] = clean[_SEARCH_CROP]
        fit = fit_star(clean, mask=bad[i], error=error, init_params=star)
        clean_flux[i], fit_error[i], clean_sky[i] = (
            fit["flux_fit"][0],
            fit["flux_err"][0],
            fit["local_bkg"][0],
        )
        without_saturated = fit_star(
            clean, mask=bad[i] | ((dq & SATURATED) > 0), error=error, init_params=star
        )
        unsaturated_flux[i] = without_saturated["flux_fit"][0]

        box = np.s_[round(y) - 4 : round(y) + 5, round(x) - 4 : round(x) + 5]
        yy, xx = np.mgrid[box]
        model.x_0, model.y_0, model.flux = x, y, 1
        light = model(xx, yy)
        masked[i] = 100 * light[(dq[box] & DO_NOT_USE) > 0].sum() / light.sum()

    flag = masked > 5
    median_flux = np.nanmedian(clean_flux)
    flux = clean_flux / median_flux
    fit_error /= median_flux
    scatter = robust_scatter(flux)
    predicted = np.nanmedian(fit_error)
    extra = np.sqrt(max(0, scatter**2 - predicted**2))
    flux_err = np.hypot(fit_error, extra)
    z = (flux - 1) / flux_err

    descriptions = (
        "Roman's PSF model before neighbour subtraction",
        "Neighbours subtracted first",
        "Unflagged exposures only after subtraction",
        "SATURATED pixels also skipped (test only)",
    )
    stats = []
    for values in (raw_flux, clean_flux, clean_flux[~flag], unsaturated_flux):
        percent = 100 * (values / np.nanmedian(values) - 1)
        stats.append(
            [
                f"{robust_scatter(percent):.2f}",
                f"{np.nanmin(percent):+.2f}",
                f"{np.nanmax(percent):+.2f}",
                np.count_nonzero(np.abs(percent) > 3),
            ]
        )
    table = pd.DataFrame(
        stats,
        index=descriptions,
        columns=("Scatter (%)", "Lowest (%)", "Highest (%)", "Points beyond ±3%"),
    )
    print(table.to_string())
    print(
        f"Sky in the ring (DN/s per pixel) fell from {np.median(raw_sky):.2f} to "
        f"{np.median(clean_sky):.2f}. Its scatter fell from {robust_scatter(raw_sky):.2f} "
        f"to {robust_scatter(clean_sky):.2f}."
    )
    print(f"The white dwarf's flux rose by {100 * np.nanmedian(clean_flux / raw_flux - 1):.2f}%.")
    print(f"{flag.sum()} of {n} exposures flagged.")
    if flag.any() and (~flag).any():
        offset = 100 * (np.nanmedian(flux[flag]) - np.nanmedian(flux[~flag]))
        print(f"Median flux difference, flagged minus unflagged   {offset:+.2f}%")
    print(
        f"Fit error {100 * predicted:.2f}%, extra term {100 * extra:.2f}%, "
        f"median total error {100 * np.nanmedian(flux_err):.2f}%."
    )
    print(f"Deepest point is {abs(np.nanmin(z)):.1f} error bars low.")
    print(f"False alarms at 5 error bars   {np.count_nonzero(z < -5)}")

    times = Time(
        lc["mjd"],
        format="mjd",
        scale="utc",
        location=EarthLocation.from_geocentric(0, 0, 0, unit="m"),
    )
    travel_time = times.light_travel_time(WD, kind="barycentric", ephemeris="builtin")
    curve = pd.DataFrame(
        dict(
            bjd_tdb=(times.tdb + travel_time).jd,
            flux=flux,
            flux_err=flux_err,
            masked_light_percent=masked,
            flag=flag,
        )
    )
    curve.to_csv(CACHE / "white_dwarf_light_curve.csv", index=False)
    print(f"Saved {len(curve)} exposures to {CACHE / 'white_dwarf_light_curve.csv'}")
    return dict(curve=curve, cleaned=cleaned, sky=clean_sky, median_flux=median_flux)


def transit_recovery(lc, stamps, pos, roman_psf, search):
    """Measure how often a transit in one exposure crosses the five-error-bar threshold."""
    depths = np.array([0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10])
    curve = search["curve"]
    flux = curve["flux"].to_numpy()
    flux_err = curve["flux_err"].to_numpy()
    flag = curve["flag"].to_numpy()
    cleaned = search["cleaned"]
    crop = (slice(None), *_SEARCH_CROP)
    error = stamps["err"][crop]
    bad = bad_pixels({key: stamps[key][crop] for key in ("sci", "err", "dq")})
    fit_star = psf_photometry(roman_psf, 9)
    injected_flux = np.empty((len(depths), len(curve)))
    for i, (x, y) in enumerate(pos[:, 0] - _SEARCH_CROP_START):
        box = np.s_[round(y) - 10 : round(y) + 11, round(x) - 10 : round(x) + 11]
        signal = cleaned[i][box] - search["sky"][i]
        star = QTable({"x": [x], "y": [y]})
        for j, depth in enumerate(depths):
            image = cleaned[i].copy()
            image[box] -= depth * signal
            fit = fit_star(image, mask=bad[i], error=error[i], init_params=star)
            injected_flux[j, i] = fit["flux_fit"][0]

    normalized = injected_flux / search["median_flux"]
    recovered = 100 * (1 - normalized / flux)
    found = (normalized - 1) / flux_err < -5
    recovery = pd.DataFrame(
        {
            "Injected depth (%)": 100 * depths,
            "Median recovered depth (%)": np.median(recovered, axis=1),
            "Found (%)": 100 * found.mean(axis=1),
            "Found unflagged (%)": 100 * found[:, ~flag].mean(axis=1) if (~flag).any() else np.nan,
            "Found flagged (%)": 100 * found[:, flag].mean(axis=1) if flag.any() else np.nan,
        }
    )
    print("\nSingle-exposure transit recovery")
    print(recovery.to_string(index=False, float_format=lambda value: f"{value:.2f}"))

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.7), layout="constrained", width_ratios=(2.15, 1))
    hours = lc["hours"]
    relative = 100 * (flux - 1)
    for use, color, label in ((~flag, "0.2", "Unflagged"), (flag, "C3", "Flagged")):
        ax[0].errorbar(
            hours[use],
            relative[use],
            100 * flux_err[use],
            fmt=".",
            ms=5,
            elinewidth=0.6,
            color=color,
            label=label,
        )
    ax[0].axhline(0, color="0.75", lw=0.8)
    ax[0].axhline(
        -500 * np.nanmedian(flux_err), color="C0", ls="--", label="5 typical error bars low"
    )
    ax[0].set(
        title="White dwarf fit with Roman's PSF model",
        xlabel="Hours since first exposure",
        ylabel="Flux relative to median (%)",
    )
    ax[0].legend(loc="upper right", ncols=3, fontsize=9)
    ax[0].margins(y=0.15)
    ax[1].plot(recovery["Injected depth (%)"], recovery["Found (%)"], "o-", color="C0")
    ax[1].set(
        title="Recovery in one 66 s exposure",
        xlabel="Injected transit depth (%)",
        ylabel="Exposures with a detection (%)",
        xticks=100 * depths,
        ylim=(-5, 105),
    )
    save(fig, "8_search_light_curve")
    return recovery


# ---------------------------------------------------------------- 3. control stars
# Catalog values are copied from the catalogs named in `source`. `roman` lists the sources to
# follow, at their PSF positions in Roman's exposure-109 catalog; `pixel` is the same position on
# WFI13 in exposure 109. Predicted times are UTC on 17 November 2026 and come from fits to
# OGLE's I-band photometry.
CONTROLS = {
    "constant": dict(
        label="constant star",
        name="Gaia DR3 4657977691403654784",
        source="Gaia DR3; in no OGLE variable-star catalog",
        ra=80.551887,  # Gaia DR3, epoch 2016.0
        dec=-69.768543,
        f146=18.61,
        pixel=(2198, 2293),
        roman=[(80.551902, -69.768541)],
    ),
    "pulsator": dict(
        label="δ Scuti star",
        name="OGLE-LMC-DSCT-01402",
        source="Soszyński et al. 2023, Acta Astron. 73, 105",
        ra=80.509375,  # 05:22:02.25 -69:46:54.2
        dec=-69.781722,
        I=19.731,
        period_h=0.06659573 * 24,  # 1.5983 h
        amp_I=0.134,  # mag, maximum - minimum
        f146=20.50,
        pixel=(1732, 1828),
        roman=[(80.509385, -69.781753)],
        event_err_min=5,
        # Weighted 3-harmonic magnitude fits to OGLE I-band photometry, with coefficients
        # (cos, sin) for each harmonic phased to the first predicted maximum. The common
        # magnitude zero point cancels when normalizing the flux.
        # https://www.astrouw.edu.pl/ogle/ogle4/OCVS/lmc/dsct/phot/I/OGLE-LMC-DSCT-01402.dat
        solutions={
            "A": dict(
                period_h=1.598297578149,
                events=("17:04", "18:40", "20:16", "21:52"),
                first_max_utc=17.067340000,
                coefficients=(
                    (-0.054899763, 0.000896992),
                    (-0.027020083, -0.010421299),
                    (0.000086080, 0.006648528),
                ),
            ),
            "B": dict(
                period_h=1.598283971494,
                events=("17:30", "19:06", "20:42", "22:18"),
                first_max_utc=17.499960278,
                coefficients=(
                    (-0.053826153, -0.023223651),
                    (-0.016883509, 0.004472943),
                    (-0.008472857, 0.004759287),
                ),
            ),
        },
    ),
    "binary": dict(
        label="eclipsing binary",
        name="OGLE-LMC-ECL-48664",
        source="Glowacki et al. 2024, Acta Astron. 74, 241",
        ra=80.649500,  # 05:22:35.88 -69:47:35.1
        dec=-69.793083,
        I=19.508,
        period_h=0.4316846 * 24,  # 10.3604 h
        depth_I=(0.148, 0.092),  # mag, primary and secondary eclipse
        f146=20.94,
        pixel=(1472, 3453),
        # Roman splits OGLE's star in two, 8 px (0.9″) apart: the eclipsing star (F146 20.94,
        # 0.37″ from OGLE's position) and a companion (F146 20.63) that stays flat.
        roman=[(80.649265, -69.793145), (80.649920, -69.793042)],
        event="predicted secondary eclipse",
        events=("19:06",),
        event_err_min=4,
        solutions={
            "OGLE": dict(
                period_h=10.360431,
                ref_utc=19.0425,
                coefficients=(
                    (-0.021117, -0.002345),
                    (0.043459, 0.004151),
                    (-0.009713, -0.003117),
                    (0.010102, 0.001038),
                    (-0.005934, -0.0025),
                    (0.005213, 0.001961),
                ),
            )
        },
    ),
}
MORE_CONTROLS = {
    "constant_2": dict(
        label="constant star",
        name="Gaia DR3 4657977764409316352",
        source="Gaia DR3; in no OGLE variable-star catalog",
        detector=13,
        f146=18.9,
        roman=[(80.545811, -69.762305)],
    ),
    "constant_3": dict(
        label="constant star",
        name="Gaia DR3 4657977695691413504",
        source="Gaia DR3; in no OGLE variable-star catalog",
        detector=13,
        f146=20.0,
        roman=[(80.562643, -69.761191)],
    ),
    "pulsator_2": dict(
        label="δ Scuti star",
        name="OGLE-LMC-DSCT-01376",
        source=CONTROLS["pulsator"]["source"],
        detector=13,
        f146=20.4,
        roman=[(80.390946, -69.728557)],
        period_h=1.8125,
        amp_I=0.127,
        event_err_min=4,
        events=("16:55", "18:44", "20:32", "22:21"),
        solutions={
            "OGLE": dict(
                period_h=1.812541,
                ref_utc=16.91611,
                coefficients=(
                    (-0.063419, -0.004655),
                    (-0.008982, 0.009227),
                    (0.004614, -0.004589),
                ),
            )
        },
    ),
    "pulsator_3": dict(
        label="δ Scuti star",
        name="OGLE-LMC-DSCT-08873",
        source=CONTROLS["pulsator"]["source"],
        detector=13,
        f146=20.2,
        roman=[(80.536817, -69.75629), (80.536449, -69.75642)],
        period_h=3.2777,
        amp_I=0.11,
        neighbour_f146=21.7,
        event_err_min=8,
        events=("17:16", "20:33"),
        solutions={
            "OGLE": dict(
                period_h=3.277723,
                ref_utc=17.27339,
                coefficients=(
                    (-0.046027, -0.016995),
                    (-0.012733, 0.00707),
                    (0.002669, 0.000964),
                ),
            )
        },
    ),
    "binary_2": dict(
        label="eclipsing binary",
        name="OGLE-LMC-ECL-47815",
        source=CONTROLS["binary"]["source"],
        detector=6,
        f146=19.9,
        roman=[(79.877355, -69.371336)],
        period_h=12.0606,
        depth_I=(0.241, 0.156),
        event_err_min=3,
        events=("17:27",),
        solutions={
            "OGLE": dict(
                period_h=12.0606,
                ref_utc=17.45202,
                coefficients=(
                    (-0.028757, 0.015735),
                    (0.086247, 0.001508),
                    (-0.010252, -0.001861),
                    (0.011782, -2e-05),
                    (-0.003321, -0.001236),
                    (0.002541, -0.001166),
                ),
            )
        },
    ),
    "binary_3": dict(
        label="eclipsing binary",
        name="OGLE-LMC-ECL-48182",
        source=CONTROLS["binary"]["source"],
        detector=5,
        f146=(21.4, 21.4),
        roman=[(80.22336, -69.396201), (80.223571, -69.396209)],
        period_h=10.6161,
        depth_I=(0.356, 0.26),
        event_err_min=2,
        events=("17:27", "22:42"),
        solutions={
            "OGLE": dict(
                period_h=10.616056,
                ref_utc=17.44771,
                coefficients=(
                    (-0.013924, 0.012273),
                    (0.116749, -0.007356),
                    (-0.00857, 0.002152),
                    (0.028283, -0.002273),
                    (-0.003821, 0.001108),
                    (0.012757, -8.6e-05),
                ),
            )
        },
        catalog_position=(80.223560, -69.396209),
    ),
}
CONTROL_COLUMNS = [
    "x_psf",
    "y_psf",
    "ra_psf",
    "dec_psf",
    "psf_flux",
    "psf_flux_err",
    "aper04_flux",
    "aper04_flux_err",
    "image_flags",
    "psf_flags",
]
CONTROL_NEAR = 30  # px: catalog sources kept around each control target
CONTROL_HALF = 30  # px: the new stamps are 61 × 61 pixels
NEW_STAMPS = ("pulsator", "binary")  # the constant star is inside the white dwarf's stamps


def distance(rows, ra, dec):
    """Angular distance in arcsec on the local sky tangent plane."""
    return np.hypot((rows.ra_psf - ra) * np.cos(np.radians(dec)), rows.dec_psf - dec) * 3600


def fixed_pixel(rows, ra, dec):
    """Fit a local linear sky-to-pixel map and evaluate it at the fixed sky position."""
    nearby = rows[distance(rows, ra, dec) < CONTROL_NEAR * PIXEL]
    design = np.c_[np.ones(len(nearby)), (nearby.ra_psf - ra) * 3600, (nearby.dec_psf - dec) * 3600]
    fit, _, rank, _ = np.linalg.lstsq(design, nearby[["x_psf", "y_psf"]], rcond=None)
    if rank != 3 or not np.isfinite(fit).all():
        raise ValueError(f"Cannot fit a local WCS around ({ra}, {dec})")
    return fit[0]


def _one_control_catalog(fs, n):
    path = SERIES.format(level="L4", n=n) + "_cat.parquet"
    with fs.open(path, "rb", block_size=4 * 1024**2) as handle:
        pf = pq.ParquetFile(handle)
        meta = pf.schema_arrow.metadata
        cat = pf.read(columns=CONTROL_COLUMNS).to_pandas()
    keep = np.zeros(len(cat), bool)
    for t in CONTROLS.values():
        ra, dec = t["roman"][0]
        d = np.hypot((cat.ra_psf - ra) * np.cos(np.radians(dec)), cat.dec_psf - dec) * 3600
        keep |= (d < CONTROL_NEAR * PIXEL).values
    keep = cat[keep].copy()
    keep["stem"] = Path(path).name.removesuffix("_cat.parquet")
    keep["start_time"] = meta[b"roman.meta.exposure.start_time"].decode()
    keep["end_time"] = meta[b"roman.meta.exposure.end_time"].decode()
    return keep


def read_control_catalogs(fs, n_exposures=N_SERIES, cache=CACHE / "control_rows.parquet"):
    """Read the 216 exposure catalogs again, keeping only the columns needed and only sources
    within 30 px (3.3″) of the three control targets."""
    if Path(cache).exists():
        rows = pd.read_parquet(cache)
        if rows.stem.nunique() >= n_exposures:
            print(f"Using {cache}: {rows.stem.nunique()} exposures.")
            return rows[rows.stem.isin(sorted(rows.stem.unique())[:n_exposures])]
    with ThreadPoolExecutor(8) as pool:
        rows = pd.concat(
            list(pool.map(lambda n: _one_control_catalog(fs, n), range(1, n_exposures + 1))),
            ignore_index=True,
        )
    rows.to_parquet(cache)
    print(
        f"Read {n_exposures} catalogs; kept {len(rows):,} rows near the control targets; saved "
        f"to {cache}."
    )
    return rows


def _filled(values):
    """Fill missing values by interpolating between neighbouring exposures."""
    i = np.arange(len(values))
    ok = np.isfinite(values)
    return np.interp(i, i[ok], values[ok])


def control_light_curves(crows, lc, verbose=True):
    """Each control source's catalog measurements, exposure by exposure (matched within 0.1″),
    on the same exposures as `lc`. Also the UTC time of each mid-exposure in hours."""
    stems = lc["stems"]
    cols = ["psf_flux", "psf_flux_err", "aper04_flux", "aper04_flux_err", "x_psf", "y_psf"]
    out = {"utc": (np.asarray(lc["mjd"]) % 1) * 24, "stems": stems}
    for key, t in CONTROLS.items():
        target = SkyCoord(*np.array(t["roman"]).T, unit="deg")
        c = {k: np.full((len(stems), len(t["roman"])), np.nan) for k in cols}
        for i, stem in enumerate(stems):
            rows = crows[crows.stem == stem].dropna(subset=["ra_psf", "dec_psf"])
            idx, sep, _ = target.match_to_catalog_sky(
                SkyCoord(rows.ra_psf.values, rows.dec_psf.values, unit="deg")
            )
            ok = sep.arcsec < 0.1
            for k in cols:
                c[k][i, ok] = rows[k].values[idx[ok]].astype(float)
        out[key] = c
        if verbose:
            found = 100 * np.isfinite(c["psf_flux"]).mean(axis=0)
            print(
                f"{t['label']:17s} {t['name']:29s} found in "
                + " and ".join(f"{f:.0f} %" for f in found)
                + f" of the {len(stems)} catalogs"
                + (" (eclipsing star and companion)." if len(found) > 1 else ".")
            )
    return out


def _control_stamp(fs, n, centres, part):
    """Cut a 61 × 61 box around each target from one calibrated image and save them to one
    small file. np.array copies each box, so the full arrays are freed once the file closes."""
    x0 = np.round(centres[:, 0]).astype(int) - CONTROL_HALF
    y0 = np.round(centres[:, 1]).astype(int) - CONTROL_HALF
    size = 2 * CONTROL_HALF + 1
    boxes = [np.s_[b : b + size, a : a + size] for a, b in zip(x0, y0, strict=True)]
    with open_asdf(fs, SERIES.format(level="L2", n=n) + "_cal.asdf") as cal:
        sci = np.array([np.array(cal["data"][b], dtype=np.float32) for b in boxes])
        err = np.array([np.array(cal["err"][b], dtype=np.float32) for b in boxes])
        dq = np.array([np.array(cal["dq"][b]) for b in boxes])
    np.savez(part, sci=sci, err=err, dq=dq, x0=x0, y0=y0)


def cut_control_stamps(fs, ctl, cache=CACHE / "control_stamps.npz", threads=4):
    """Cut 61 × 61 pixel (6.7″) stamps around the δ Scuti star and the binary, in one pass over
    the 216 calibrated images. Each box follows its star's catalog position.

    As in `cut_stamps`, each exposure is saved to cache/control_stamps/ as soon as it is cut, so
    an interrupted run resumes where it stopped; at the end they are combined into one file.
    Arrays are (exposure, target, y, x), targets in the order of `NEW_STAMPS`.
    """
    stems = ctl["stems"]
    if Path(cache).exists():
        s = dict(np.load(cache))
        if len(s["sci"]) >= len(stems):
            print(f"Using {cache}: {len(s['sci'])} exposures × {s['sci'].shape[1]} targets.")
            return {k: v[: len(stems)] for k, v in s.items()}
    parts = Path(cache).with_suffix("")
    parts.mkdir(parents=True, exist_ok=True)
    centres = np.stack(
        [np.c_[_filled(ctl[k]["x_psf"][:, 0]), _filled(ctl[k]["y_psf"][:, 0])] for k in NEW_STAMPS],
        axis=1,
    )  # (exposure, target, x/y) on the detector
    todo = [
        (int(stem.split("_")[0][-3:]), centres[i], parts / f"{stem}.npz")
        for i, stem in enumerate(stems)
    ]
    todo = [t for t in todo if not t[2].exists()]
    print(f"{len(stems) - len(todo)} exposures already cut; cutting {len(todo)}.")
    with ThreadPoolExecutor(threads) as pool:
        for k, _ in enumerate(pool.map(lambda a: _control_stamp(fs, *a), todo)):
            if (k + 1) % 20 == 0:
                print(f"  {k + 1} of {len(todo)}", flush=True)
    files = [dict(np.load(parts / f"{stem}.npz")) for stem in stems]
    s = {k: np.array([f[k] for f in files]) for k in ("sci", "err", "dq", "x0", "y0")}
    np.savez(cache, **s)
    for stem in stems:
        (parts / f"{stem}.npz").unlink()
    parts.rmdir()
    print(
        f"Cut {len(stems)} × {len(NEW_STAMPS)} stamps of 61 × 61 pixels; saved to {cache} "
        f"({Path(cache).stat().st_size / 1e6:.0f} MB)."
    )
    return s


def control_photometry(fs, ctl, stamps, cstamps, epsf):
    """Five light curves of each control target, each as (flux, error) per exposure: Roman's
    catalog PSF and 0.4″ aperture fluxes, and our 3-px aperture, PSF fit with our model and PSF
    fit with Roman's model. The binary's two stars are fitted together; its light curves are
    those of the eclipsing star."""
    grouper = SourceGrouper(min_separation=15)  # px; the binary's stars are 8 px apart
    out = {}
    for key in CONTROLS:
        c = ctl[key]
        if key in NEW_STAMPS:
            j = NEW_STAMPS.index(key)
            st = {k: v[:, j] for k, v in cstamps.items()}
        else:
            st = stamps
        x = np.stack([_filled(v) for v in c["x_psf"].T], axis=1) - st["x0"][:, None]
        y = np.stack([_filled(v) for v in c["y_psf"].T], axis=1) - st["y0"][:, None]
        pos = np.stack([x, y], axis=-1)  # (exposure, source, x/y) in stamp pixels
        bad = bad_pixels(st)
        ap, ap_err = aperture_light_curves(st, pos[:, :1], radii=(3.0,), bad=bad)
        ours = psf_light_curves(st, pos, epsf, bad=bad, grouper=grouper)
        roman = psf_light_curves(
            st, pos, roman_psf(fs, st, pos, verbose=False), bad=bad, grouper=grouper
        )
        out[key] = {
            CATALOG_PSF_LABEL: (c["psf_flux"][:, 0], c["psf_flux_err"][:, 0]),
            "Roman catalog: 0.4″ aperture": (c["aper04_flux"][:, 0], c["aper04_flux_err"][:, 0]),
            "our 3-px aperture": (ap[0, :, 0], ap_err[0, :, 0]),
            EMPIRICAL_PSF_LABEL: (ours[0][:, 0], ours[1][:, 0]),
            ROMAN_MODEL_PSF_LABEL: (roman[0][:, 0], roman[1][:, 0]),
        }
    return out


def _fourier(t, y, period, harmonics=3, use=None):
    """Least-squares Fourier series of the given period, fitted to the finite points (and only
    those in `use`), with one pass that drops > 5σ outliers. Returns the model as a function."""

    def design(tt):
        cols = [np.ones_like(tt)]
        for k in range(1, harmonics + 1):
            cols += [np.cos(2 * np.pi * k * tt / period), np.sin(2 * np.pi * k * tt / period)]
        return np.stack(cols, axis=1)

    ok = np.isfinite(y) & (True if use is None else use)
    for _ in range(2):
        coef = np.linalg.lstsq(design(t[ok]), y[ok], rcond=None)[0]
        resid = y - design(t) @ coef
        ok &= np.abs(resid) < 5 * robust_scatter(resid[ok])
    return lambda tt: design(np.asarray(tt, dtype=float)) @ coef


def _hhmm(hours):
    return f"{int(hours):02d}:{int(round(hours % 1 * 60)) % 60:02d}"


def _hours(hhmm):
    h, m = hhmm.split(":")
    return int(h) + int(m) / 60


_CONSTANT_CHECK_EXPOSURES = (19, 179, 186)


def _constant_exposure_indices(ctl):
    """Find the selected exposure numbers among the exposure-aligned arrays."""
    return {
        number: i
        for i, stem in enumerate(ctl["stems"])
        if (number := int(stem.split("_")[0][-3:])) in _CONSTANT_CHECK_EXPOSURES
    }


def constant_star_check(ctl, curves, *, key="constant"):
    """Print full-series scatter, error predictions and signed offsets for a constant star."""
    indices = _constant_exposure_indices(ctl)
    rows = {}
    for name, (f, e) in curves.items():
        rel = f / np.nanmedian(f)
        s = robust_scatter(rel)
        z = (rel - 1) / s
        predicted = np.nanmedian(e / f)
        rows[name] = {
            "scatter (%)": 100 * s,
            "predicted (%)": 100 * predicted,
            "ratio": s / predicted,
            "> 5σ": int(np.nansum(np.abs(z) > 5)),
            **{
                f"exp. {n} (σ)": z[indices[n]] if n in indices else np.nan
                for n in _CONSTANT_CHECK_EXPOSURES
            },
        }
    table = pd.DataFrame(rows).T
    target = (CONTROLS | MORE_CONTROLS)[key]
    print(f"Constant star, {target['name']} (F146 {target['f146']:.1f}), per 66 s exposure:")
    print(table.round(2).to_string())
    return table


def constant_exposure_sensitivity(ctl, phot):
    """Compare 3-px aperture scatter and deep-point counts with and without the selected times."""
    keep = np.ones(len(ctl["stems"]), dtype=bool)
    keep[list(_constant_exposure_indices(ctl).values())] = False
    targets = CONTROLS | MORE_CONTROLS
    rows = {}
    for key in ("constant", "constant_2", "constant_3"):
        flux, _ = phot[key]["our 3-px aperture"]
        kept = flux[keep]
        median = np.nanmedian(flux)
        rel = flux / median - 1
        rel_kept = kept / np.nanmedian(kept) - 1
        below = flux < 0.95 * median
        rows[targets[key]["name"]] = {
            "Robust full (%)": 100 * robust_scatter(rel),
            "Robust kept (%)": 100 * robust_scatter(rel_kept),
            "RMS full (%)": 100 * np.sqrt(np.nanmean(rel**2)),
            "RMS kept (%)": 100 * np.sqrt(np.nanmean(rel_kept**2)),
            "Dips >5% full": int(below.sum()),
            "Dips >5% kept": int(below[keep].sum()),
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    print("Sensitivity check for our 3-px aperture")
    print(table.to_string(float_format=lambda value: f"{value:.2f}"))
    return table


def pulsator_check(ctl, curves):
    """For the δ Scuti star and each method: the Lomb-Scargle period, the peak-to-peak amplitude
    and maxima times of a 3-harmonic Fourier fit, the scatter around it, and the mean offset
    from each OGLE prediction."""
    t = ctl["utc"]
    p = CONTROLS["pulsator"]
    w = p["event_err_min"]
    predicted = {
        label: np.array([_hours(e) for e in sol["events"]]) for label, sol in p["solutions"].items()
    }
    fine = np.linspace(t.min(), t.max(), 20000)
    rows, models = {}, {}
    for name, (f, e) in curves.items():
        rel = f / np.nanmedian(f)
        ok = np.isfinite(rel)
        freq = np.linspace(1 / 4, 1 / 0.5, 20000)  # periods of 0.5 to 4 h
        power = LombScargle(t[ok], rel[ok]).power(freq)
        period = 1 / freq[np.argmax(power)]
        model = _fourier(t, rel, period)
        m = model(fine)
        peaks = fine[find_peaks(m)[0]]
        offsets = {}
        for label, times in predicted.items():
            late = [
                60 * (peaks[np.argmin(np.abs(peaks - tp))] - tp)
                for tp in times
                if len(peaks) and np.abs(peaks - tp).min() < period / 2
            ]
            offsets[f"offset from {label} (min)"] = np.mean(late) if late else np.nan
        rows[name] = {
            "period (h)": period,
            "vs OGLE (%)": 100 * (period / p["period_h"] - 1),
            "peak to peak (%)": 100 * np.ptp(model(np.linspace(0, period, 500))),
            "maxima": " ".join(_hhmm(x) for x in peaks),
            **offsets,
            "residual scatter (%)": 100 * robust_scatter(rel - model(t)),
            "predicted (%)": 100 * np.nanmedian(e / f),
        }
        models[name] = model
    table = pd.DataFrame(rows).T
    print(
        f"δ Scuti star {p['name']}: OGLE period {p['period_h']:.4f} h, I-band amplitude "
        f"{p['amp_I']} mag in the catalog."
    )
    for label, sol in p["solutions"].items():
        print(
            f"OGLE solution {label} ({sol['period_h']:.6f} h) predicts maxima "
            f"{', '.join(sol['events'])} UTC ± {w} min."
        )
    with pd.option_context("display.width", 200, "display.max_colwidth", 40):
        print(table.to_string(float_format=lambda v: f"{v:.2f}"))
    return table, models


def _eclipse(t, period, depth, t0, width, *c):
    """A Fourier series of the given period (coefficients c: mean, then cos and sin of each
    harmonic) times a Gaussian dip of the given depth, centre and width."""
    m = c[0] + sum(
        c[2 * k - 1] * np.cos(2 * np.pi * k * t / period)
        + c[2 * k] * np.sin(2 * np.pi * k * t / period)
        for k in range(1, (len(c) - 1) // 2 + 1)
    )
    return m * (1 - depth * np.exp(-0.5 * ((t - t0) / width) ** 2))


def binary_check(ctl, curves, harmonics=2):
    """For the binary and each method: fit a 2-harmonic Fourier series at OGLE's period times a
    Gaussian dip, to all points at once. Reports the dip's time and depth, and the scatter around
    the fit.

    The eclipse is about 3 h wide and the series covers only two-thirds of an orbit, so the depth
    depends on the assumed out-of-eclipse model: compare depths between methods, not with OGLE.
    """
    t = ctl["utc"]
    b = CONTROLS["binary"]
    predicted = _hours(b["events"][0])
    rows, models = {}, {}
    for name, (f, e) in curves.items():
        rel = f / np.nanmedian(f)
        ok = np.isfinite(rel)
        p, cov = curve_fit(
            lambda tt, *q: _eclipse(tt, b["period_h"], *q),
            t[ok],
            rel[ok],
            p0=[0.08, predicted, 0.6, 1] + [0] * (2 * harmonics),
        )
        fit = _eclipse(t, b["period_h"], *p)
        rows[name] = {
            "time (UTC)": _hhmm(p[1]),
            "later than predicted (min)": 60 * (p[1] - predicted),
            "± (min)": 60 * np.sqrt(cov[1, 1]),
            "depth (%)": 100 * p[0],
            "± (%)": 100 * np.sqrt(cov[0, 0]),
            "FWHM (min)": 60 * 2.355 * abs(p[2]),
            "residual scatter (%)": 100 * robust_scatter(rel / fit),
            "predicted (%)": 100 * np.nanmedian(e / f),
        }
        models[name] = lambda tt, p=p: _eclipse(np.asarray(tt, dtype=float), b["period_h"], *p)
    table = pd.DataFrame(rows).T
    print(
        f"Eclipsing binary {b['name']}: OGLE period {b['period_h']:.4f} h; I-band eclipse depths "
        f"{b['depth_I'][0]} and {b['depth_I'][1]} mag; secondary eclipse predicted at "
        f"{b['events'][0]} UTC ± {b['event_err_min']} min. Depths below compare methods only."
    )
    with pd.option_context("display.width", 200):
        print(table.to_string(float_format=lambda v: f"{v:.2f}"))
    return table, models


# ------------------------------------------------- Additional control photometry
CONTROL_METHODS = (
    CATALOG_PSF_LABEL,
    "Roman catalog: 0.4″ aperture",
    "our 3-px aperture",
    EMPIRICAL_PSF_LABEL,
    ROMAN_MODEL_PSF_LABEL,
)


def read_more_controls(cache=CACHE):
    """Load the prepared catalog rows and stamps, keyed by the names stored with the stamps."""
    rows_path = cache / "more_control_rows.parquet"
    stamps_path = cache / "more_control_stamps.npz"
    if not rows_path.is_file() or not stamps_path.is_file():
        raise FileNotFoundError(
            "Missing control data. Run python prepare_more_controls.py in this folder first."
        )
    with np.load(stamps_path) as data:
        names = data["names"]
        planes = {key: data[key] for key in data.files if key != "names"}
    stamps = {
        name: {key: values[:, i] for key, values in planes.items()} for i, name in enumerate(names)
    }
    return pd.read_parquet(rows_path), stamps


def more_control_photometry(fs, ctl, stamps, rows, new_stamps, epsf):
    """Use fixed sky positions to centre apertures and initialize PSF fits.

    Also return the two component light curves and catalog identifications for the close pair.
    """
    grouper = SourceGrouper(min_separation=15)
    groups = rows.groupby(["det", "stem"], sort=False)
    columns = ["psf_flux", "psf_flux_err", "aper04_flux", "aper04_flux_err"]
    out = {}
    for key, target in MORE_CONTROLS.items():
        detector, sky = target["detector"], target["roman"]
        st = new_stamps.get(key, stamps)
        close_pair = key == "binary_3"
        match_sky = target.get("catalog_position", sky[0])
        tolerance = 0.2 if close_pair else 0.1  # arcsec
        catalog = np.full((len(ctl["stems"]), len(columns)), np.nan)
        positions = []
        kinds, excluded = [], []
        for i, stem in enumerate(ctl["stems"]):
            detector_stem = stem.replace("_wfi13_", f"_wfi{detector:02d}_")
            exposure = groups.get_group((detector, detector_stem))
            positions.append([fixed_pixel(exposure, *star) for star in sky])
            separation = distance(exposure, *match_sky)
            matched = separation.min() < tolerance
            if matched:
                catalog[i] = exposure.loc[separation.idxmin(), columns].to_numpy(dtype=float)
            if close_pair:
                # The diagnostic includes every detection on either star, even outside
                # the matching radius used for the combined catalog light curve.
                eclipse_sep = distance(exposure, *sky[0])
                has_eclipsing = eclipse_sep.min() < 0.06
                has_steady = distance(exposure, *sky[1]).min() < 0.06
                if has_eclipsing and has_steady:
                    kind = "Both stars"
                elif has_eclipsing:
                    kind = "Eclipsing star only"
                elif has_steady:
                    kind = "Steady star only"
                else:
                    kind = "One source between the stars"
                kinds.append(kind)
                excluded.append(
                    exposure.loc[eclipse_sep.idxmin(), "psf_flux"]
                    if has_eclipsing and not matched
                    else np.nan
                )
        origin = np.column_stack((st["x0"], st["y0"]))
        pos = np.asarray(positions) - origin[:, None, :]
        centre = pos.mean(axis=1, keepdims=True) if close_pair else pos[:, :1]
        bad = bad_pixels(st)
        ap, ap_err = aperture_light_curves(st, centre, radii=(3.0,), bad=bad)
        methods = {
            CATALOG_PSF_LABEL: (catalog[:, 0], catalog[:, 1]),
            "Roman catalog: 0.4″ aperture": (catalog[:, 2], catalog[:, 3]),
            "our 3-px aperture": (ap[0, :, 0], ap_err[0, :, 0]),
        }
        if detector == 13:
            flux, err = psf_light_curves(st, pos, epsf, bad=bad, grouper=grouper)
            methods[EMPIRICAL_PSF_LABEL] = (flux[:, 0], err[:, 0])
        model = roman_psf(fs, st, pos, verbose=False, detector=detector)
        flux, err = psf_light_curves(st, pos, model, bad=bad, grouper=grouper)
        if close_pair:
            methods[ROMAN_MODEL_PSF_LABEL] = (flux.sum(axis=1), np.hypot(err[:, 0], err[:, 1]))
            pair = {
                "stamps": st,
                "positions": pos,
                "kind": np.array(kinds),
                "excluded_catalog_psf": np.array(excluded),
                "eclipsing": (flux[:, 0], err[:, 0]),
                "steady": (flux[:, 1], err[:, 1]),
            }
        else:
            methods[ROMAN_MODEL_PSF_LABEL] = (flux[:, 0], err[:, 0])
        out[key] = methods
    return out, pair


def _ogle_flux(solution, utc):
    ref = solution.get("ref_utc", solution.get("first_max_utc"))
    phase = 2 * np.pi * (utc - ref) / solution["period_h"]
    mag = sum(
        a * np.cos(j * phase) + b * np.sin(j * phase)
        for j, (a, b) in enumerate(solution["coefficients"], 1)
    )
    return 10 ** (-0.4 * mag)


def _fit_ogle(solution, t, rel):
    """Grid-search a lag and fit the scale and level of the normalized OGLE flux."""
    best_score = np.inf
    for lag in range(-40, 41):
        ogle = _ogle_flux(solution, t - lag / 60)
        norm = np.median(ogle)
        design = np.column_stack((ogle / norm, np.ones_like(ogle)))
        ok = np.isfinite(rel)
        for _ in range(3):
            coef = np.linalg.lstsq(design[ok], rel[ok], rcond=None)[0]
            residual = rel - design @ coef
            width = 5 * robust_scatter(residual[ok])
            ok &= np.abs(residual) < width
        score = np.nansum(np.minimum(np.abs(residual), width) ** 2)
        if score < best_score:
            best_score = score
            best = (lag, *coef, norm)
    return best


def more_control_check(ctl, group, phot, *, verbose=True):
    """Report scatter for two additional controls and usable OGLE fits for one class."""
    t = ctl["utc"]
    targets = CONTROLS | MORE_CONTROLS
    scatter, comparisons = [], []
    models, ogle_fits = {}, {}
    for key in (group, f"{group}_2", f"{group}_3"):
        target = targets[key]
        solution = target.get("solutions", {}).get("B" if key == "pulsator" else "OGLE")
        models[key], ogle_fits[key] = {}, {}
        for method, (flux, err) in phot[key].items():
            rel = flux / np.nanmedian(flux)
            if solution is not None:
                shift, scale = np.nan, np.nan
                note = ""
                if key == "binary_3" and method.startswith("Roman catalog"):
                    note = "unusable: catalog match changes"
                else:
                    fit = _fit_ogle(solution, t, rel)
                    ogle_fits[key][method] = fit
                    shift, scale = fit[:2]
                comparisons.append(
                    {
                        "target": key,
                        "method": method,
                        "shift (min)": shift,
                        "scale": scale,
                        "OGLE comparison": note,
                    }
                )
            if key == group:
                continue
            residual = rel - 1
            if solution is not None:
                harmonics = 3 if group == "pulsator" else 5
                model = _fourier(t, rel, solution["period_h"], harmonics=harmonics)
                models[key][method] = model
                residual = rel - model(t)
            scatter.append(
                {
                    "target": key,
                    "method": method,
                    "exposures": int(np.isfinite(flux).sum()),
                    "scatter (%)": 100 * robust_scatter(residual),
                    "predicted (%)": 100 * np.nanmedian(err / flux),
                }
            )
    scatter, comparisons = pd.DataFrame(scatter), pd.DataFrame(comparisons)
    if verbose:
        labels = {key: target["name"] for key, target in targets.items()}
        print("\nAdditional targets: robust scatter per 66 s exposure and error-array prediction")
        print(scatter.replace({"target": labels}).round(2).to_string(index=False))
        if not comparisons.empty:
            print(
                "\nOGLE I-band templates fitted to Roman F146 (positive shift means Roman is later)"
            )
            print(
                comparisons.replace({"target": labels}).round(2).to_string(index=False, na_rep="—")
            )
    return scatter, comparisons, models, ogle_fits


def _control_events(ax, target):
    events = target.get("events", ()) or target.get("solutions", {}).get("B", {}).get("events", ())
    for event in events:
        hour, width = _hours(event), target["event_err_min"] / 60
        ax.axvspan(hour - width, hour + width, color="0.89", zorder=0)


def _control_time_axis(ax, t):
    hours = np.arange(np.ceil(t.min()), t.max())
    ax.set_xticks(hours, [f"{hour:02.0f}:00" for hour in hours])


def _adjusted_ogle(key, target, fit, t):
    lag, scale, level, norm = fit
    solution = target["solutions"]["B" if key == "pulsator" else "OGLE"]
    return scale * _ogle_flux(solution, t - lag / 60) / norm + level


def close_pair_plot(ctl, phot, pair):
    """Show the stamp, the catalog's changing identification and the resolved joint fit."""
    t = ctl["utc"]
    target = MORE_CONTROLS["binary_3"]
    example = next(
        i for i, stem in enumerate(ctl["stems"]) if int(stem.split("_")[0][-3:]) == EXAMPLE
    )
    pos = pair["positions"][example]
    centre = pos.mean(axis=0)
    x, y = np.rint(centre).astype(int)
    cut = pair["stamps"]["sci"][example, y - 10 : y + 11, x - 10 : x + 11]
    fig, (image, catalog, joint) = plt.subplots(
        1, 3, figsize=(15, 5.6), layout="constrained", width_ratios=(0.85, 1.5, 1.45)
    )
    image.imshow(cut, extent=(-10.5, 10.5, -10.5, 10.5), cmap="gray", **stretch(cut))
    image.add_patch(Circle(centre - (x, y), 3, ec="#f6c354", fill=False, lw=1.4))
    for star, marker, color in zip(pos, ("x", "+"), ("#ff997c", "#80dded"), strict=True):
        image.plot(*(star - (x, y)), marker=marker, color=color, mew=2, ms=8)
    image.set(title=f"Exposure {EXAMPLE} · 21 × 21 px", xlabel="x (px)", ylabel="y (px)")
    image.legend(
        handles=[
            Line2D([], [], marker="x", ls="", color="#cc4732", label="Eclipsing star"),
            Line2D([], [], marker="+", ls="", color="#16809c", label="Steady star"),
            Line2D([], [], marker="o", mfc="none", ls="", color="#977016", label="3-px aperture"),
        ],
        loc="lower center",
        fontsize=8,
    )
    flux = phot["binary_3"][CATALOG_PSF_LABEL][0]
    median = np.nanmedian(flux)
    for label, color in (
        ("Steady star only", "C0"),
        ("One source between the stars", "C1"),
        ("Both stars", "C2"),
    ):
        mask = pair["kind"] == label
        catalog.plot(
            t[mask],
            100 * (flux[mask] / median - 1),
            ".",
            color=color,
            label=f"{label} ({mask.sum()})",
        )
    excluded = pair["excluded_catalog_psf"]
    outside = np.isfinite(excluded)
    catalog.plot(
        t[outside],
        100 * (excluded[outside] / median - 1),
        color="C3",
        marker="D",
        mfc="none",
        ms=5,
        linestyle="none",
        label=f"Eclipsing star only ({outside.sum()}, outside match)",
    )
    catalog.set(title=CATALOG_PSF_LABEL, ylabel="Relative to catalog median (%)")
    baseline = np.abs(t - 20) <= 0.75
    for key, color in (("eclipsing", "C3"), ("steady", "C0")):
        flux = pair[key][0]
        joint.plot(
            t,
            100 * (flux / np.nanmedian(flux[baseline]) - 1),
            ".",
            color=color,
            label=f"{key.capitalize()} star",
        )
    joint.set(title="Our joint fit with Roman's PSF model", ylabel="Relative to 20:00 UTC (%)")
    for ax in (catalog, joint):
        _control_events(ax, target)
        _control_time_axis(ax, t)
        ax.set_xlabel("UTC on 17 November 2026")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
    fig.suptitle(target["name"])
    save(fig, "9_close_pair")


def control_method_summary(constant, pulsator, binary, more_tables):
    """Compare the measured and predicted scatter across all nine targets."""
    more = pd.concat(more_tables, ignore_index=True)
    original = {"constant": constant, "binary": binary, "pulsator": pulsator}
    all_targets = CONTROLS | MORE_CONTROLS
    targets = {
        key: all_targets[key] for group in original for key in (group, f"{group}_2", f"{group}_3")
    }
    methods = CONTROL_METHODS
    fig, ax = plt.subplots(figsize=(11.5, 6.7), layout="constrained")
    for y, key in enumerate(targets):
        if key in original:
            rows = original[key]
            column = "scatter (%)" if key == "constant" else "residual scatter (%)"
        else:
            rows = more.loc[more.target == key].set_index("method")
            column = "scatter (%)"
        for i, method in enumerate(methods):
            if method in rows.index:
                row_y = y + (i - 2) * 0.11
                ax.plot(float(rows.loc[method, column]), row_y, "o", color=f"C{i}", ms=5)
                ax.plot(float(rows.loc[method, "predicted (%)"]), row_y, "k|", ms=4)
    ax.set(
        xscale="log",
        xlabel="Scatter per 66 s exposure (%)",
        yticks=range(len(targets)),
        yticklabels=[target["name"] for target in targets.values()],
    )
    ax.invert_yaxis()
    ax.set_xticks([0.25, 0.4, 0.6, 1, 2, 3, 6], ["0.25", "0.4", "0.6", "1", "2", "3", "6"])
    ax.tick_params(axis="x", which="minor", labelbottom=False)
    ax.grid(axis="x", alpha=0.2)
    handles = [
        Line2D([], [], ls="", marker="o", color=f"C{i}", label=method)
        for i, method in enumerate(methods)
    ]
    handles.append(Line2D([], [], ls="", marker="|", color="k", label="Error-array prediction"))
    fig.legend(handles=handles, loc="outside lower center", ncols=2, fontsize=9)
    save(fig, "9_method_summary")


def _independent_ogle_plot(ax, key, target, fine):
    """Show the I-band templates at their predicted phases before fitting to Roman."""
    for label, solution in target["solutions"].items():
        flux = _ogle_flux(solution, fine)
        name = f"OGLE solution {label}" if key == "pulsator" else "OGLE I-band template"
        ax.plot(
            fine,
            100 * (flux / np.median(flux) - 1),
            color="0.2",
            ls=":" if label == "A" else "-",
            lw=1.3,
            label=name,
        )
    _control_events(ax, target)
    if key == "binary":
        ax.axvline(
            target["solutions"]["OGLE"]["ref_utc"],
            color="#98501f",
            ls="--",
            lw=1.1,
            label="Template reference (≈19:03)",
        )
    ax.axhline(0, color="0.75", lw=0.6, zorder=0)


def _control_extraction_row(axes, key, name, flux, t, fine, model, ogle_fit):
    """Draw the Roman light curve, with separate residuals for variable stars."""
    curve, *residual_axes = axes
    rel = flux / np.nanmedian(flux)
    color = f"C{CONTROL_METHODS.index(name)}"
    curve.plot(t, 100 * (rel - 1), ".", ms=3, color=color)
    if not residual_axes:
        curve.axhline(0, color="k", lw=1.05, zorder=0)
        return

    roman_resid, ogle_resid = residual_axes
    targets = CONTROLS | MORE_CONTROLS
    target = targets[key]
    fitted = np.ones_like(t) if model is None else model(t)
    smooth = np.ones_like(fine) if model is None else model(fine)
    residual = rel / fitted - 1 if key == "binary" else rel - fitted
    curve.plot(fine, 100 * (smooth - 1), "k-", lw=1.05)
    roman_resid.plot(t, 100 * residual, ".", ms=3, color=color)
    for ax in (curve, roman_resid):
        _control_events(ax, target)
        ax.axhline(0, color="0.70", lw=0.75, zorder=0)
    if ogle_fit is None:
        ogle_resid.text(
            0.5,
            0.5,
            "OGLE comparison unavailable\nCatalog match changes",
            ha="center",
            va="center",
            transform=ogle_resid.transAxes,
            fontsize=9,
        )
        ogle_resid.set_yticks([])
        return
    adjusted = _adjusted_ogle(key, target, ogle_fit, fine)
    ogle_at_exposure = _adjusted_ogle(key, target, ogle_fit, t)
    delta = rel - ogle_at_exposure
    curve.plot(fine, 100 * (adjusted - 1), "--", color="#98501f", lw=1.15)
    ogle_resid.plot(t, 100 * delta, ".", ms=3, color=color)
    _control_events(ogle_resid, target)
    ogle_resid.axhline(0, color="0.70", lw=0.75, zorder=0)
    bound = 105 * np.nanmax(np.abs([residual, delta]))
    if bound > 0:
        for ax in (roman_resid, ogle_resid):
            ax.set_ylim(-bound, bound)


def control_class_report(ctl, group, phot, original_scatter, more, roman_models, ogle_fits):
    """Save one class report with one row per extraction and OGLE references for variables."""
    t = ctl["utc"]
    fine = np.linspace(t.min(), t.max(), 2000)
    targets = CONTROLS | MORE_CONTROLS
    keys = (group, f"{group}_2", f"{group}_3")
    variable = group != "constant"
    exposure_indices = _constant_exposure_indices(ctl) if not variable else {}
    exposure_label_positions = dict(
        zip(_CONSTANT_CHECK_EXPOSURES, (("center", 0), ("right", -2), ("left", 2)), strict=True)
    )
    widths = (1.8, 4.4, 3.5, 3.5) if variable else (1.8, 8.2)
    titles = (
        ("Relative flux (%)", "Roman-fit residual (%)", "Adjusted OGLE residual (%)")
        if variable
        else ("Flux relative to median (%)",)
    )
    heights = []
    for key in keys:
        heights += [0.6] + ([1.05] if variable else []) + [1.0] * len(phot[key])
    figsize = (14.5, 0.99 * sum(heights) + 1.8) if variable else (9.0, 0.78 * sum(heights) + 1.35)
    fig = plt.figure(figsize=figsize, layout="constrained")
    grid = fig.add_gridspec(len(heights), len(widths), height_ratios=heights, width_ratios=widths)
    row = 0
    for key in keys:
        target = targets[key]
        heading = fig.add_subplot(grid[row, :])
        heading.axis("off")
        heading.text(0, 0.1, target["name"], fontsize=12, weight="bold")
        row += 1
        time_axes = []
        if variable:
            label = fig.add_subplot(grid[row, 0])
            label.axis("off")
            label.text(0, 0.5, "Unadjusted OGLE\nI-band prediction", va="center", fontsize=10)
            reference = fig.add_subplot(grid[row, 1])
            _independent_ogle_plot(reference, key, target, fine)
            legend = fig.add_subplot(grid[row, 2:])
            legend.axis("off")
            handles, labels = reference.get_legend_handles_labels()
            legend.legend(handles, labels, loc="center left", fontsize=9, frameon=False)
            time_axes.append(reference)
            row += 1
        scatter = (
            original_scatter
            if key == group
            else more.loc[more.target == key].set_index("method")["scatter (%)"]
        )
        for i, (name, (flux, _)) in enumerate(phot[key].items()):
            label = fig.add_subplot(grid[row, 0])
            label.axis("off")
            method = name.replace(": ", ":\n").replace("with Roman's", "with\nRoman's")
            label.text(
                0,
                0.5,
                f"{method}\nScatter {scatter[name]:.2f} %",
                color="0.2",
                va="center",
                fontsize=9,
            )
            axes = [fig.add_subplot(grid[row, j]) for j in range(1, len(widths))]
            if i == 0:
                for ax, title in zip(axes, titles, strict=True):
                    ax.set_title(title, loc="left" if variable else "center", fontsize=10)
            _control_extraction_row(
                axes,
                key,
                name,
                flux,
                t,
                fine,
                roman_models.get(key, {}).get(name),
                ogle_fits[key].get(name),
            )
            if not variable:
                ax = axes[0]
                for n, index in exposure_indices.items():
                    ax.axvline(t[index], color="0.5", lw=0.8, ls=":", zorder=0)
                    if i == 0:
                        align, offset = exposure_label_positions[n]
                        ax.annotate(
                            str(n),
                            (t[index], 1),
                            xycoords=ax.get_xaxis_transform(),
                            xytext=(offset, 3),
                            textcoords="offset points",
                            ha=align,
                            fontsize=8,
                            color="0.25",
                        )
            time_axes.extend(axes)
            row += 1
        for ax in time_axes:
            _control_time_axis(ax, t)
            ax.set_xlim(t.min() - 0.09, t.max() + 0.09)
            ax.tick_params(labelsize=8, labelbottom=ax in axes)
            if ax.get_yticks().size:
                ax.locator_params(axis="y", nbins=4)
    handles = [
        Line2D([], [], color="0.3", ls="", marker=".", label="Roman measurements"),
        Line2D([], [], color="k", label="Fit to Roman F146" if variable else "Median baseline"),
    ]
    if variable:
        handles += [
            Line2D(
                [], [], color="#98501f", ls="--", label="OGLE template adjusted to each extraction"
            ),
            Patch(facecolor="0.89", label="Predicted event window"),
        ]
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), fontsize=10)
    title = {
        "constant": "Single stars (constant controls)",
        "binary": "Eclipsing binaries",
        "pulsator": "δ Scuti variables",
    }[group]
    fig.suptitle(f"{title} · UTC on 17 November 2026", fontsize=16)
    save(fig, f"9_{group}_report")
