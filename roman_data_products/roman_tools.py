"""Compare transit photometry on the same Roman F146 cutouts."""

import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

import faint_stars as fs
import roman_products as rp

SOURCE = Path(__file__).resolve().parent
CACHE = Path("cache")
TOOLS = CACHE / "tools"
FIELD = "lmc"
SEED = 704
EVENTS = ("Total", "Half", "Neighbor")
OVERSAMPLING = 4
PSF_RADIUS = 12
MAX_SECONDS = 3500


def psf_table(native, radius=PSF_RADIUS):
    """Sample the same (row, column) spline the faint-star notebook fits."""
    offset = np.arange(-radius * OVERSAMPLING, radius * OVERSAMPLING + 1) / OVERSAMPLING
    return native(offset, offset)


def positions(ex, xy):
    return np.array([xy @ matrix.T + offset for offset, matrix in ex["maps"]])


def load_lmc():
    """Use the search, color and light-curve caches from the faint-star notebook."""
    archive = rp.setup()
    fs.prepare_inputs(archive, FIELD)
    ex = fs.load_exposures(FIELD)
    deep = fs.deep_image(FIELD, ex)
    stars, found = fs.find_stars(FIELD, ex, deep, pd.read_csv(SOURCE / "lmc_gaia_dr4.csv"))
    exposures = pd.read_csv(SOURCE / "lmc_color_exposures.csv")
    for band in fs.FIELDS[FIELD]["color_bands"]:
        image = fs.color_image(archive, FIELD, band, ex, exposures)
        color = fs.add_color(FIELD, band, image, stars, found)
        for key, col in (("mag", band), ("snr", f"snr_{band}"), ("checked", f"checked_{band}")):
            stars[col] = color[key]
    injected, stars["twice"] = fs.completeness(FIELD, ex, found)
    lc = fs.light_curves(FIELD, ex, found, stars)
    stars = fs.noise(FIELD, ex, stars, lc)
    _, picks = fs.white_dwarf_like(
        FIELD,
        stars,
        pd.read_csv(SOURCE / "predicted_white_dwarfs.csv"),
        pd.read_csv(SOURCE / "predicted_white_dwarf_colors.csv"),
    )
    native = fs.roman_model(FIELD)[0]
    return SimpleNamespace(
        archive=archive,
        ex=ex,
        deep=deep,
        stars=stars,
        found=found,
        lc=lc,
        picks=picks,
        injected=injected,
        native=native,
        psf=psf_table(native),
    )


def transit_images(run):
    """Choose eligible exposures, then inject one of three event types into each."""
    ex, stars, lc = run.ex, run.stars, run.lc
    host = run.picks.star.to_numpy()
    blends = run.picks.blended.to_numpy()
    xy = stars[["x", "y"]].to_numpy()
    normal = rp.quiet_nanmedian(np.where(lc["lost"] <= fs.LOST_LIMIT, lc["flux"], np.nan), 0)
    neighbors = []
    for h in host[blends]:
        distance = np.linalg.norm(xy - xy[h], axis=1)
        candidates = np.flatnonzero((distance > 0) & (distance <= 5) & (normal > 0))
        if not candidates.size:
            raise ValueError(f"No eligible neighbor within 5 pixels of ({xy[h, 0]}, {xy[h, 1]}).")
        neighbors.append(candidates[np.argmax(normal[candidates])])
    neighbors = np.array(neighbors)
    eligible = np.flatnonzero(
        np.all(lc["lost"][:, np.r_[host, neighbors]] <= fs.LOST_LIMIT, axis=1)
    )
    rng = np.random.default_rng(SEED)
    selected = []
    for chunk in np.array_split(np.arange(len(ex["sci"])), 30):
        available = np.intersect1d(chunk, eligible)
        if selected:
            available = available[available >= selected[-1] + 3]
        if not len(available):
            raise ValueError("Could not assign one eligible event to every time interval.")
        selected.append(rng.choice(available))
    event = dict(
        zip(EVENTS, np.sort(rng.permutation(selected).reshape(3, 10), axis=1), strict=True)
    )
    modified = ex["sci"].copy()
    pos = positions(ex, xy)
    for name, target, loss in (
        ("Total", host, normal[host]),
        ("Half", host, normal[host] / 2),
        ("Neighbor", neighbors, normal[host[blends]]),
    ):
        if not np.all((loss > 0) & (loss <= normal[target])):
            raise ValueError(f"{name}: injection exceeds a star's available flux.")
        for i in event[name]:
            for j, amount in zip(target, loss, strict=True):
                render_star(modified[i], run.native, pos[i, j], -amount, ex["bad"][i])
    return SimpleNamespace(
        image=modified,
        event=event,
        host=host,
        blends=blends,
        neighbors=neighbors,
        normal=normal,
        xy=xy,
        pos=pos,
    )


def render_star(image, psf, xy, flux, bad):
    """Apply a change in flux on the native pixel grid."""
    x, y = xy
    h, w = image.shape
    cols = np.arange(max(0, round(x) - PSF_RADIUS), min(w, round(x) + PSF_RADIUS + 1))
    rows = np.arange(max(0, round(y) - PSF_RADIUS), min(h, round(y) + PSF_RADIUS + 1))
    box = np.ix_(rows, cols)
    image[box] += np.where(bad[box], 0, flux * psf(rows - y, cols - x))


def our_fit(ex, native, xy, starting_flux, usual, light, epochs, *, parallel=False):
    """Call the faint-star photometry on selected exposures with its original weights."""
    tasks = [(i, *xy.T, starting_flux, usual, light) for i in epochs]
    if parallel and rp.worker_count() > 1:
        with rp.process_pool(initializer=_initialize_fit, initargs=(ex, native)) as pool:
            result = list(pool.imap(fs._photometry, tasks))
    else:
        previous = fs._EX.copy()
        _initialize_fit(ex, native)
        try:
            result = [fs._photometry(task) for task in tasks]
        finally:
            fs._EX.clear()
            fs._EX.update(previous)
    if usual is None:
        return np.nan_to_num(rp.quiet_nanmedian(result, axis=0))
    return tuple(np.stack(values) for values in zip(*result, strict=True))


def _initialize_fit(ex, native):
    fs._EX.update(ex, native=native)


def aperture(ex, sci, pos):
    flux, error = rp.aperture_light_curves({"sci": sci, "err": ex["err"]}, pos, (3,), ex["bad"])
    return flux[0], error[0]


def relative(flux, error, original, scale=None):
    """Normalize to the median on original images, or add a difference flux to one."""
    reference = rp.quiet_nanmedian(original, 0)
    if scale is None:
        return flux / reference, error / reference
    return 1 + (flux - reference) / scale, error / scale


def sky_wcs(ex, epoch):
    """Use the fitted affine alignment with the reference tangent point."""
    ra, dec = ex["sky_origin"]
    ref = ex["reference_plane"]
    offset, transform = ex["maps"][epoch]
    matrix = transform @ ref[1:].T
    center = offset + transform @ ref[0]
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [ra, dec]
    wcs.wcs.crpix = center + 1  # FITS centers are one-based.
    wcs.wcs.cd = np.linalg.inv(matrix) / 3600
    return wcs


def checked_command(args, **kwargs):
    """Keep process logs and report elapsed time and peak RSS of the tool."""
    wrapper = """
import resource
import subprocess
import sys
import time

start = time.monotonic()
result = subprocess.run(sys.argv[2:], timeout=int(sys.argv[1]), check=False)
rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
if sys.platform != "darwin":
    rss *= 1024
print(f"{time.monotonic() - start:.2f} seconds; {rss / 2**20:.1f} MiB peak RSS", flush=True)
raise SystemExit(result.returncode)
"""
    log = kwargs.pop("log")
    with log.open("w") as stream:
        process = subprocess.run(
            [sys.executable, "-c", wrapper, str(MAX_SECONDS), *map(str, args)],
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
            **kwargs,
        )
    if process.returncode:
        raise RuntimeError(f"{args[0]} exited with status {process.returncode}. See {log}.")


def binary_input(root, arrays, values):
    """Write C-order little-endian doubles and their dimensions in TOML."""
    lines = [f"{key} = {json.dumps(value)}" for key, value in values.items()]
    lines.append("[shapes]")
    for key, array in arrays.items():
        np.asarray(array, dtype="<f8", order="C").tofile(root / f"{key}.bin")
        lines.append(f"{key} = {list(array.shape)}")
    (root / "input.toml").write_text("\n".join(lines) + "\n")


def crowdphot(ex, sci, psf, xy, flux, keep, name, *, wings=None, probe=None):
    """Run one forced or blind fit and return only the requested light curves."""
    CACHE.mkdir(exist_ok=True)
    tools = TOOLS.resolve()
    weight = np.zeros_like(ex["err"])
    np.divide(1, ex["err"] ** 2, out=weight, where=(~ex["bad"]) & (ex["err"] > 0))
    wcs = [sky_wcs(ex, i) for i in range(len(sci))]
    geometry = np.array([np.r_[w.wcs.crpix, w.wcs.cd.ravel()] for w in wcs])
    sky = wcs[0].all_pix2world(positions(ex, xy)[0], 0)
    with tempfile.TemporaryDirectory(dir=CACHE, prefix="crowdphot-") as tmp:
        root = Path(tmp).resolve()
        arrays = {"sci": sci, "weight": weight, "geometry": geometry, "stars": np.c_[sky, flux]}
        arrays.update(keep=np.asarray(keep, dtype=float), psf=psf)
        if wings is not None:
            arrays["wings"] = wings
        if probe is not None:
            arrays["probe"] = probe
        binary_input(
            root,
            arrays,
            {
                "sky_origin": list(ex["sky_origin"]),
                "oversampling": OVERSAMPLING,
                "mode": "detect" if wings is not None else "forced",
            },
        )
        env = dict(os.environ, JULIA_DEPOT_PATH=str(tools / "julia-depot"))
        options = [
            f"--project={tools / 'crowdphot-env'}",
            "--startup-file=no",
            f"--threads={rp._available_cpus()}",
        ]
        checked_command(
            [tools / "julia/bin/julia", *options, SOURCE / "run_crowdphot.jl", root],
            env=env,
            log=CACHE / f"{name}.log",
        )
        catalog = pd.read_csv(root / "catalog.csv")
        if wings is not None:
            catalog[["x", "y"]] = wcs[0].all_world2pix(catalog[["ra", "dec"]], 0)
            offset, matrix = ex["maps"][0]
            catalog[["x", "y"]] = (catalog[["x", "y"]].to_numpy() - offset) @ np.linalg.inv(
                matrix
            ).T
            return catalog
        forced = pd.read_csv(root / "forced.csv")
        dropped = pd.read_csv(root / "dropped.csv")
        result = []
        for key in ("flux", "flux_err"):
            table = forced.pivot(index="image", columns="initial_row", values=key)
            result.append(table.reindex(index=np.arange(1, len(sci) + 1), columns=keep + 1).values)
        if probe is not None:
            np.testing.assert_array_equal(np.loadtxt(root / "probe.csv", delimiter=","), probe)
            expected = positions(ex, xy)[forced.image.to_numpy() - 1, forced.initial_row - 1]
            np.testing.assert_allclose(forced[["x", "y"]], expected, atol=0.002, rtol=0)
        return (*result, dropped)


def dazzle_grid(psf):
    return SimpleNamespace(data=psf[None], oversampling=OVERSAMPLING, grid_xypos=[(0, 0)])


def dazzle_run(ex, sci, psf, xy, mjd, name, analyze=None):
    """Write the input FITS files, run the pinned script, then measure and discard images."""
    tools = TOOLS.resolve()
    sys.path.insert(0, str(tools / "Dazzle"))
    try:
        from dazzle import photometry
    finally:
        sys.path.pop(0)
    CACHE.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE, prefix="dazzle-") as tmp:
        root = Path(tmp).resolve()
        inputs = []
        for i, (image, error, bad, (start, end)) in enumerate(
            zip(sci, ex["err"], ex["bad"], mjd, strict=True)
        ):
            header = sky_wcs(ex, i).to_header()
            header["MJD-BEG"], header["MJD-END"] = start, end
            header["EXPTIME"], header["FILTER"] = (end - start) * 86400, "F146"
            path = root / f"exposure_{i:03}.fits"
            fits.HDUList(
                [
                    fits.PrimaryHDU(image, header),
                    fits.ImageHDU(np.where(bad, np.nan, error)),
                ]
            ).writeto(path)
            inputs.append(path)
        (root / "images.lst").write_text("\n".join(map(str, inputs)) + "\n")
        h, w = sci.shape[-2:]
        config = {
            "data_dir": str(root),
            "output_dir": str(root / "diff"),
            "image_list": str(root / "images.lst"),
            "input_xrange": [0, w],
            "input_yrange": [0, h],
            "image_splits": 1,
        }
        (root / "config.json").write_text(json.dumps(config))
        env = dict(os.environ, DAZZLE_PROCESSES="1", PYTHONDONTWRITEBYTECODE="1")
        checked_command(
            [
                sys.executable,
                tools / "Dazzle/tests/test_difference_images.py",
                root / "config.json",
            ],
            cwd=root,
            env=env,
            log=CACHE / f"{name}.log",
        )
        outputs = sorted((root / "diff_0_0").glob("d_*_exposure_*.fits"))
        if len(outputs) != len(inputs):
            raise ValueError(f"Dazzle wrote {len(outputs)} of {len(inputs)} difference images")
        images = [photometry.Image(path) for path in outputs]
        if [Path(im.source_file).name for im in images] != [p.name for p in inputs]:
            raise ValueError("Dazzle difference images are not in input exposure order.")
        # Dazzle writes full input-size images in native pixel coordinates.
        shifts = np.array([[im.dx_int + im.dx_sub, im.dy_int + im.dy_sub] for im in images])
        expected = positions(ex, xy)
        ref_pos = expected[0] - shifts[0]
        residual = np.linalg.norm(ref_pos + shifts[:, None, :] - expected, axis=-1)
        print(
            f"{name}: Dazzle position differences from affine alignment, "
            f"median {np.median(residual):.4f} px, maximum {np.max(residual):.4f} px"
        )
        if name.startswith("synthetic"):
            np.testing.assert_array_less(residual, 0.06)
        grid = dazzle_grid(psf)
        curves = []
        # Use the same affine positions as the other light curves, even though
        # Dazzle's reference construction can only model shifts.
        for j, p in enumerate(xy):
            samples = [
                difference_stamp(im.data, im.inv_var, native - p)
                for im, native in zip(images, expected[:, j], strict=True)
            ]
            fitter = photometry.StackFitter(samples, grid, p, 3, fit_radius=3, swap_axes=False)
            curves.append(
                photometry.photometry_stack(
                    samples,
                    grid,
                    p,
                    aperture_radius=3,
                    normalize="none",
                    fitter=fitter,
                )
            )
        out = [np.column_stack([curve[key] for curve in curves]) for key in ("flux", "err_flux")]
        return (*out, None if analyze is None else analyze(photometry, images, grid, xy, ex))


DUMO_EPOCHS = np.array(
    sorted(
        [
            *range(1, 7),
            *range(88, 93),
            *range(100, 105),
            20,
            40,
            60,
            120,
            140,
            160,
            180,
            200,
        ]
    )
)
JUMP = int(rp.PIXEL_FLAGS.JUMP_DET)


def read_dumo(archive, exposures):
    """Cache one cutout per completed read and combine them into dumo.npz."""
    path = CACHE / "dumo.npz"
    parts = CACHE / "dumo"
    if path.exists():
        with np.load(path) as saved:
            stored = saved["exposure"]
            if np.isin(exposures, stored).all():
                rows = pd.Index(stored).get_indexer(exposures)
                return saved["dumo"][rows]
            parts.mkdir(exist_ok=True)
            for n, image in zip(stored, saved["dumo"], strict=True):
                np.save(parts / f"{n:03}.npy", image)
    parts.mkdir(exist_ok=True)
    with np.load(CACHE / "stamps.npz") as stamps:
        x0, y0 = stamps["x0"], stamps["y0"]

    def read(n):
        part = parts / f"{n:03}.npy"
        if not part.exists():
            x, y = x0[n - 1], y0[n - 1]
            size = 2 * rp.HALF + 1
            name = rp.SERIES.format(level="L2", n=n) + "_cal.asdf"
            with rp.open_asdf(archive, name) as cal:
                data = np.array(cal["dumo"][y : y + size, x : x + size])
            with fs._atomic_output(part) as tmp:
                np.save(tmp, data)
        return np.load(part)

    with ThreadPoolExecutor(min(4, rp.worker_count())) as pool:
        result = np.stack(list(pool.map(read, exposures)))
    with fs._atomic_output(path) as tmp:
        np.savez_compressed(tmp, exposure=exposures, dumo=result)
    for n in exposures:
        (parts / f"{n:03}.npy").unlink()
    if not any(parts.iterdir()):
        parts.rmdir()
    return result


def uniform_delta(data, err, dq, dumo):
    """Apply CrowdPhot's pinned defaults, taking the finite median of the cutout."""
    added = np.where(np.isfinite(dumo) & ((dq & rp.SATURATED) == 0), dumo, 0).astype("f4")
    median = rp.quiet_nanmedian(np.where(np.isfinite(data), data, np.nan), axis=(1, 2))
    signal = data - median[:, None, None]
    signal = np.where(np.isfinite(signal), np.maximum(signal, 0), 0)
    keep = (err > 0) & (np.abs(added) <= 5 * np.hypot(err, 0.2 * signal))
    clipped = np.where(((dq & JUMP) != 0) & ~keep, 0, added)
    return added, clipped


def baseline_curves(run, trial):
    """Compute the usual neighbor fluxes and reuse the original faint-star light curves."""
    ex, hosts = run.ex, trial.host
    start, light = run.stars.flux.to_numpy(), run.found["light"]
    usual = usual_flux(run, trial)
    original, original_error = [run.lc[key][:, hosts].copy() for key in ("flux", "error")]
    valid = run.lc["lost"][:, hosts] <= fs.LOST_LIMIT
    original[~valid], original_error[~valid] = np.nan, np.nan
    modified = original.copy()
    epochs = np.sort(np.concatenate(list(trial.event.values())))
    result, _, _ = our_fit(
        dict(ex, sci=trial.image),
        run.native,
        trial.xy,
        start,
        usual,
        light,
        epochs,
        parallel=True,
    )
    modified[epochs] = np.where(valid[epochs], result[:, hosts], np.nan)
    aper_original, aper_err = aperture(ex, ex["sci"], trial.pos[:, hosts])
    aper_modified, _ = aperture(ex, trial.image, trial.pos[:, hosts])
    return {
        "Aperture": (
            *relative(aper_original, aper_err, aper_original),
            relative(aper_modified, aper_err, aper_original)[0],
        ),
        "Our fit": (
            *relative(original, original_error, original),
            relative(modified, original_error, original)[0],
        ),
    }


def usual_flux(run, trial):
    ex, light = run.ex, run.found["light"]
    start = run.stars.flux.to_numpy()
    usual_path = CACHE / "public_tools_usual.npz"
    if usual_path.exists():
        with np.load(usual_path) as saved:
            valid = str(saved["settings"]) == str(run.lc["settings"])
            usual = saved["usual"] if valid else None
    else:
        usual = None
    if usual is None:
        usual = our_fit(
            ex,
            run.native,
            trial.xy,
            start,
            None,
            light,
            range(len(ex["sci"])),
            parallel=True,
        )
        with fs._atomic_output(usual_path) as tmp:
            np.savez_compressed(tmp, settings=run.lc["settings"], usual=usual)
    return usual


def dumo_results(run, trial, exposures=DUMO_EPOCHS):
    """Re-fit the search white dwarf, catalog comparisons and seven sample stars."""
    j = exposures - 1
    usual = usual_flux(run, trial)
    dumo = read_dumo(run.archive, exposures)
    rows = pd.read_parquet(CACHE / fs.FIELDS[FIELD]["rows"])
    catalog = rp.catalog_light_curves(rows)
    with np.load(CACHE / "stamps.npz") as stamps:
        data, err, dq = (stamps[k][j] for k in ("sci", "err", "dq"))
        x0, y0 = stamps["x0"], stamps["y0"]
        positions_ = rp.star_positions(catalog, {"x0": x0, "y0": y0})
        middle = len(catalog["stems"]) // 2
        # Search_light_curve always picks neighbors from its middle catalog. If
        # that exposure is outside this subset, include its untouched cutout
        # only as a reference and remove its measurement from the statistics.
        reference = {k: stamps[k][middle] for k in ("sci", "err", "dq")}
    included = j[len(j) // 2] == middle
    indices = j if included else np.insert(j, len(j) // 2, middle)
    keep = np.ones(len(indices), dtype=bool)
    if not included:
        keep[len(j) // 2] = False
    search_catalog = dict(
        catalog, stems=[catalog["stems"][i] for i in indices], mjd=catalog["mjd"][indices]
    )
    model = rp.ImagePSF(run.psf, oversampling=OVERSAMPLING)
    added, clipped = uniform_delta(data, err, dq, dumo)
    ex = run.ex
    subsample = {
        "err": ex["err"][j],
        "bad": ex["bad"][j],
        "maps": [ex["maps"][i] for i in j],
    }
    variants = ["Pipeline", "Add dumo", "Clip jumps"]
    wd_curve, host_scatter, comp_scatter = [], [], []
    for image in (data, data + added, data + clipped):
        subset = {"sci": image, "err": err, "dq": dq}
        if included:
            search_images = subset.copy()
        else:
            search_images = {
                key: np.insert(values, len(j) // 2, reference[key], axis=0)
                for key, values in subset.items()
            }
        search_images.update(x0=x0[indices], y0=y0[indices])
        with tempfile.TemporaryDirectory(dir=CACHE, prefix="wd-search-") as tmp:
            previous = rp.CACHE
            rp.CACHE = Path(tmp)
            try:
                search = rp.search_light_curve(
                    rows, search_catalog, search_images, positions_[indices], model
                )
            finally:
                rp.CACHE = previous
        wd = search["curve"].flux.to_numpy()[keep]
        wd_curve.append(100 * (wd / np.nanmedian(wd) - 1))
        comp, _ = rp.psf_light_curves(subset, positions_[j, 1:], model)
        comp_scatter.append(100 * rp.robust_scatter(comp, axis=0) / rp.quiet_nanmedian(comp, 0))
        flux, _, lost = our_fit(
            dict(subsample, sci=np.where(subsample["bad"], 0, image)),
            run.native,
            trial.xy,
            run.stars.flux.to_numpy(),
            usual,
            run.found["light"],
            range(len(j)),
            parallel=True,
        )
        faint = np.where(lost[:, trial.host] <= fs.LOST_LIMIT, flux[:, trial.host], np.nan)
        host_scatter.append(100 * fs.scatter(faint, axis=0) / rp.quiet_nanmedian(faint, 0))
    comp_scatter = np.asarray(comp_scatter)
    binned = []
    edges = (18, 19, 20, 21, 22, 22.5)
    for lo, hi in pairwise(edges):
        stars = catalog["stars"].mag.iloc[1:].between(lo, hi)
        binned.append(
            [
                f"{lo:g}–{hi:g}",
                int(stars.sum()),
                *rp.quiet_nanmedian(comp_scatter[:, stars], axis=1),
            ]
        )
    flags, core = {}, None
    for n in (3, 90, 102):
        i = np.flatnonzero(exposures == n)[0]
        x, y = np.rint(positions_[n - 1, 0]).astype(int)
        box = np.s_[y - 2 : y + 3, x - 2 : x + 3]
        jump = (dq[i][box] & JUMP) != 0
        flags[n] = int(jump.sum())
        if n == 3:
            core = (data[i][box], jump)
    # Inspect the strongest positive rejected jump in usable, faint-background pixels.
    median = np.nanmedian(data, axis=(1, 2), keepdims=True)
    candidate = np.where(
        (added > 0) & (clipped == 0) & ~subsample["bad"] & (np.abs(data - median) < 3 * err),
        added / err,
        -np.inf,
    )
    candidate[:, :4] = candidate[:, -4:] = -np.inf
    candidate[:, :, :4] = candidate[:, :, -4:] = -np.inf
    i, y, x = np.unravel_index(np.argmax(candidate), candidate.shape)
    if not np.isfinite(candidate[i, y, x]):
        raise ValueError("No usable rejected jump in the cutouts.")
    box = np.s_[i, y - 3 : y + 4, x - 3 : x + 4]
    return {
        "variants": variants,
        "exposure": exposures,
        "wd": wd_curve,
        "wd_scatter": rp.robust_scatter(wd_curve, axis=1),
        "host_scatter": host_scatter,
        "bins": binned,
        "flags": flags,
        "core": core,
        "cosmic": (int(exposures[i]), int(x), int(y), data[box], added[box], clipped[box]),
    }


def crowdphot_results(run, trial):
    import asdf

    ex = run.ex
    start = run.stars.flux.to_numpy()
    base, error, dropped_base = crowdphot(
        ex,
        ex["sci"],
        run.psf,
        trial.xy,
        start,
        trial.host,
        "crowdphot-original",
    )
    changed, _, dropped_trial = crowdphot(
        ex,
        trial.image,
        run.psf,
        trial.xy,
        start,
        trial.host,
        "crowdphot-transits",
    )
    fit = (*relative(base, error, base), relative(changed, error, base)[0])
    with asdf.open(CACHE / fs.FIELDS[FIELD]["psf"], memmap=False) as doc:
        wings = np.array(doc["roman"]["extended_psf"])
    none = np.empty(0)
    blind = crowdphot(ex, ex["sci"], run.psf, trial.xy, start, none, "crowdphot-blind", wings=wings)
    images, err, x, y, mag = fs.completeness_images(
        1,
        fs.FIELDS[FIELD]["injected_mags"],
        ex["sci"],
        ex["err"],
        ex["bad"],
        ex["maps"],
        run.native,
    )
    injected = run.injected.iloc[: len(x)]
    np.testing.assert_array_equal(injected[["x", "y", "mag"]], np.c_[x, y, mag])
    found = crowdphot(
        dict(ex, err=err),
        images,
        run.psf,
        trial.xy,
        start,
        none,
        "crowdphot-completeness",
        wings=wings,
    )
    del images, err
    found["mag"] = fs.magnitude(found.flux)
    distance, fitted = fs.injection_match(found, np.c_[x, y])
    recovered = (distance < 0.75) & (np.abs(fitted - mag) < 0.5)
    recovery = []
    for low in range(21, 27):
        use = (mag >= low) & (mag < low + 1)
        recovery.append(
            [
                low,
                int(use.sum()),
                float(100 * injected.found.to_numpy()[use].mean()),
                float(100 * recovered[use].mean()),
            ]
        )
    blind["mag"] = fs.magnitude(blind.flux.to_numpy())
    blind["bright_area"] = fs.inside(run.found["bright"], blind.x, blind.y)
    blind["saturated"], blind["point_like"] = False, True
    for band in fs.FIELDS[FIELD]["color_bands"]:
        blind[f"checked_{band}"], blind[f"snr_{band}"] = False, np.nan
    spikes = fs.spike_table(
        FIELD,
        (
            ("Our search", run.stars),
            ("CrowdPhot", blind),
            ("CrowdPhot, spike ratio ≤ 1", blind[~(blind.spike_ratio > 1)]),
        ),
    )
    return {
        "fit": fit,
        "dropped": [dropped_base.to_dict("records"), dropped_trial.to_dict("records")],
        "recovery": recovery,
        "spikes": spikes.to_dict("list"),
        "blind": blind[["x", "y", "mag"]].to_numpy(),
    }


def dazzle_results(run, trial):
    """Use the same images and PSF for the light curves and difference-image positions."""
    ex = run.ex
    rows = pd.read_parquet(
        CACHE / fs.FIELDS[FIELD]["rows"], columns=["stem", "start_time", "end_time"]
    )
    times = rows.groupby("stem").first().loc[ex["stems"]]
    from astropy.time import Time

    mjd = np.column_stack([Time(times[k].astype(str).tolist()).mjd for k in times])
    xy = trial.xy[np.r_[trial.host, trial.neighbors]]
    base, error, _ = dazzle_run(ex, ex["sci"], run.psf, xy, mjd, "dazzle-original")
    changed, _, localization = dazzle_run(
        ex,
        trial.image,
        run.psf,
        xy,
        mjd,
        "dazzle-transits",
        lambda *args: localize(*args, trial),
    )
    n = len(trial.host)
    scale = trial.normal[trial.host]
    fit = (
        *relative(base[:, :n], error[:, :n], base[:, :n], scale),
        relative(changed[:, :n], error[:, :n], base[:, :n], scale)[0],
    )
    return {"fit": fit, "localization": localization}


def localize(photometry, images, grid, ref_pos, ex, trial):
    """Fit equally centered searches to registered single images and bootstrap means."""
    from scipy.ndimage import map_coordinates

    rng = np.random.default_rng(SEED)
    result = []
    for j, host in enumerate(ref_pos[: len(trial.host)][trial.blends]):
        neighbor = ref_pos[len(trial.host) + j]
        midpoint = (host + neighbor) / 2
        radius = np.linalg.norm(host - neighbor) / 2 + 1
        origin = np.rint(midpoint).astype(int) - 10
        a, b = np.indices((21, 21), dtype=float) + origin[:, None, None]

        for event in ("Total", "Neighbor"):
            stamps, variances = [], []
            for i in trial.event[event]:
                im = images[i]
                shift, matrix = ex["maps"][i]
                coords = np.einsum("ij,jxy->ixy", matrix, np.stack([a, b])) + shift[:, None, None]
                good = im.inv_var > 0
                # Interpolate the variance with squared bilinear weights.
                x, y = (np.floor(c).astype(int) for c in coords)
                u, v = coords[0] - x, coords[1] - y
                variance = np.zeros(a.shape)
                for dx, dy, factor in (
                    (0, 0, (1 - u) * (1 - v)),
                    (1, 0, u * (1 - v)),
                    (0, 1, (1 - u) * v),
                    (1, 1, u * v),
                ):
                    weight = im.inv_var[x + dx, y + dy]
                    variance += np.divide(
                        factor**2, weight, out=np.zeros_like(factor), where=weight > 0
                    )
                coverage = map_coordinates(good.astype(float), coords, order=1)
                stamps.append(
                    np.where(coverage > 0.999, map_coordinates(im.data, coords, order=1), np.nan)
                )
                variances.append(np.where(coverage > 0.999, variance, np.nan))
            stamps, variances = np.asarray(stamps), np.asarray(variances)
            mean, weight = average_difference(stamps, variances)
            center = signed_fit(
                photometry, [difference_stamp(mean, weight)], grid, midpoint - origin, radius
            )
            center["position"] += origin
            samples = []
            for selected in rng.integers(0, len(stamps), size=(200, len(stamps))):
                image, ivar = average_difference(stamps[selected], variances[selected])
                fitted = signed_fit(
                    photometry, [difference_stamp(image, ivar)], grid, midpoint - origin, radius
                )
                samples.append(fitted["position"] + origin)
            # Single-exposure fits use native pixels, with the same search center and extent.
            singles = []
            for i in trial.event[event]:
                shift, matrix = ex["maps"][i]
                sample = difference_stamp(
                    images[i].data, images[i].inv_var, shift + matrix @ midpoint - midpoint
                )
                singles.append(signed_fit(photometry, [sample], grid, midpoint, radius))
            result.append(
                {
                    "event": event,
                    "host": host,
                    "neighbor": neighbor,
                    "origin": origin,
                    "mean": mean,
                    "center": center,
                    "bootstrap": np.asarray(samples),
                    "singles": singles,
                }
            )
    return result


def difference_stamp(data, weight, shift=(0.0, 0.0)):
    return SimpleNamespace(
        data=data, inv_var=weight, dx_int=0, dy_int=0, dx_sub=shift[0], dy_sub=shift[1]
    )


def average_difference(stamps, variances):
    """Average the available registered pixels and propagate their variances."""
    valid = np.isfinite(stamps) & np.isfinite(variances) & (variances > 0)
    n = valid.sum(0)
    total_var = np.where(valid, variances, 0).sum(0)
    mean, weight = np.zeros(n.shape), np.zeros(n.shape)
    np.divide(np.where(valid, stamps, 0).sum(0), n, out=mean, where=n > 0)
    np.divide(n**2, total_var, out=weight, where=total_var > 0)
    return mean, weight


def signed_fit(photometry, images, grid, midpoint, radius):
    """Seed fit_star from the strongest negative PSF response in a common search box."""
    fitter = photometry.StackFitter(images, grid, midpoint, 3, fit_radius=3, swap_axes=False)
    offsets = np.linspace(-radius, radius, 2 * int(np.ceil(radius / 0.5)) + 1)
    best, seed = 0, None
    for dx in offsets:
        for dy in offsets:
            candidate = midpoint + [dx, dy]
            data, weight, psf, _, _, _ = fitter.stamps(candidate)
            norm = np.sqrt(np.sum(psf**2 * weight))
            if norm > 0:
                score = np.sum(psf * data * weight) / norm
                if score < best:
                    best, seed = score, candidate
    if seed is not None:
        fit = photometry.fit_star(
            images,
            grid,
            seed,
            fit_radius=3,
            search=0,
            swap_axes=False,
            clip=None,
        )
        xy, flux = fit["position"], float(fit["flux"][0])
        if flux < 0 and np.all(np.abs(xy - midpoint) <= radius):
            return {"position": xy, "flux": flux}
    return {"position": np.full(2, np.nan), "flux": np.nan}


def measure(methods, trial, labels):
    rows = []
    for method, curves in methods.items():
        original, errors, modified = map(np.asarray, curves)
        sigma = fs.scatter(original, axis=0)
        false = np.sum(original < 1 - 5 * sigma, axis=0)
        total, half, neighbor = (modified[trial.event[name]] for name in EVENTS)
        depths = [100 * rp.quiet_nanmedian(1 - data, 0) for data in (total, half, neighbor)]
        rates = [100 * np.mean(data < 1 - 5 * sigma, 0) for data in (total, half)]
        values = np.array(
            [
                100 * sigma,
                sigma / rp.quiet_nanmedian(errors, 0),
                *depths[:2],
                *rates,
                false,
                depths[2],
            ]
        )
        values[-1, ~trial.blends] = np.nan
        for name, v in zip(labels, values.T, strict=True):
            rows.append([method, name, *v])
    return pd.DataFrame(
        rows,
        columns=[
            "Method",
            "F146",
            "Scatter (%)",
            "Scatter ÷ error",
            "Total depth (%)",
            "Half depth (%)",
            "Total >5σ (%)",
            "Half >5σ (%)",
            "Uninjected >5σ",
            "Neighbor dip (%)",
        ],
    )


def trial_signature(run, trial):
    """Identify inputs, measured hosts and all selected events for a comparison."""
    return {
        "inputs": [list(key) for key in run.ex["input_keys"]],
        "light_curve_settings": sha256(str(run.lc["settings"]).encode()).hexdigest(),
        "host_positions": trial.xy[trial.host].round(6).tolist(),
        "neighbor_positions": trial.xy[trial.neighbors].round(6).tolist(),
        "f146": run.picks.mag.round(6).tolist(),
        "blends": trial.blends.tolist(),
        "close_blend": int(close_blend(trial)[0]),
        "event_exposures": {name: (epochs + 1).tolist() for name, epochs in trial.event.items()},
    }


def result_file(name, *, saved):
    if saved:
        return SOURCE / "tool_results" / f"{name}.json.gz"
    return CACHE / f"public_tools_{name}.json.gz"


def read_result(path):
    import gzip

    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return {}


def tool_availability():
    return {
        "crowdphot": (TOOLS / "julia/bin/julia").is_file(),
        "dazzle": (TOOLS / "Dazzle/dazzle").is_dir(),
    }


def prepare_comparison(*, full_dumo=False):
    """Choose current inputs or a coherent saved comparison for all four methods."""
    available = tool_availability()
    names = ("baseline", *available)
    archived = {name: read_result(result_file(name, saved=True)).get("trial") for name in names}
    coherent = archived["baseline"] and all(
        key == archived["baseline"] for key in archived.values()
    )
    fresh = {name: read_result(result_file(name, saved=False)).get("trial") for name in names}
    # A reader with no local tool results can view the complete saved comparison
    # without rebuilding old input caches just to check its signature.
    if coherent and not full_dumo and not all(available.values()) and not any(fresh.values()):
        print("Showing the saved LMC comparison with its measured host labels and event exposures.")
        return None, None, archived["baseline"], True
    run = load_lmc()
    trial = transit_images(run)
    key = trial_signature(run, trial)
    missing = any(
        not installed and key not in (fresh[name], archived[name])
        for name, installed in available.items()
    )
    if missing and coherent:
        print("Showing the saved LMC comparison with its measured host labels and event exposures.")
        return run, trial, archived["baseline"], True
    return run, trial, key, False


def result(name, signature, make, *, available=True, refresh=False, saved_only=False):
    """Prefer matching fresh and saved results, in that order."""
    import gzip

    if not (refresh and available and not saved_only):
        for saved in (True,) if saved_only else (False, True):
            entry = read_result(result_file(name, saved=saved))
            if entry.get("trial") == signature and entry:
                print(f"{name}: using {'saved' if saved else 'fresh'} result")
                return entry["result"]
            if entry:
                print(
                    f"{name}: {'saved' if saved else 'fresh'} result has different inputs, hosts or events"
                )
    if not available or saved_only:
        raise ValueError(f"{name}: install the tool to measure these inputs and events.")
    value = make()
    with (
        fs._atomic_output(result_file(name, saved=False)) as tmp,
        gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as stream,
    ):
        json.dump({"trial": signature, "result": value}, stream, default=lambda x: x.tolist())
    print(f"{name}: measured now")
    return value


def show_saved_figure(name):
    from shutil import copyfile

    from IPython.display import Image, display

    filename = f"{name}.png"
    rp.FIGURES.mkdir(exist_ok=True)
    path = rp.FIGURES / filename
    copyfile(SOURCE / "tool_results" / filename, path)
    display(Image(filename=str(path)))


EVENT_COLORS = {"Total": "tab:blue", "Half": "tab:green", "Neighbor": "tab:orange"}


def figure_path(fig, name):
    rp.FIGURES.mkdir(exist_ok=True)
    fig.savefig(rp.FIGURES / f"{name}.png", dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt

    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def close_blend(trial):
    """The blended sample with the smaller host–neighbor separation."""
    hosts = trial.host[trial.blends]
    distance = np.linalg.norm(trial.xy[hosts] - trial.xy[trial.neighbors], axis=1)
    j = int(np.argmin(distance))
    return np.flatnonzero(trial.blends)[j], int(trial.neighbors[j])


def cutout(image, center, half):
    x, y = np.rint(center).astype(int)
    return image[y - half : y + half + 1, x - half : x + half + 1], (x - half, y - half)


def marks(ax, host, neighbor):
    from matplotlib import patheffects

    for xy, marker, color, name in (
        (host, "o", "#008bd0", "Host"),
        (neighbor, "s", "#d22776", "Neighbor"),
    ):
        (line,) = ax.plot(
            *xy, marker=marker, mfc="none", mec=color, mew=1.5, ls="none", ms=9, label=name
        )
        line.set_path_effects([patheffects.withStroke(linewidth=3, foreground="white")])


def light_curve(ax, curves, event):
    original, _, modified = curves
    exposure = np.arange(1, len(original) + 1)
    ax.plot(exposure, 100 * original, ".", c="0.55", ms=3, label="Original")
    for name, i in event.items():
        ax.plot(exposure[i], 100 * modified[i], "o", ms=4, c=EVENT_COLORS[name], label=name)
    ax.axhline(100, color=".6", lw=0.65)


def figure_transits(run, trial, fit):
    import matplotlib.pyplot as plt

    j, neighbor = close_blend(trial)
    host = trial.host[j]
    ep = [trial.event["Total"][0], trial.event["Total"][0], trial.event["Neighbor"][0]]
    fit = {"Aperture": tuple(map(np.asarray, fit["Aperture"]))}
    stamps = [
        cutout(image[i], trial.pos[i, host], 6)
        for i, image in zip(ep, (run.ex["sci"], trial.image, trial.image), strict=True)
    ]
    vmax = np.nanpercentile([im for im, _ in stamps], 99.4)
    vmin = np.nanpercentile([im for im, _ in stamps], 5)
    fig = plt.figure(figsize=(10, 5.5), layout="constrained")
    spec = fig.add_gridspec(2, 3, height_ratios=(1.25, 1))
    for k, ((im, origin), epoch, title) in enumerate(
        zip(
            stamps,
            ep,
            ("Original", "Total transit", "Neighbor eclipse"),
            strict=True,
        )
    ):
        ax = fig.add_subplot(spec[0, k])
        pic = ax.imshow(im, origin="lower", vmin=vmin, vmax=vmax, cmap="viridis")
        marks(ax, trial.pos[epoch, host] - origin, trial.pos[epoch, neighbor] - origin)
        ax.set_title(f"{title} · exposure {epoch + 1}")
        ax.set(xticks=[], yticks=[])
        if k == 0:
            ax.legend(loc="lower left", fontsize=8)
        if k == 2:
            fig.colorbar(pic, ax=ax, label="DN/s", shrink=0.8)
    ax = fig.add_subplot(spec[1, :])
    light_curve(ax, [v[:, j] for v in fit["Aperture"]], trial.event)
    ax.set(xlabel="Exposure", ylabel="Aperture flux (%)")
    ax.legend(ncol=4, fontsize=8)
    fig.suptitle(f"LMC F146 {run.picks.mag.iloc[j]:.2f}")
    figure_path(fig, "1_transit_injections")


def figure_dumo(data):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(10, 6), layout="constrained")
    spec = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(spec[0, 0])
    im, jump = data["core"]
    ax.imshow(im, origin="lower", cmap="magma")
    for y, x in np.argwhere(jump):
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, ec="cyan", fc="none", lw=0.9))
    ax.set(title="White dwarf · exposure 3", xticks=[], yticks=[], xlabel="Cyan: jump flag")
    n, _, _, before, delta, clipped = data["cosmic"]
    before, delta, clipped = map(np.asarray, (before, delta, clipped))
    for k, (name, image) in enumerate(
        (("Add dumo", before + delta), ("Clip jumps", before + clipped)), 1
    ):
        ax = fig.add_subplot(spec[0, k])
        ax.imshow(
            image,
            origin="lower",
            cmap="magma",
            vmin=np.nanmin(before),
            vmax=np.nanmax(before + delta),
        )
        ax.add_patch(Rectangle((2.5, 2.5), 1, 1, ec="cyan", fc="none", lw=0.9))
        ax.set(title=f"{name} · exposure {n}", xticks=[], yticks=[])
    ax = fig.add_subplot(spec[1, :])
    exposure = np.asarray(data["exposure"])
    for label, flux in zip(data["variants"], data["wd"], strict=True):
        plotted = np.full(exposure[-1], np.nan)
        plotted[exposure - 1] = flux
        ax.plot(np.arange(1, exposure[-1] + 1), plotted, ".-", lw=0.7, ms=5, label=label)
    for n in (3, 90):
        ax.axvline(n, color=".65", lw=0.7, ls=":", zorder=0)
    ax.set(xlabel="Exposure", ylabel="White dwarf flux change (%)")
    ax.legend(ncol=3)
    figure_path(fig, "2_dumo")


def figure_crowdphot(run, data):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    rec = np.asarray(data["recovery"])
    for c, label in enumerate(("Our search", "CrowdPhot"), 2):
        axes[0].plot(rec[:, 0] + 0.5, rec[:, c], ".-", label=label)
    axes[0].set(
        xlabel="Injected F146 magnitude",
        ylabel="Recovered (%)",
        ylim=(-3, 103),
        xticks=rec[:, 0] + 0.5,
        xticklabels=[f"{n:g}–{n + 1:g}" for n in rec[:, 0]],
    )
    axes[0].legend()
    (x, y), _ = fs.FIELDS[FIELD]["spikes"]
    dx, dy = fs._reference_stamp_offset(FIELD)
    c = (round(x + dx), round(y + dy))
    y0, y1 = max(0, c[1] - 78), min(run.deep["mean"].shape[0] // 2 - 1, c[1] + 78)
    x0, x1 = c[0] - 78, c[0] + 78
    im = run.deep["mean"][2 * y0 : 2 * y1, 2 * x0 : 2 * x1]
    from matplotlib.colors import AsinhNorm

    norm = AsinhNorm(vmin=np.nanpercentile(im, 10), vmax=np.nanpercentile(im, 99.9))
    catalogs = [run.stars[["x", "y", "mag"]].to_numpy(), np.asarray(data["blind"])]
    for ax, stars, title in zip(axes[1:], catalogs, ("Our search", "CrowdPhot"), strict=True):
        ax.imshow(im, origin="lower", extent=(x0, x1, y0, y1), cmap="gray", norm=norm)
        ax.scatter(stars[:, 0], stars[:, 1], s=6, ec="cyan", fc="none", lw=0.55, alpha=0.6)
        ax.set(xlim=(x0, x1), ylim=(y0, y1), title=title, xlabel="Reference x (pixels)")
    axes[1].set_ylabel("Reference y (pixels)")
    figure_path(fig, "3_crowdphot")


def quantile(values, percent):
    values = np.asarray(values)
    return (
        np.percentile(values[np.isfinite(values)], percent) if np.isfinite(values).any() else np.nan
    )


def position_table(data, labels):
    labels = tuple(labels)
    rows = []
    for k, row in enumerate(data["localization"]):
        center = np.asarray(row["center"]["position"])
        host, neighbor = np.asarray(row["host"]), np.asarray(row["neighbor"])
        samples = np.asarray(row["bootstrap"])
        ds = np.linalg.norm(samples - center, axis=1)
        valid = np.isfinite(samples).all(axis=1)
        target, alternate = (host, neighbor) if row["event"] == "Total" else (neighbor, host)
        assigned = np.linalg.norm(samples - target, axis=1) < np.linalg.norm(
            samples - alternate, axis=1
        )
        single = row["singles"]
        xy = np.array([fit["position"] for fit in single])
        toward_host = np.linalg.norm(xy - host, axis=1) < np.linalg.norm(xy - neighbor, axis=1)
        correct = toward_host if row["event"] == "Total" else ~toward_host
        usable = np.array([fit["flux"] < 0 for fit in single])
        rows.append(
            [
                labels[k // 2],
                row["event"],
                np.linalg.norm(center - host),
                np.linalg.norm(center - neighbor),
                quantile(ds, 68),
                int(valid.sum()),
                int(np.sum(assigned & valid)),
                int(np.sum(correct & usable)),
            ]
        )
    return pd.DataFrame(
        rows,
        columns=[
            "F146",
            "Event",
            "From host (px)",
            "From neighbor (px)",
            "68% bootstrap radius (px)",
            "Negative bootstrap fits / 200",
            "Closer to injected source / 200",
            "Correct single fits / 10",
        ],
    )


def figure_dazzle(signature, data):
    import matplotlib.pyplot as plt
    from matplotlib import patheffects

    j = signature["close_blend"]
    offset = sum(signature["blends"][:j])
    rows = data["localization"][2 * offset : 2 * offset + 2]
    limit = np.nanpercentile(np.abs([r["mean"] for r in rows]), 99)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    for ax, row in zip(axes, rows, strict=True):
        origin = np.asarray(row["origin"])
        image = np.asarray(row["mean"]).T
        x0, y0 = origin - 0.5
        pic = ax.imshow(
            image,
            origin="lower",
            vmin=-limit,
            vmax=limit,
            cmap="RdBu_r",
            extent=(x0, x0 + image.shape[1], y0, y0 + image.shape[0]),
        )
        marks(ax, row["host"], row["neighbor"])
        xy = row["center"]["position"]
        (fit,) = ax.plot(*xy, "x", color="black", ms=7, label="Fit")
        fit.set_path_effects([patheffects.withStroke(linewidth=2.5, foreground="white")])
        ax.set(
            title=row["event"],
            xlabel="Reference x (pixels)",
            ylabel="Reference y (pixels)",
            xlim=(x0 + 5, x0 + 16),
            ylim=(y0 + 5, y0 + 16),
        )
    axes[0].legend(loc="upper left", fontsize=8)
    fig.colorbar(pic, ax=axes, label="Difference (DN/s)", shrink=0.7)
    fig.suptitle(f"LMC F146 {signature['f146'][j]:.2f}")
    figure_path(fig, "4_dazzle_positions")


def summary(signature, baseline, crowd, dazzle):
    import matplotlib.pyplot as plt

    fits = dict(baseline, CrowdPhot=crowd["fit"], Dazzle=dazzle["fit"])
    j = signature["close_blend"]
    events = {
        name: np.asarray(exposures) - 1 for name, exposures in signature["event_exposures"].items()
    }
    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True, sharey=True, layout="constrained")
    for ax, (method, curves) in zip(axes, fits.items(), strict=True):
        light_curve(ax, [np.asarray(v)[:, j] for v in curves], events)
        ax.set_title(method, loc="left", fontsize=10)
    axes[0].legend(ncol=4, fontsize=8)
    axes[-1].set_xlabel("Exposure")
    fig.supylabel("Flux (% of normal)")
    fig.suptitle(f"LMC F146 {signature['f146'][j]:.2f}")
    figure_path(fig, "5_method_comparison")
    blends = np.asarray(signature["blends"])
    labels = np.where(blends, [f"{m:.2f}" for m in signature["f146"]], "Unblended median")
    return (
        measure(fits, SimpleNamespace(blends=blends, event=events), labels)
        .groupby(["Method", "F146"], sort=False)
        .median()
        .reset_index()
    )


def dumo_section(run, trial, *, full=False):
    if full:
        epochs = np.arange(1, len(run.ex["sci"]) + 1)
        scope = dict(trial_signature(run, trial), dumo_exposures=epochs.tolist())
        data = result("dumo_full", scope, lambda: dumo_results(run, trial, epochs))
        return data, scope["f146"]
    saved = read_result(result_file("dumo", saved=True))
    if run is None:
        print("dumo: using saved 24-exposure result")
        return saved["result"], saved["trial"]["f146"]
    scope = dict(trial_signature(run, trial), dumo_exposures=DUMO_EPOCHS.tolist())
    fresh = read_result(result_file("dumo", saved=False))
    if saved and scope not in (fresh.get("trial"), saved.get("trial")):
        print("dumo: using saved 24-exposure result from a different LMC cache")
        return saved["result"], saved["trial"]["f146"]
    return result("dumo", scope, lambda: dumo_results(run, trial)), scope["f146"]


def show_dumo(magnitudes, dumo):
    from IPython.display import display

    exposures = list(dumo["exposure"])
    cols = dumo["variants"]
    rows = [dumo["wd_scatter"]]
    index = [f"White dwarf scatter (%) across {len(exposures)} exposures"]
    for n in (3, 90, 102):
        rows.append(np.asarray(dumo["wd"])[:, exposures.index(n)])
        count = dumo["flags"].get(n, dumo["flags"].get(str(n)))
        index.append(f"Exposure {n} change (%) · {count}/25 core jumps")
    display(pd.DataFrame(rows, index=index, columns=cols).round(2))
    display(pd.DataFrame(dumo["bins"], columns=["Comparison F146", "Stars", *cols]).round(2))
    faint = pd.DataFrame(np.asarray(dumo["host_scatter"]).T, columns=cols)
    faint.insert(0, "Sample F146", [f"{m:.2f}" for m in magnitudes])
    display(faint.round(2))
    n, x, y = dumo["cosmic"][:3]
    print(f"Cosmic-ray candidate: exposure {n}, cutout pixel ({x}, {y}).")


def show_crowdphot(crowd):
    from IPython.display import display

    recovered = pd.DataFrame(
        crowd["recovery"],
        columns=["F146 lower edge", "Injected", "Our search (%)", "CrowdPhot (%)"],
    )
    display(recovered.round(1))
    spikes = pd.DataFrame(crowd["spikes"]).iloc[:, :3].copy()
    spikes["Excess on spikes"] = spikes["Detections on the spikes"] - spikes["Expected there"]
    display(spikes.round(1))
    for name, rows in zip(("Original", "Injected transits"), crowd["dropped"], strict=True):
        print(f"{name}: {len(rows)} starting stars dropped")
        if rows:
            display(pd.DataFrame(rows))
