"""Compare transit photometry on the same Roman F146 cutouts."""

import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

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
