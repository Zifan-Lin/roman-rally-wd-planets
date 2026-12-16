"""Inject transiting planets into season-long light curves and search for them."""

import multiprocessing as mp

import faint_stars as fs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import roman_products as rp
from astropy.constants import G, M_sun, R_earth
from astropy.timeseries import BoxLeastSquares

CADENCE, EXPOSURE, N_EXPOSURES = 12.1 / 1440, 66 / 86400, 8390  # days; one bulge survey season
WD_MASS, WD_RADIUS = 0.725, 1.246  # Suns and Earth radii: the white dwarf of notebook 01
TIMES = np.arange(N_EXPOSURES) * CADENCE
PERIODS = (0.4, 4.0)  # days searched
DURATIONS = np.array([3, 6, 12, 18]) / 1440  # days
STEP = 1.5  # frequency step of the first pass: drift over the season, in Earth-size transits
CONFIDENT = 8  # folded signal-to-noise ratio we call a detection; noise alone reaches about 7
RADII = (1, 2, 4, 11)  # Earth radii
TRIALS, EMPTY = 20, 6  # planets per radius and planet-free seasons, for each noise level
BULGE = (("Top 1%", 0.024), ("Top 10%", 0.11), ("Typical", 0.55))  # notebook 01: noise per exposure
COLORS = ("#257de0", "#f47230", "#00b894", "#7a4fbf")


def covered(d, p):
    """Share of a star (radius 1) blocked by a planet of radius p at distance d."""
    d = np.abs(d)
    out = np.where(d <= abs(1 - p), min(1, p * p), 0.0)
    e = (d < 1 + p) & (d > abs(1 - p))
    x = d[e]
    a = np.arccos(np.clip((x * x + 1 - p * p) / (2 * x), -1, 1))
    b = np.arccos(np.clip((x * x + p * p - 1) / (2 * x * p), -1, 1))
    k = np.sqrt(np.clip((1 + p - x) * (x + 1 - p) * (x - 1 + p) * (x + 1 + p), 0, None)) / 2
    out[e] = (a + p * p * b - k) / np.pi
    return out


def transits(period, radius, impact, first):
    """Light lost in each exposure, averaged over its 66 s."""
    orbit = (G * WD_MASS * M_sun * (period * 86400) ** 2 / (4 * np.pi**2)).value ** (1 / 3)
    a, lost = orbit / (WD_RADIUS * R_earth.value), np.zeros(N_EXPOSURES)
    near = np.abs((TIMES - first + period / 2) % period - period / 2) < 0.03
    for s in (np.arange(11) - 5) / 11 * EXPOSURE:
        angle = 2 * np.pi * (TIMES[near] + s - first) / period
        d = np.where(np.cos(angle) > 0, np.hypot(a * np.sin(angle), impact * np.cos(angle)), 99)
        lost[near] += covered(d, radius / WD_RADIUS) / 11
    return lost


def trial_periods():
    """Steps fine enough that a transit drifts by less than STEP of its length over the season."""
    f = [1 / PERIODS[1]]
    span = N_EXPOSURES * CADENCE
    while f[-1] < 1 / PERIODS[0]:
        f.append(f[-1] + STEP * 2.8 / 1440 * f[-1] ** (2 / 3) / span)
    return 1 / np.array(f)


def search(flux, error):
    """Blind search: a fast pass over all periods, then a fine one around the 30 best."""
    box, best = BoxLeastSquares(TIMES, flux, error), []
    periods = trial_periods()
    first = box.power(periods, DURATIONS[[0, 2]] * (4 / 3, 5 / 6), objective="snr", oversample=2)
    for k in np.argsort(-np.nan_to_num(first.depth_snr))[:30]:
        width = 1 / periods[max(k - 1, 0)] - 1 / periods[min(k + 1, len(periods) - 1)]
        f = 1 / periods[k] + np.linspace(-0.6, 0.6, 25) * abs(width)
        r = box.power(1 / f, DURATIONS, objective="snr", oversample=3)
        j = np.nanargmax(r.depth_snr)
        best.append([float(v[j]) for v in (r.depth_snr, r.period, r.transit_time, r.duration)])
    return max(best)


def draw(rng, noise, error):
    """A season of noise: random values of a real light curve, blurred by 1/5 of its scatter."""
    return (rng.choice(noise, N_EXPOSURES) + rng.normal(0, 0.2 * error, N_EXPOSURES)) / 1.04**0.5


def season(task):
    """One season: real noise drawn from a star's light curve, with or without a planet."""
    seed, noise, gain, radius = task
    rng = np.random.default_rng(seed)
    error = 1.4826 * np.median(np.abs(noise - np.median(noise)))
    period, impact = 10 ** rng.uniform(np.log10(0.5), np.log10(3.5)), rng.uniform(0, 1)
    first = rng.uniform(0, period)
    lost = transits(period, radius, impact, first) if radius else np.zeros(N_EXPOSURES)
    flux = 1 + draw(rng, noise, error) - lost * (rng.choice(gain) if radius else 0)
    snr, found, start, duration = search(flux, error)
    phase = (TIMES - start + found / 2) % found - found / 2
    inside = np.abs(phase) < duration / 2
    row = dict(period=period, impact=impact, first=first, snr=snr, found_period=found)
    row["exposures"] = int((lost > 0.1).sum())  # exposures that lose more than 10% of the light
    row["hit"] = bool(snr > CONFIDENT and (lost[inside] > 0).mean() > 0.5)
    row["right_period"] = bool(row["hit"] and abs(found / period - 1) < 0.002)
    return row


def noise_levels(light_curves, stars, injected, picks):
    """Relative noise of each sample star, and of three bulge cases scaled from the clear ones."""
    flux = np.where(light_curves["lost"] <= fs.LOST_LIMIT, light_curves["flux"], np.nan)
    levels, pooled = [], []
    good = injected[injected.found & ~injected.bright_area]
    for p in picks.itertuples():
        y = flux[:, p.star]
        y = y[np.isfinite(y)] / np.nanmedian(y) - 1
        near = good[(good.mag - p.mag).abs() < 0.5]
        gain = 10 ** (0.4 * (near.found_mag - near.mag)).to_numpy()  # true over measured flux
        name = f"{p.mag:.2f}{', blended' if p.blended else ''}"
        levels.append(dict(group="LMC", name=name, scatter=p.scatter, noise=y, gain=gain))
        if not p.blended:
            pooled.append(y / p.scatter)
    for name, scatter in BULGE:
        noise = np.concatenate(pooled) * scatter
        levels.append(dict(group="Bulge", name=name, scatter=scatter, noise=noise, gain=np.ones(1)))
    return levels


def recover(field, light_curves, stars, injected, picks):
    """Search every simulated season; saved in cache/<field>_planets.npz."""
    levels = noise_levels(light_curves, stars, injected, picks)
    key = dict(
        step="planets-v2",
        light_curves=str(light_curves["settings"]),
        picks=picks.star.tolist(),
        search=(PERIODS, DURATIONS.tolist(), STEP, CONFIDENT),
        planets=(RADII, TRIALS, EMPTY, WD_MASS, WD_RADIUS, BULGE),
    )

    def build():
        tasks, rows = [], []
        for i, v in enumerate(levels):
            for radius, n in ((0, EMPTY), *((r, TRIALS) for r in RADII)):
                for k in range(n):
                    tasks.append(((i, radius, k), v["noise"], v["gain"], radius))
                    rows.append(dict(level=i, radius=radius))
        with mp.get_context("spawn").Pool(min(4, fs.WORKERS)) as pool:
            out = pool.map(season, tasks, chunksize=4)
        d = pd.DataFrame(rows).join(pd.DataFrame(out))
        return {c: d[c].to_numpy() for c in d}

    d = fs.table(
        {k: v for k, v in fs.cached(f"{field}_planets", key, build).items() if k != "settings"}
    )
    for c in ("group", "name", "scatter"):
        d[c] = [levels[i][c] for i in d.level]
    return d


def recovery_table(trials):
    """Share of planets found, and found with the right period, for each noise level."""
    rows = []
    for _, d in trials.groupby("level"):
        row = {
            "Light curve": f"{d.group.iloc[0]} {d.name.iloc[0]}",
            "Scatter (%)": round(100 * d.scatter.iloc[0], 1),
        }
        for r in RADII:
            v = d[d.radius == r]
            row[f"{r} R⊕: found / right period (%)"] = (
                f"{100 * v.hit.mean():.0f} / {100 * v.right_period.mean():.0f}"
            )
        row["Highest S/N with no planet"] = round(d.snr[d.radius == 0].max(), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_recovery(trials):
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5), sharey=True, layout="constrained")
    d = (
        trials[trials.radius > 0]
        .groupby(["radius", "scatter", "group"])[["hit", "right_period"]]
        .mean()
        .reset_index()
    )
    for a, c, title in zip(
        ax, ("hit", "right_period"), ("Planet found", "Found with the right period"), strict=True
    ):
        for r, color in zip(RADII, COLORS, strict=True):
            v = d[d.radius == r].sort_values("scatter")
            a.plot(
                100 * v.scatter,
                100 * v[c],
                "-",
                c=color,
                lw=1.5,
                label=f"{r} Earth radi{'us' if r == 1 else 'i'}",
            )
            for group, face in (("LMC", color), ("Bulge", "white")):
                w = v[v.group == group]
                a.plot(100 * w.scatter, 100 * w[c], "o", mfc=face, mec=color, ms=7)
        a.set(
            xscale="log",
            xlabel="Scatter per exposure (% of the star's light)",
            title=title,
            xlim=(2, 70),
            ylim=(-4, 104),
        )
        a.set_xticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
        a.minorticks_off()
    ax[0].plot([], [], "ko", label="LMC sample stars")
    ax[0].plot([], [], "o", mfc="white", mec="k", label="Bulge noise levels")
    ax[0].set_ylabel("Share of injected planets (%)")
    ax[0].legend(loc="lower left")
    rp.save(fig, "10_planet_recovery")


def plot_examples(light_curves, stars, injected, picks, examples):
    """Season and folded light curve for each (level name, radius, period)."""
    levels = {v["name"]: v for v in noise_levels(light_curves, stars, injected, picks)}
    fig, ax = plt.subplots(
        len(examples), 2, figsize=(13, 3 * len(examples)), width_ratios=(2, 1), layout="constrained"
    )
    for (a, b), (name, radius, period) in zip(ax, examples, strict=True):
        v, rng = levels[name], np.random.default_rng(7)
        first = rng.uniform(0, period)
        lost = transits(period, radius, 0.3, first)
        flux = 1 + draw(rng, v["noise"], v["scatter"]) - lost
        snr, found, start, _ = search(flux, v["scatter"])
        hit = lost > 0.1
        title = (
            f"{v['group']} {name}, {100 * v['scatter']:.1f}% scatter: "
            f"{radius} Earth radi{'us' if radius == 1 else 'i'}, {period} days"
        )
        a.plot(TIMES[~hit], 100 * flux[~hit], ".", ms=1.5, c="0.65", label="Outside transit")
        a.plot(TIMES[hit], 100 * flux[hit], "o", ms=4, c="#f47230", label="In transit")
        a.set(title=title, ylabel="Brightness (%)", xlim=(0, TIMES[-1]))
        phase = ((TIMES - start + found / 2) % found - found / 2) * 1440
        near = np.abs(phase) < 40
        b.plot(phase[near & ~hit], 100 * flux[near & ~hit], ".", ms=3, c="0.65")
        b.plot(phase[near & hit], 100 * flux[near & hit], "o", ms=4, c="#f47230")
        b.set(title=f"Folded at {found:.4f} days, S/N {snr:.0f}", xlim=(-40, 40))
    ax[0, 0].legend(loc="lower left", ncols=2, markerscale=2)
    ax[-1, 0].set_xlabel("Days since the season began")
    ax[-1, 1].set_xlabel("Minutes from mid-transit")
    rp.save(fig, "9_planet_examples")
