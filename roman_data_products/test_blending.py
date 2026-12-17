"""Check the aperture integral and forecast with offline inputs."""

import faint_stars as fs
import numpy as np
import pandas as pd


def test_single_neighbor(monkeypatch):
    def psf(y, x, grid=True):
        if grid:
            y, x = np.meshgrid(y, x, indexing="ij")
        core = np.exp(-((y / 0.72) ** 2 + (x / 0.95) ** 2) / 2) / (2 * np.pi * 0.72 * 0.95)
        lobe = np.exp(-(((y + 0.5) / 0.4) ** 2 + ((x + 2) / 0.4) ** 2) / 2)
        return 0.85 * core + 0.15 * lobe / (2 * np.pi * 0.4**2)

    monkeypatch.setattr(fs, "roman_model", lambda field: (psf, None))
    center = np.array([50.0, 50.0])
    dx, dy, flux = 1.7, -0.8, 30.0
    stars = pd.DataFrame({"x": [center[0] + dx], "y": [center[1] + dy], "flux": [flux]})
    measured = fs._neighbor_light_at(stars, center[None, :], fs._aperture_response())[0]
    g = np.arange(-400, 401) / 200
    y, x = np.meshgrid(g, g, indexing="ij")
    in_circle = np.hypot(y, x) <= fs.BLENDING_RADIUS
    direct = flux * psf(y[in_circle] - dy, x[in_circle] - dx, grid=False).sum() / 200**2
    print(f"Single neighbor: {measured:.8f} DN/s; direct sum: {direct:.8f} DN/s")
    np.testing.assert_allclose(measured, direct, rtol=0.02)


def test_forecast_percentiles():
    histogram = pd.read_csv(fs.HERE / "predicted_blending.csv")
    summary = pd.read_csv(fs.HERE / "predicted_blending_summary.csv").set_index("field")
    for field, bins in histogram.groupby("field", sort=False):
        measured = fs._forecast_percentiles(bins)
        expected = summary.loc[field, ["p16", "p50", "p84"]].to_numpy()
        print(f"{field}: histogram {measured}; summary {expected}")
        np.testing.assert_allclose(measured, expected, rtol=0.03)
