"""Known-answer checks to run before processing the Roman cutouts."""

import numpy as np
import pytest

import faint_stars as fs
import roman_tools as tools


@pytest.fixture(scope="module")
def scene():
    native = fs.roman_model("lmc")[0]
    rng = np.random.default_rng(10197)
    n, size = 100, 101
    xy = np.array([[39.72, 61.28], [40.68, 62.0], [58.2, 47.65], [20.4, 26.1], [72.7, 78.5]])
    np.testing.assert_allclose(np.linalg.norm(xy[1] - xy[0]), 1.2)
    flux = np.array([50, 27, 39, 34, 46])
    epoch, delta = 46, 23.0
    shifts = rng.uniform(-1.3, 1.3, size=(n, 2))
    ex = {
        "maps": [(shift, np.eye(2)) for shift in shifts],
        "sky_origin": (80.56, -69.76),
        "reference_plane": np.array([[50, 50], [-1 / 0.11, 0], [0, 1 / 0.11]]),
        "err": np.full((n, size, size), 0.85),
        "bad": np.zeros((n, size, size), dtype=bool),
    }
    pos = tools.positions(ex, xy)
    original = 10 + rng.normal(0, 0.85, size=(n, size, size))
    for i, image in enumerate(original):
        for at, f in zip(pos[i], flux, strict=True):
            tools.render_star(image, native, at, f, ex["bad"][i])
    sci = original.copy()
    tools.render_star(sci[epoch], native, pos[epoch, 2], -delta, ex["bad"][epoch])
    mjd = 62000 + np.arange(n) / 720
    return {
        "ex": ex,
        "sci": sci,
        "original": original,
        "xy": xy,
        "native": native,
        "psf": tools.psf_table(native),
        "flux": flux,
        "epoch": epoch,
        "delta": delta,
        "mjd": np.c_[mjd, mjd + 66 / 86400],
    }


def check_flux(scene, flux, error, *, difference=False):
    epoch, truth = scene["epoch"], scene["flux"]
    good = np.arange(len(flux)) != epoch
    assert np.isfinite(flux).all() and np.isfinite(error).all()
    baseline = np.mean(flux[good], 0)
    baseline_error = np.linalg.norm(error[good], axis=0) / good.sum()
    expected = np.zeros_like(truth) if difference else truth
    np.testing.assert_array_less(np.abs(baseline - expected), 3 * baseline_error)
    expected_change = np.zeros_like(truth, dtype=float)
    expected_change[2] = -scene["delta"]
    np.testing.assert_array_less(
        np.abs(flux[epoch] - baseline - expected_change), 3 * np.hypot(error[epoch], baseline_error)
    )
    print("Normal flux:", baseline, "3 sigma:", 3 * baseline_error)
    print(
        "Event flux change:",
        flux[epoch] - baseline,
        "3 sigma:",
        3 * np.hypot(error[epoch], baseline_error),
    )


def test_our_fit(scene):
    s = scene
    ex = dict(s["ex"], sci=s["sci"])
    start = np.full(len(s["flux"]), 35.0)
    light, epochs = np.zeros((202, 202)), range(len(s["sci"]))
    usual = tools.our_fit(ex, s["native"], s["xy"], start, None, light, epochs)
    flux, err, _ = tools.our_fit(ex, s["native"], s["xy"], start, usual, light, epochs)
    check_flux(s, flux, err)


def test_crowdphot(scene):
    s = scene
    flux, err, dropped = tools.crowdphot(
        s["ex"],
        s["sci"],
        s["psf"],
        s["xy"],
        s["flux"],
        np.arange(len(s["flux"])),
        "synthetic-crowdphot",
        probe=np.arange(21).reshape(3, 7) ** 2 + 0.125,
    )
    assert dropped.empty
    check_flux(s, flux, err)


def test_dazzle(scene):
    s = scene
    flux, err, _ = tools.dazzle_run(
        s["ex"],
        s["sci"],
        s["psf"],
        s["xy"],
        s["mjd"],
        "synthetic-dazzle",
    )
    check_flux(s, flux, err, difference=True)


def test_uniform_delta():
    from roman_products import SATURATED

    flag = tools.JUMP
    data = np.array([[[0, -20, 0, 0, 0, np.nan, 20, 0, 0]]], dtype="f4")
    delta = np.array([[[5, -7, -6, 4, 8, 4, 18, np.inf, 4]]], dtype="f4")
    error = np.array([[[1, 1, 1, 0, 1, 1, 1, 1, np.nan]]], dtype="f4")
    dq = np.array([[[flag, flag, flag, flag, flag | SATURATED, flag, flag, 0, flag]]])
    added, clipped = tools.uniform_delta(data, error, dq, delta)
    np.testing.assert_array_equal(added.ravel(), [5, -7, -6, 4, 0, 4, 18, 0, 4])
    np.testing.assert_array_equal(clipped.ravel(), [5, 0, 0, 0, 0, 4, 18, 0, 0])


def test_saved_result_matches_events(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(tools, "SOURCE", tmp_path)
    tools.CACHE.mkdir()
    archive = tmp_path / "tool_results"
    archive.mkdir()
    first = {"event_exposures": {"Total": [12]}}
    second = {"event_exposures": {"Total": [14]}}
    assert tools.result("example", first, lambda: 12) == 12
    fresh = tools.CACHE / "public_tools_example.json.gz"
    fresh.rename(archive / "example.json.gz")
    assert tools.result("example", first, lambda: None, available=False) == 12
    with pytest.raises(ValueError, match="measure these inputs and events"):
        tools.result("example", second, lambda: None, available=False)
    assert tools.result("example", second, lambda: 14) == 14
    assert tools.result("example", second, lambda: 15, refresh=True) == 15


def test_saved_comparison_without_tools_or_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(tools, "TOOLS", tmp_path / "cache" / "tools")
    monkeypatch.setattr(tools, "SOURCE", tmp_path)
    tools.CACHE.mkdir()
    (tmp_path / "tool_results").mkdir()
    signature = {"event_exposures": {"Total": [12]}, "f146": [24.59]}
    for name in ("baseline", "crowdphot", "dazzle"):
        tools.result(name, signature, lambda: 12)
        tools.result_file(name, saved=False).rename(tools.result_file(name, saved=True))
    run, trial, key, saved = tools.prepare_comparison()
    assert run is None and trial is None and key == signature and saved
    assert tools.result("crowdphot", key, lambda: 99, refresh=True, saved_only=saved) == 12
