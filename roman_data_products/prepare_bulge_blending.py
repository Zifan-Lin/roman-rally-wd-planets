"""Prepare 40″ Roman F146 cutouts and measure white dwarf blending.

Run from roman_data_products with the notebook's in-focus PSF in cache/.
"""

import argparse
import http.client
import io
import struct
import threading
import time
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import asdf
import faint_stars as fs
import lz4.block
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from roman_products import PIXEL

SIZE = 365
HALF = SIZE // 2
BULGE_CENTER = (267.7413085, -29.2854897)
CHUNK = 1 << 22
PLANES = {"sci": ("data", np.float32), "err": ("err", np.float32), "dq": ("dq", np.uint32)}
COLUMNS = ["x_psf", "y_psf", "ra_psf", "dec_psf", "psf_flux"]
ARCHIVE = "https://stpubdata.s3.amazonaws.com/roman/public/1054"
READ_LIMIT = 1_000_000_000
SAVE_LIMIT = 100_000_000


class Archive:
    """Read public object ranges and account for payload bytes, including metadata."""

    def __init__(self):
        self.read = 0
        self.pending = 0
        self.lock = threading.Lock()

    def open(self, path):
        request = urllib.request.Request(f"{ARCHIVE}/{path}", method="HEAD")
        with urllib.request.urlopen(request, timeout=60) as response:
            size = int(response.headers["Content-Length"])
        return io.BufferedReader(ArchiveFile(self, path, size), buffer_size=64 * 1024)

    def read_range(self, path, start, stop):
        length = stop - start
        request = urllib.request.Request(
            f"{ARCHIVE}/{path}", headers={"Range": f"bytes={start}-{stop - 1}"}
        )
        with self.lock:
            if self.read + self.pending + length > READ_LIMIT:
                raise RuntimeError(f"Archive read limit reached after {self.read:,} bytes")
            self.pending += length
        count = 0
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                match = f"bytes {start}-{stop - 1}/"
                content_range = response.headers.get("Content-Range", "")
                if response.status != 206 or not content_range.startswith(match):
                    raise OSError(f"Archive did not return the requested range for {path}")
                try:
                    data = response.read(length)
                except http.client.IncompleteRead as error:
                    count = len(error.partial)
                    raise
                count = len(data)
            if count != length:
                raise OSError(f"Short range read for {path}")
            return data
        finally:
            with self.lock:
                self.pending -= length
                self.read += count


class ArchiveFile(io.RawIOBase):
    def __init__(self, archive, path, size):
        self.archive, self.path, self.size, self.offset = archive, path, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.offset, io.SEEK_END: self.size}[whence]
        if base + offset < 0:
            raise ValueError("Negative archive file offset")
        self.offset = base + offset
        return self.offset

    def readinto(self, buffer):
        stop = min(self.offset + len(buffer), self.size)
        if stop <= self.offset:
            return 0
        data = self.archive.read_range(self.path, self.offset, stop)
        buffer[: len(data)] = data
        self.offset = stop
        return len(data)


def read_catalog(archive, stem):
    with archive.open(f"L4/{stem}_cat.parquet") as handle:
        return pq.ParquetFile(handle).read(columns=COLUMNS).to_pandas().dropna(subset=COLUMNS[:4])


def cutout_origin(rows, center):
    ra, dec = center
    sky = (rows[["ra_psf", "dec_psf"]].to_numpy() - center) * 3600
    sky[:, 0] *= np.cos(np.radians(dec))
    nearby = np.hypot(*sky.T) < 20
    design = np.c_[np.ones(nearby.sum()), sky[nearby]]
    xy = rows.loc[nearby, ["x_psf", "y_psf"]].to_numpy()
    fit, _, rank, _ = np.linalg.lstsq(design, xy, rcond=None)
    if rank != 3:
        raise ValueError(f"Cannot locate ({ra}, {dec}) in the catalog")
    return np.rint(fit[0]).astype(int) - HALF


def partial_plane(archive, path, plane, block, x0, y0):
    """Read only compressed ASDF chunks intersecting the cutout, as for the controls."""
    block.load()  # Read just the header of this lazy ASDF block.
    height, width = plane.shape
    if not (0 <= x0 <= width - SIZE and 0 <= y0 <= height - SIZE):
        raise ValueError(f"Cutout extends outside {path}")
    if (
        block.header["compression"].rstrip(b"\0") != b"lz4"
        or block.header["data_size"] != height * width * plane.dtype.itemsize
        or plane._offset != 0
        or plane._strides is not None
        or plane._order not in ("A", "C")
    ):
        raise ValueError(f"Unexpected ASDF array layout in {path}")
    row_bytes = width * plane.dtype.itemsize
    low, high = y0 * row_bytes, (y0 + SIZE) * row_bytes
    first = low // CHUNK
    offset = block.data_offset
    end = offset + block.header["used_size"]
    chunks = []
    for chunk in range((high + CHUNK - 1) // CHUNK):
        size = struct.unpack("!I", archive.read_range(path, offset, offset + 4))[0]
        offset += 4
        if not size or offset + size > end:
            raise ValueError(f"Invalid ASDF chunk length in {path}")
        if chunk >= first:
            data = lz4.block.decompress(archive.read_range(path, offset, offset + size))
            if len(data) != min(CHUNK, height * row_bytes - chunk * CHUNK):
                raise ValueError(f"Unexpected ASDF chunk size in {path}")
            chunks.append(data)
        offset += size
    rows = np.frombuffer(b"".join(chunks), plane.dtype, SIZE * width, low - first * CHUNK)
    return rows.reshape(SIZE, width)[:, x0 : x0 + SIZE]


def read_cutout(archive, stem, origin):
    path = f"L2/{stem}_cal.asdf"
    x0, y0 = origin
    result = {"x0": x0, "y0": y0}
    with archive.open(path) as handle, asdf.open(handle, lazy_load=True, memmap=False) as document:
        for name, (key, dtype) in PLANES.items():
            plane = document["roman"][key]
            block = document._blocks.blocks[plane._source]
            result[name] = partial_plane(archive, path, plane, block, x0, y0).astype(dtype)
    return result


def exposure_table(field):
    rows = pd.read_csv(fs.HERE / "bulge_field_exposures.csv")
    return rows[rows.field.eq(field)].sort_values("start_time", ignore_index=True)


def check_bulge_reader(archive):
    stem = exposure_table("bulge").stem.iloc[0]
    rows = read_catalog(archive, stem)
    origin = cutout_origin(rows, BULGE_CENTER)
    cutout = read_cutout(archive, stem, origin)
    with np.load(fs.CACHE / fs.FIELDS["bulge"]["stamps"]) as reference:
        index = reference["stems"].tolist().index(stem)
        for name in ("x0", "y0", *PLANES):
            np.testing.assert_array_equal(cutout[name], reference[name][index], err_msg=name)
    print(f"{stem}: origin {tuple(origin)}, data, err and dq all exactly equal.")


def _catalog_for_cutout(rows, stem, start_time, origin):
    x0, y0 = origin
    # Keep a small margin for fitting the exposure-to-exposure map.
    nearby = rows.x_psf.between(x0 - 20, x0 + SIZE + 20) & rows.y_psf.between(
        y0 - 20, y0 + SIZE + 20
    )
    return rows.loc[nearby].assign(stem=stem, start_time=start_time)


def _retry_read(reader, *args):
    for attempt in range(3):
        try:
            return reader(*args)
        except (OSError, http.client.HTTPException):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def prepare_field(archive, field, *, pixel=None):
    """Resume completed cutouts and write the input pair used by load_exposures."""
    settings = fs.FIELDS[field]
    stamps, rows_path = (fs.CACHE / settings[key] for key in ("stamps", "rows"))
    if stamps.exists() and rows_path.exists():
        return
    exposures = exposure_table(field)
    parts = stamps.with_suffix(".parts")
    parts.mkdir(exist_ok=True)

    def prepare(part):
        stamp_file, row_file = (parts / (part.stem + suffix) for suffix in (".npz", ".parquet"))
        if stamp_file.exists() and row_file.exists():
            return stamp_file, row_file
        if row_file.exists():
            cached_rows = pd.read_parquet(row_file)
            origin = cached_rows[["x0", "y0"]].iloc[0].to_numpy(dtype=int)
        else:
            rows = _retry_read(read_catalog, archive, part.stem)
            origin = cutout_origin(rows, center)
            cached_rows = _catalog_for_cutout(rows, part.stem, part.start_time, origin)
            with fs._atomic_output(row_file) as temporary:
                cached_rows.assign(x0=origin[0], y0=origin[1]).to_parquet(temporary, index=False)
        if not stamp_file.exists():
            arrays = _retry_read(read_cutout, archive, part.stem, origin)
            with fs._atomic_output(stamp_file) as temporary:
                np.savez_compressed(temporary, **arrays)
        return stamp_file, row_file

    if pixel is None:
        center = BULGE_CENTER
    else:
        middle = exposures.stem.iloc[len(exposures) // 2]
        pointing = parts / "center.csv"
        if pointing.exists():
            center = tuple(pd.read_csv(pointing).loc[0, ["ra", "dec"]])
        else:
            rows = _retry_read(read_catalog, archive, middle)
            nearest = np.hypot(rows.x_psf - pixel, rows.y_psf - pixel).idxmin()
            center = tuple(rows.loc[nearest, ["ra_psf", "dec_psf"]])
            with fs._atomic_output(pointing) as temporary:
                pd.DataFrame([center], columns=["ra", "dec"]).to_csv(temporary, index=False)
    print(f"{field} center {center}.", flush=True)
    with ThreadPoolExecutor(6) as pool:
        completed = []
        for files in pool.map(prepare, exposures.itertuples(index=False)):
            completed.append(files)
            if len(completed) % 5 == 0:
                print(
                    f"{field}: {len(completed)}/{len(exposures)} cutouts, "
                    f"{archive.read:,} archive bytes read",
                    flush=True,
                )
    inputs = {name: [] for name in ("x0", "y0", *PLANES)}
    catalogs = []
    for stamp_file, row_file in completed:
        with np.load(stamp_file) as cutout:
            for name, planes in inputs.items():
                planes.append(cutout[name])
        catalogs.append(pd.read_parquet(row_file, columns=[*COLUMNS, "stem", "start_time"]))
    with fs._atomic_output(rows_path) as temporary:
        pd.concat(catalogs, ignore_index=True).to_parquet(temporary, index=False)
    with fs._atomic_output(stamps) as temporary:
        np.savez_compressed(temporary, stems=exposures.stem.to_numpy(dtype=str), **inputs)
        on_disk = rows_path.stat().st_size + sum(path.stat().st_size for path in parts.iterdir())
        if on_disk + temporary.stat().st_size > SAVE_LIMIT:
            raise RuntimeError(f"Cutout input files would exceed {SAVE_LIMIT:,} saved bytes")
    for stamp_file, row_file in completed:
        stamp_file.unlink()
        row_file.unlink()


def light_ceiling(field, found, n=5000, seed=1):
    """Sum the median-image light in the same circles, above a low background estimate."""
    with np.load(fs.CACHE / fs.FIELDS[field]["stamps"]) as cutouts, warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        image = np.nanmedian(
            np.where(cutouts["dq"] & fs.DO_NOT_USE, np.nan, cutouts["sci"]), axis=0
        )
    positions = fs._blending_positions(found, n, seed)
    nearest = np.rint(positions).astype(int)
    radius = fs.BLENDING_RADIUS
    pixels = np.arange(-radius, radius + 1)
    subpixels = (np.arange(10) + 0.5) / 10 - 0.5
    dx, dy = (nearest - positions).T[:, :, None, None] + pixels[:, None] + subpixels
    aperture = dx[:, None, :, None, :] ** 2 + dy[:, :, None, :, None] ** 2 <= radius**2
    area = np.pi * radius**2
    weights = aperture.mean(axis=(3, 4))
    weights *= area / weights.sum(axis=(1, 2), keepdims=True)
    tiles = image[nearest[:, 1, None, None] + pixels[:, None], nearest[:, 0, None, None] + pixels]
    total = np.where(weights > 0, weights * tiles, 0).sum(axis=(1, 2))
    return total - area * np.nanpercentile(image, 0.1)


def star_counts(field, stars, found, injected, twice):
    clear = fs.outside_bright_areas(stars)
    area = (~found["bright"]).sum() * (PIXEL / 2) ** 2
    rows = []
    for lo in range(15, 26):
        sample = clear & stars.mag.between(lo, lo + 1, inclusive="left")
        fake = ~injected.bright_area & injected.mag.between(lo, lo + 1, inclusive="left")
        recovered = injected.loc[fake, "found"].mean()
        even_odd = twice[sample].mean() if sample.any() else np.nan
        density = sample.sum() / area
        corrected = density / recovered if recovered > 0 else np.nan
        rows.append((lo, sample.sum(), density, recovered, even_odd, corrected))
    counts = pd.DataFrame(
        rows,
        columns=["F146 lower edge", "N", "stars / arcsec²", "recovered", "even/odd", "corrected"],
    )
    print(f"{field}: {100 * found['bright'].mean():.2f}% bright area")
    print(counts.to_string(index=False, float_format=lambda value: f"{value:.5f}"))
    return counts.set_index("F146 lower edge")


def measure(field, *, forecast_counts=None):
    started = time.monotonic()
    ex = fs.load_exposures(field)
    stack = fs.deep_image(field, ex)
    stars, found = fs.find_stars(field, ex, stack)
    injected, twice = fs.completeness(field, ex, found)
    counts = star_counts(field, stars, found, injected, twice)
    if forecast_counts is not None:
        forecast = forecast_counts[forecast_counts.field.eq(field)].set_index("f146_low")
        counts = counts.join(forecast.stars_per_arcsec2.rename("forecast"))
        counts["corrected / forecast"] = counts.corrected / counts.forecast
        print(counts[["stars / arcsec²", "corrected", "forecast", "corrected / forecast"]])

    light = fs.random_neighbor_light(field, stars, found)
    ceiling = light_ceiling(field, found)
    magnitudes = pd.read_csv(fs.HERE / "predicted_magnitudes_by_field.csv")
    summary = pd.read_csv(fs.HERE / "predicted_blending_summary.csv").set_index("field")
    mag = magnitudes[magnitudes.field.eq(field)]
    color = summary.loc[field, "f146_minus_j_ab"]
    values = fs.blending(light, mag, color)
    upper = fs.blending(ceiling[np.isfinite(ceiling)], mag, color)
    print(f"{field} p16/p50/p84: {np.percentile(values, fs.BLENDING_PERCENTILES)}")
    print(f"{field} ceiling median: {np.median(upper):.5f}")
    print(f"{field} measurement runtime: {time.monotonic() - started:.1f} s", flush=True)
    samples = pd.DataFrame({"field": field, "neighbor_light": light, "light_ceiling": ceiling})
    quality = counts.loc[19]
    bright = found["bright"].mean()
    usable = bright <= 0.4 and quality.recovered >= 0.5 and quality["even/odd"] >= 0.8
    return samples, bright, usable


def galactic_center_measurement(archive, options):
    field = "galactic_center"
    settings = fs.FIELDS[field]
    prepare_field(archive, field, pixel=1500)
    samples, bright, usable = measure(field, forecast_counts=options)
    if bright > 0.4:
        print("Bright areas exceed 40%; measuring the single alternate position.", flush=True)
        original = {key: settings[key] for key in ("stamps", "rows")}
        settings.update(
            stamps="galactic_center_retry_stamps.npz", rows="galactic_center_retry_rows.parquet"
        )
        try:
            prepare_field(archive, field, pixel=2500)
            samples, _, usable = measure(field, forecast_counts=options)
        finally:
            settings.update(original)
    print(f"Galactic Center field usable for the notebook: {usable}")
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-bulge-reader", action="store_true", help="Compare one archive exposure"
    )
    parser.add_argument("--field", choices=("bulge", "galactic_center"), help="Measure one field")
    parser.add_argument("--predicted-star-counts", help="Optional comparison density CSV")
    parser.add_argument("--output", default=fs.HERE / "measured_blending.csv")
    args = parser.parse_args()
    options = pd.read_csv(args.predicted_star_counts) if args.predicted_star_counts else None
    fs.CACHE.mkdir(exist_ok=True)
    archive = Archive()
    started = time.monotonic()
    try:
        if args.check_bulge_reader:
            check_bulge_reader(archive)
            return
        if not (fs.CACHE / fs.FIELDS["lmc"]["psf"]).exists():
            parser.error("The in-focus PSF from the LMC notebook must be in cache/")
        output = Path(args.output)
        measurements = []
        if args.field != "galactic_center":
            prepare_field(archive, "bulge")
            samples, _, _ = measure("bulge", forecast_counts=options)
            measurements.append(samples)
        if args.field != "bulge":
            measurements.append(galactic_center_measurement(archive, options))
        measured = pd.concat(measurements, ignore_index=True)
        if args.field and output.exists():
            previous = pd.read_csv(output)
            measured = pd.concat([previous[~previous.field.eq(args.field)], measured])
        with fs._atomic_output(output) as temporary:
            measured.to_csv(temporary, index=False, float_format="%.4g")
    finally:
        print(
            f"Archive payload read: {archive.read:,} bytes. Runtime: {time.monotonic() - started:.1f} s"
        )


if __name__ == "__main__":
    main()
