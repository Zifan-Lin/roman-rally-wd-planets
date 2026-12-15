"""Prepare local catalog rows, fixed-position image stamps, and PSFs for six controls."""

import argparse
import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import asdf
import lz4.block
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import roman_products as rp

TARGETS = {
    # detector, RA and Dec in degrees, needs new stamps
    "constant_2": (13, 80.545811, -69.762305, False),
    "constant_3": (13, 80.562643, -69.761191, False),
    "pulsator_2": (13, 80.390946, -69.728557, True),
    "pulsator_3": (13, 80.536817, -69.756290, True),
    "binary_2": (6, 79.877355, -69.371336, True),
    "binary_3": (5, 80.223560, -69.396209, True),
}
STAMP_NAMES = tuple(name for name, target in TARGETS.items() if target[3])
DETECTORS = (13, 6, 5)
PSFS = {5: "roman_wfi_epsf_0366.asdf", 6: "roman_wfi_epsf_0429.asdf"}
COLUMNS = [*rp.CONTROL_COLUMNS, "stem", "start_time", "end_time", "det"]
PLANES = {"sci": ("data", np.float32), "err": ("err", np.float32), "dq": ("dq", np.uint32)}
SIZE = 2 * rp.CONTROL_HALF + 1
CHUNK = 1 << 22


def stem(detector, n, level):
    return rp.SERIES.format(level=level, n=n).replace("_wfi13_", f"_wfi{detector:02d}_")


def distance(rows, ra, dec):
    return np.hypot((rows.ra_psf - ra) * np.cos(np.radians(dec)), rows.dec_psf - dec) * 3600


def read_catalog(fs, detector, n):
    path = stem(detector, n, "L4") + "_cat.parquet"
    with fs.open(path, "rb", block_size=4 * 1024**2) as handle:
        parquet = pq.ParquetFile(handle)
        meta = parquet.schema_arrow.metadata
        rows = parquet.read(columns=rp.CONTROL_COLUMNS).to_pandas()
    nearby = np.zeros(len(rows), dtype=bool)
    for det, ra, dec, _ in TARGETS.values():
        if det == detector:
            nearby |= (distance(rows, ra, dec) < rp.CONTROL_NEAR * rp.PIXEL).to_numpy()
    rows = rows[nearby].copy()
    rows["stem"] = Path(stem(detector, n, "L4")).name
    for key in ("start_time", "end_time"):
        rows[key] = meta[f"roman.meta.exposure.{key}".encode()].decode()
    rows["det"] = detector
    return rows


def fixed_pixel(rows, ra, dec):
    nearby = rows[distance(rows, ra, dec) < rp.CONTROL_NEAR * rp.PIXEL]
    design = np.c_[np.ones(len(nearby)), (nearby.ra_psf - ra) * 3600, (nearby.dec_psf - dec) * 3600]
    fit, _, rank, _ = np.linalg.lstsq(design, nearby[["x_psf", "y_psf"]], rcond=None)
    if rank != 3 or not np.isfinite(fit).all():
        raise ValueError(f"Cannot fit a local WCS around ({ra}, {dec})")
    return fit[0]


def partial_plane(fs, path, array, block, boxes):
    """Walk the length headers and read each chunk intersecting either stamp once."""
    block.load()  # lazy ASDF block: read the header without loading its array
    offset = block.data_offset
    height, width = array.shape
    itemsize = array.dtype.itemsize
    if (
        block.header["compression"].rstrip(b"\0") != b"lz4"
        or block.header["data_size"] != height * width * itemsize
        or array._offset != 0
        or array._strides is not None
        or array._order not in ("A", "C")  # NumPy's automatic order is C without input strides.
    ):
        raise ValueError("Unexpected ASDF array layout")
    row_bytes = width * itemsize
    ranges = [(y.start * row_bytes, y.stop * row_bytes) for y, _ in boxes]
    chunks = {}
    end = offset + block.header["used_size"]
    for start in range(0, max(high for _, high in ranges), CHUNK):
        size = struct.unpack("!I", fs.cat_file(path, start=offset, end=offset + 4))[0]
        offset += 4
        if not size or offset + size > end:
            raise ValueError("Invalid ASDF chunk length")
        if any(start < high and start + CHUNK > low for low, high in ranges):
            data = lz4.block.decompress(fs.cat_file(path, start=offset, end=offset + size))
            if len(data) != min(CHUNK, height * row_bytes - start):
                raise ValueError("Unexpected ASDF chunk size")
            chunks[start // CHUNK] = data
        offset += size

    stamps = []
    for (low, high), (_, x) in zip(ranges, boxes, strict=True):
        first = low // CHUNK
        data = b"".join(chunks[k] for k in range(first, (high - 1) // CHUNK + 1))
        rows = np.frombuffer(data, array.dtype, SIZE * width, low - first * CHUNK)
        stamps.append(rows.reshape(SIZE, width)[:, x])
    return stamps


def read_stamps(fs, path, centres, partial):
    x0, y0 = (np.round(centres).astype(int) - rp.CONTROL_HALF).T
    boxes = [np.s_[y : y + SIZE, x : x + SIZE] for x, y in zip(x0, y0, strict=True)]
    result = {"x0": x0, "y0": y0, "x": centres[:, 0], "y": centres[:, 1]}
    if partial:
        with (
            fs.open(path, "rb", block_size=2**18) as handle,
            asdf.open(handle, lazy_load=True, memmap=False) as doc,
        ):
            for name, (key, dtype) in PLANES.items():
                array = doc["roman"][key]
                block = doc._blocks.blocks[array._source]
                result[name] = np.array(partial_plane(fs, path, array, block, boxes), dtype=dtype)
    else:
        with rp.open_asdf(fs, path) as cal:
            for name, (key, dtype) in PLANES.items():
                result[name] = np.array([cal[key][box] for box in boxes], dtype=dtype)
    if any(result[name].shape != (len(boxes), SIZE, SIZE) for name in PLANES):
        raise ValueError("A stamp extends outside the image")
    return result


@contextmanager
def temporary_output(path):
    with NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=path.suffix, delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
    finally:
        temporary.unlink(missing_ok=True)


def save_part(path, save):
    with temporary_output(path) as temporary:
        save(temporary)
        temporary.replace(path)


def retry(read, *args):
    for attempt in range(4):
        try:
            return read(*args)
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2)


def run_jobs(label, jobs, work, threads, started):
    failures = []
    with ThreadPoolExecutor(threads) as pool:
        futures = {pool.submit(work, *job): job for job in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            try:
                future.result()
            except Exception as error:
                failures.append(f"{futures[future]}: {error}")
            if done % 50 == 0:
                print(
                    f"{label}: {done}/{len(jobs)} files, {time.monotonic() - started:.1f} s",
                    flush=True,
                )
    if failures:
        raise SystemExit(f"{label} failed:\n" + "\n".join(failures))


def check_first_image(fs, path, centres):
    full = retry(read_stamps, fs, path, centres, False)
    try:
        partial = retry(read_stamps, fs, path, centres, True)
        if all(np.array_equal(partial[key], full[key], equal_nan=True) for key in PLANES):
            return partial, "matched full read"
        reason = "stamp arrays differed from the full read"
    except Exception as error:
        reason = f"{type(error).__name__}: {error}"
    return full, f"using full reads ({reason})"


def read_npz(path):
    with np.load(path) as data:
        return dict(data)


def check_psf(path, detector):
    with asdf.open(path, memmap=False, lazy_load=True) as doc:
        model = doc["roman"]
        if model["meta"]["instrument"]["detector"] != f"WFI{detector:02d}" or not model["psf"].size:
            raise ValueError(f"Invalid PSF in {path.name}")


def download_psf(fs, detector, dest):
    if dest.exists():
        check_psf(dest, detector)
        return
    with rp.open_asdf(fs, stem(detector, rp.EXAMPLE, "L2") + "_cal.asdf") as cal:
        name = str(cal["meta"]["ref_file"]["epsf"]).removeprefix("crds://")
    if name != PSFS[detector]:
        raise ValueError(f"WFI{detector:02d}: expected {PSFS[detector]}, found {name}")
    with temporary_output(dest) as temporary:
        urllib.request.urlretrieve(rp.CRDS + name, temporary)
        check_psf(temporary, detector)
        temporary.replace(dest)


def check_combined(rows_path, stamps_path, jobs):
    rows = pd.read_parquet(rows_path)
    expected = {(Path(stem(det, n, "L4")).name, det) for det, n in jobs}
    if list(rows.columns) != COLUMNS or set(zip(rows.stem, rows.det, strict=True)) != expected:
        raise ValueError("Incomplete catalog rows")
    stamps = read_npz(stamps_path)
    shape = (len(jobs) // len(DETECTORS), len(STAMP_NAMES))
    if tuple(stamps["names"]) != STAMP_NAMES:
        raise ValueError("Unexpected stamp target order")
    for name, (_, dtype) in PLANES.items():
        if stamps[name].shape != (*shape, SIZE, SIZE) or stamps[name].dtype != dtype:
            raise ValueError(f"Invalid {name} stamp array")
    for axis in ("x", "y"):
        pos, corner = stamps[axis], stamps[f"{axis}0"]
        if (
            pos.shape != shape
            or corner.shape != shape
            or not np.isfinite(pos).all()
            or not np.array_equal(corner, np.round(pos) - rp.CONTROL_HALF)
        ):
            raise ValueError(f"Invalid {axis} stamp positions")


def write_outputs(rows_path, stamps_path, rows, stamps, jobs):
    with temporary_output(rows_path) as row_file, temporary_output(stamps_path) as stamp_file:
        rows.to_parquet(row_file, index=False)
        np.savez(stamp_file, **stamps)
        check_combined(row_file, stamp_file, jobs)
        row_file.replace(rows_path)
        stamp_file.replace(stamps_path)


def print_checks(catalogs, positions, stamps, modes, count, outputs, started):
    for name, (det, ra, dec, _) in TARGETS.items():
        found = sum((distance(catalogs[det, n], ra, dec) < 0.1).any() for n in range(1, count + 1))
        x, y = positions[name][rp.EXAMPLE]
        print(
            f"{name}: {found}/{count} within 0.1″; exposure {rp.EXAMPLE} pixel ({x:.1f}, {y:.1f})"
        )
    for col, name in enumerate(STAMP_NAMES):
        finite = np.isfinite(stamps["sci"][:, col]) & np.isfinite(stamps["err"][:, col])
        print(f"{name}: {count} stamps, {(~finite.all(axis=(1, 2))).sum()} with non-finite pixels")
    for det in DETECTORS:
        print(f"WFI{det:02d}: {modes[det]}")
    for path in outputs:
        print(f"{path.name}: {path.stat().st_size / 1e6:.2f} MB")
    print(f"Total: {time.monotonic() - started:.1f} s")


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exposures", type=int, help="prepare the first N exposures in a test cache"
    )
    args = parser.parse_args()
    count = rp.N_SERIES if args.exposures is None else args.exposures
    if not 1 <= count <= rp.N_SERIES:
        parser.error(f"--exposures must be between 1 and {rp.N_SERIES}")
    suffix = "" if args.exposures is None else f"_test{count}"
    jobs = [(det, n) for n in range(1, count + 1) for det in DETECTORS]
    rows_path = rp.CACHE / f"more_control_rows{suffix}.parquet"
    stamps_path = rp.CACHE / f"more_control_stamps{suffix}.npz"
    psfs = {det: rp.CACHE / f"{Path(name).stem}{suffix}.asdf" for det, name in PSFS.items()}
    outputs = [rows_path, stamps_path, *psfs.values()]
    if all(path.is_file() for path in outputs):
        check_combined(rows_path, stamps_path, jobs)
        for det, path in psfs.items():
            check_psf(path, det)
        print(f"All outputs are complete for {count} exposures.")
        return

    fs = rp.setup()
    parts = rp.CACHE / "more_controls"
    parts.mkdir(exist_ok=True)
    # Exposure 109 supplies the printed reference positions even in a short test.
    catalog_jobs = jobs + ([(det, rp.EXAMPLE) for det in DETECTORS] if count < rp.EXAMPLE else [])
    row_parts = {(d, n): parts / f"rows_{d:02d}_{n:03d}{suffix}.parquet" for d, n in catalog_jobs}
    stamp_parts = {(d, n): parts / f"stamps_{d:02d}_{n:03d}{suffix}.npz" for d, n in jobs}

    def catalog_job(det, n):
        rows = retry(read_catalog, fs, det, n)
        save_part(row_parts[det, n], lambda path: rows.to_parquet(path, index=False))

    missing = [job for job, path in row_parts.items() if not path.exists()]
    print(f"Catalogs: {len(row_parts) - len(missing)} saved; {len(missing)} to read.", flush=True)
    run_jobs("Catalogs", missing, catalog_job, 8, started)
    catalogs = {job: pd.read_parquet(path) for job, path in row_parts.items()}
    positions = {
        name: {n: fixed_pixel(catalogs[det, n], ra, dec) for d, n in catalog_jobs if d == det}
        for name, (det, ra, dec, _) in TARGETS.items()
    }

    def stamp_job(det, n, partial=None):
        path = stem(det, n, "L2") + "_cal.asdf"
        centres = np.stack([positions[name][n] for name in STAMP_NAMES if TARGETS[name][0] == det])
        if partial is None:
            stamps, mode = check_first_image(fs, path, centres)
            stamps["mode"] = mode
            print(f"WFI{det:02d}: {mode}", flush=True)
        else:
            stamps = retry(read_stamps, fs, path, centres, partial)
        save_part(stamp_parts[det, n], lambda file: np.savez(file, **stamps))

    missing = [job for job, path in stamp_parts.items() if not path.exists()]
    print(f"Images: {len(jobs) - len(missing)} saved; {len(missing)} to read.", flush=True)
    run_jobs("First images", [(d, n) for d, n in missing if n == 1], stamp_job, 4, started)
    modes = {det: read_npz(stamp_parts[det, 1])["mode"].item() for det in DETECTORS}
    for partial, threads in ((True, 8), (False, 4)):
        todo = [
            (d, n, partial)
            for d, n in missing
            if n != 1 and (modes[d] == "matched full read") == partial
        ]
        run_jobs("Partial images" if partial else "Full images", todo, stamp_job, threads, started)
    run_jobs("PSFs", list(psfs.items()), lambda d, p: retry(download_psf, fs, d, p), 2, started)

    rows = pd.concat([catalogs[job] for job in jobs], ignore_index=True)
    per_image = {job: read_npz(path) for job, path in stamp_parts.items()}
    stamps = {
        key: np.stack(
            [np.concatenate([per_image[d, n][key] for d in DETECTORS]) for n in range(1, count + 1)]
        )
        for key in (*PLANES, "x0", "y0", "x", "y")
    }
    stamps["names"] = np.array(STAMP_NAMES)
    write_outputs(rows_path, stamps_path, rows, stamps, jobs)
    for path in (*row_parts.values(), *stamp_parts.values()):
        path.unlink(missing_ok=True)
    print_checks(catalogs, positions, stamps, modes, count, outputs, started)


if __name__ == "__main__":
    main()
