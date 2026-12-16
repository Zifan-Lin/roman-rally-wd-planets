"""Known answers for faint-star contrast and worker limits."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import faint_stars as fs
import numpy as np
import pandas as pd


class PointContrastTest(unittest.TestCase):
    def setUp(self):
        self.psf = fs.spline(np.exp(-0.5 * (fs.GRID[:, None] ** 2 + fs.GRID**2) / 0.7**2))
        self.y, self.x = (np.indices((80, 80)) + 0.5) / 2 - 0.5

    def ratios(self, image, x, y, flux):
        stack = {"mean": image, "empty": np.zeros_like(image, dtype=bool)}
        stars = pd.DataFrame({"x": x, "y": y, "flux": flux})
        return fs.point_contrast(stack, stars, np.zeros_like(image), 0, self.psf)

    def star(self, x, y):
        return self.psf.ev(self.y - y, self.x - x)

    def test_isolated(self):
        x, y = 19.3, 20.2
        ratio = self.ratios(10 * self.star(x, y), [x], [y], [10])
        np.testing.assert_allclose(ratio, 1)

    def test_equal_close_pair(self):
        x, y = [19.3, 20.8], 20.2
        ratio = self.ratios(10 * (self.star(x[0], y) + self.star(x[1], y)), x, [y, y], [10, 10])
        self.assertTrue(np.all(ratio >= 0.5), ratio)

    def test_smooth_blob(self):
        x, y = 19.3, 20.2
        image = 10 * np.exp(-((self.x - x) ** 2 + (self.y - y) ** 2) / (2 * 6**2))
        ratio = self.ratios(image, [x], [y], [10])
        self.assertLess(ratio[0], 0.3)

    def test_subtract_star_over_twice_as_bright(self):
        x, y = [19.3, 20.8], 20.2
        image = 30 * self.star(x[0], y) + 10 * self.star(x[1], y)
        ratio = self.ratios(image, x, [y, y], [30, 10])
        self.assertAlmostEqual(ratio[1], 1)


class WorkerCountTest(unittest.TestCase):
    def test_worker_caps(self):
        gib = 1024**3
        cases = (
            (2, 16 * gib, None, None, 8, 2),
            (8, 64 * gib, None, None, 8, 8),
            (24, 128 * gib, None, None, 24, 8),
            (8, 10 * gib, None, None, 8, 2),
            (16, 64 * gib, 2, None, 8, 2),
            (16, 64 * gib, None, 15 * gib, 8, 3),
            (16, 64 * gib, None, None, 3, 3),
            (8, 2 * gib, None, None, 8, 1),
            (8, None, None, None, 8, 1),
            (8, None, None, 64 * gib, 8, 1),
            (8, 64 * gib, 0, None, 8, 1),
        )
        for cpus, memory, quota, limit, manual, expected in cases:
            with (
                self.subTest(cpus=cpus, memory=memory, quota=quota, limit=limit, manual=manual),
                patch.object(fs.rp.sys, "platform", "linux"),
                patch.object(fs.rp, "_available_cpus", return_value=cpus),
                patch.object(fs.rp, "_physical_memory", return_value=memory),
                patch.object(fs.rp, "_cgroup_limits", return_value=(quota, limit)),
                patch.object(fs, "WORKERS", manual),
            ):
                self.assertEqual(fs.rp.worker_count(), expected)

    def test_cpu_affinity_and_fallback(self):
        with patch.object(fs.rp.os, "sched_getaffinity", return_value={1, 4}, create=True):
            self.assertEqual(fs.rp._available_cpus(), 2)
        with (
            patch.object(fs.rp.os, "sched_getaffinity", side_effect=OSError, create=True),
            patch.object(fs.rp.os, "process_cpu_count", return_value=3, create=True),
        ):
            self.assertEqual(fs.rp._available_cpus(), 3)

    def test_mac_memory_fallback(self):
        with (
            patch.object(fs.rp.sys, "platform", "darwin"),
            patch.object(fs.rp.os, "sysconf", side_effect=ValueError),
            patch.object(fs.rp.subprocess, "check_output", return_value=b"17179869184"),
        ):
            self.assertEqual(fs.rp._physical_memory(), 16 * 1024**3)

    def test_cgroup_v2_affinity_quota_and_memory_hierarchy(self):
        with TemporaryDirectory() as tmp:
            proc = Path(tmp)
            mount = proc / "test mount"
            leaf = mount / "slice" / "job"
            leaf.mkdir(parents=True)
            escaped = str(mount).replace(" ", r"\040")
            (proc / "cgroup").write_text("0::/slice/job\n")
            (proc / "mountinfo").write_text(f"1 0 0:1 / {escaped} rw - cgroup2 cgroup rw\n")
            (leaf / "cpu.max").write_text("max 100000")
            (leaf / "memory.max").write_text("max")
            (leaf.parent / "cpu.max").write_text("275000 100000")
            (mount / "cpu.max").write_text("800000 100000")
            (mount / "memory.max").write_text(str(10 * 1024**3))
            self.assertEqual(fs.rp._cgroup_limits(proc), (2, 10 * 1024**3))

    def test_cgroup_v1_bind_mounts_cpu_and_memory(self):
        with TemporaryDirectory() as tmp:
            proc = Path(tmp)
            cpu, memory = proc / "cpu", proc / "memory"
            (cpu / "job").mkdir(parents=True)
            (memory / "job").mkdir(parents=True)
            (proc / "cgroup").write_text("4:memory:/parent/job\n3:cpu,cpuacct:/parent/job\n")
            (proc / "mountinfo").write_text(
                f"1 0 0:1 /parent {cpu} rw - cgroup cgroup rw,cpu,cpuacct\n"
                f"2 0 0:2 /parent {memory} rw - cgroup cgroup rw,memory\n"
            )
            (cpu / "job" / "cpu.cfs_quota_us").write_text("-1")
            (cpu / "job" / "cpu.cfs_period_us").write_text("100000")
            (cpu / "cpu.cfs_quota_us").write_text("325000")
            (cpu / "cpu.cfs_period_us").write_text("100000")
            (memory / "job" / "memory.limit_in_bytes").write_text(str(2**63 - 4096))
            (memory / "memory.limit_in_bytes").write_text(str(8 * 1024**3))
            self.assertEqual(fs.rp._cgroup_limits(proc), (3, 8 * 1024**3))

    def test_catalog_order_cache_reuse_and_stamp_worker_cap(self):
        with TemporaryDirectory() as tmp:
            cache = Path(tmp)
            settings = fs.FIELDS["lmc"]
            (cache / settings["psf"]).touch()
            rows_path = cache / settings["rows"]
            pd.DataFrame({"stem": ["stale_partial_cache"]}).to_parquet(rows_path)

            def catalog(archive, n):
                return pd.DataFrame({"stem": [f"{n:03d}"], "value": [n]})

            def stamp(archive, n, x, y, path):
                image = np.full((2, 2), n)
                np.savez(
                    path, sci=image, err=np.ones_like(image), dq=np.zeros_like(image), x0=x, y0=y
                )

            curve_rows = {
                "stems": ["001", "002", "003"],
                "x_psf": np.arange(3).reshape(3, 1),
                "y_psf": np.arange(3).reshape(3, 1),
            }
            with (
                patch.object(fs, "CACHE", cache),
                patch.object(fs, "worker_count", return_value=2) as limit,
                patch.object(fs, "ThreadPoolExecutor", wraps=fs.ThreadPoolExecutor) as reads,
                patch.object(fs.rp, "N_SERIES", 3),
                patch.object(fs.rp, "_one_catalog", side_effect=catalog) as read,
                patch.object(fs.rp, "catalog_light_curves", return_value=curve_rows) as curves,
                patch.object(fs.rp, "cut_stamps", wraps=fs.rp.cut_stamps) as cut,
                patch.object(fs.rp, "_stamp", side_effect=stamp) as cut_one,
            ):
                archive = object()
                fs.prepare_inputs(archive, "lmc")
                self.assertEqual(read.call_count, 3)
                self.assertEqual(cut_one.call_count, 3)
                cut.assert_called_once_with(
                    archive, curves.return_value, cache=cache / settings["stamps"], threads=2
                )
                reads.assert_called_once_with(8)
                limit.assert_called_once_with()  # stamp downloads
                self.assertEqual(pd.read_parquet(rows_path).value.tolist(), [1, 2, 3])
                with np.load(cache / settings["stamps"]) as stamps:
                    np.testing.assert_array_equal(stamps["sci"][:, 0, 0], [1, 2, 3])
                written = rows_path.stat().st_mtime_ns
                self.assertEqual(fs._input_catalogs(archive, rows_path).value.tolist(), [1, 2, 3])
                fs.prepare_inputs(archive, "lmc")
                self.assertEqual(read.call_count, 3)
                self.assertEqual(cut_one.call_count, 3)
                self.assertEqual(rows_path.stat().st_mtime_ns, written)
                reads.assert_called_once_with(8)
                limit.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
