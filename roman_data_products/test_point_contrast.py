"""Known answers for the faint-star point-like check."""

import unittest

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


if __name__ == "__main__":
    unittest.main()
