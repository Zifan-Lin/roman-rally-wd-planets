"""Known-answer checks for building an ePSF from crowded star cutouts."""

import unittest

import numpy as np
import roman_products as rp
from photutils.background import LocalBackground, MMMBackground
from photutils.psf import ImagePSF, SourceGrouper


class EmpiricalPSFTest(unittest.TestCase):
    def test_recovers_width_and_encircled_light_from_crowded_images(self):
        axis = np.arange(-96, 97) / 8
        radius = np.hypot(axis[:, None], axis)
        # A known effective PSF with a narrow core and faint, broader wings.
        data = np.exp(-0.5 * (radius / 0.78) ** 2) + 0.014 * np.exp(-0.5 * (radius / 1.8) ** 2)
        truth = ImagePSF(data, oversampling=8)
        phot = rp.psf_photometry(truth, 5, SourceGrouper(25))
        background = LocalBackground(*rp.BACKGROUND, bkg_estimator=MMMBackground())
        yy, xx = np.indices((49, 49), dtype=float)
        error = np.ones_like(xx)
        bad = np.zeros_like(xx, dtype=bool)
        images = []
        for j, (dx, dy) in enumerate(np.ndindex(9, 9)):
            center = 24 + (np.array([dx, dy]) - 4) / 9
            xy = center + [[0, 0], [4.8, -1.4], [-6.1, 3.0]]
            image = np.full_like(xx, 7.0)
            for (x0, y0), flux in zip(xy, (500, 140, 60), strict=True):
                image += truth.evaluate(xx, yy, flux=flux, x_0=x0, y_0=y0)
            result = rp._clean_psf_star(
                image, error, bad, center, xy, phot, truth.copy(), background
            )
            self.assertIsNotNone(result)
            images.append(rp.PSFStarImage(j, 0, *result))

        rebuilt, _ = rp.fit_epsf(images, 3)
        expected, measured = rp.psf_numbers(truth), rp.psf_numbers(rebuilt)
        for key in ("FWHM along x (px)", "FWHM along y (px)"):
            self.assertAlmostEqual(measured[key], expected[key], delta=0.03, msg=key)
        key = "light within 3 px (%)"
        self.assertAlmostEqual(measured[key], expected[key], delta=1.0, msg=key)
