# From raw Roman data to the most precise light curve

`explore_roman_products.ipynb` walks through Roman's data products using the 17 November 2026
time series of a field in the Large Magellanic Cloud (program 1018, 216 F146 exposures of 66 s on
detector WFI13, around a bright DB white dwarf). It then compares light curves of about 100
nearby stars and of the white dwarf made from Roman's exposure catalogs, from our own aperture
photometry and from our own PSF photometry (with our empirical PSF and with the PSF model of
Roman's pipeline), and asks why none reaches the noise the error arrays
predict. Finally it tests the methods on three constant stars, three eclipsing
binaries and three δ Scuti stars. Each class has its own report with
per-extraction residuals. The variable-star reports show residuals against the Roman fit
and the shifted and scaled OGLE I-band template where usable. The notebook is written for
readers new to Roman data.

## Running it

It reads everything from the public Roman archive on AWS (`s3://stpubdata`, no login), so it is
meant for the [Roman Research Nexus](https://roman.science.stsci.edu). Besides numpy, pandas,
matplotlib and astropy it needs `asdf`, `roman_datamodels`, `s3fs`, `pyarrow` and `photutils`,
which the Nexus provides.

Run the cells in order from this folder. Run `python prepare_more_controls.py` once before
section 9. `roman_products.py` holds every function the notebook calls.

| Section | First run | Later runs |
|---|---|---|
| 1-3: archive, one exposure, catalogs, coadds, color image | a few minutes | same |
| 4: read the 216 exposure catalogs | about 5 minutes | seconds (`cache/catalog_rows.parquet`, 25 MB) |
| 5: cut a 40″ box from the 216 calibrated images | about 15 minutes; resumes if interrupted | seconds (`cache/stamps.npz`, about 350 MB) |
| 5-8: photometry, PSF, comparisons | a few minutes, plus a 67 MB download of Roman's PSF model (5.3) | a few minutes (`cache/roman_wfi_epsf_0420.asdf`) |
| 9: read the 216 catalogs again, near the three control targets | a few minutes | seconds (`cache/control_rows.parquet`, under 1 MB) |
| 9: cut 61 × 61 px boxes around two control stars from the 216 calibrated images | about 10-15 minutes; resumes if interrupted | seconds (`cache/control_stamps.npz`, 19 MB) |
| 9.1–9.3: photometry and reports for constant stars, eclipsing binaries and δ Scuti variables | about two minutes after preparation | same |
| `prepare_more_controls.py`: prepare catalogs, fixed-position stamps and PSFs for six more control stars | not yet timed on the Nexus; resumes if interrupted | reuses `cache/more_control_rows.parquet`, `cache/more_control_stamps.npz`, `cache/roman_wfi_epsf_0366.asdf` and `cache/roman_wfi_epsf_0429.asdf` |

Figures are saved in `figures/`. Both `cache/` and `figures/` stay out of git. Delete a file in
`cache/` to read it again from the archive.
