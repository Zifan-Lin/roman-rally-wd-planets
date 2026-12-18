# From Roman Data Products to Reliable Stellar Light Curves

What would you check if a white dwarf appeared 5% fainter in a single exposure?
[Explore the notebook](explore_roman_products.ipynb) using Roman's 17 November 2026 series in
the Large Magellanic Cloud (program 1018, 216 F146 exposures of 66 s, with the white dwarf
on WFI13). The notebook is written for scientists new to Roman data.

1. Follow the archive products from detector reads to calibrated images, catalogs, coadds
   and a color image.
2. Build the white dwarf's light curves from the exposure catalogs and calibrated images.
   Compare aperture and PSF photometry on about 100 nearby stars. Use the pixel flags, a deep
   reference image and independent extractions to diagnose apparent dips.
3. Test the extractions on nine controls. Separate reports for constant stars, eclipsing
   binaries and δ Scuti variables show residuals by method. The variable-star reports
   compare the Roman fits with shifted and scaled OGLE I-band templates where usable.

## Running it

Run the cells in order from this folder on the [Roman Research Nexus](https://roman.science.stsci.edu).
The notebook reads from the public Roman archive on AWS (`s3://stpubdata`, no login).
Its helpers are in `roman_products.py`. The Nexus provides numpy, pandas, matplotlib, astropy,
scipy, asdf, roman_datamodels, s3fs, pyarrow and photutils. The empirical PSF results use
Photutils 3.1.1. Section 2.5 uses the 216 calibrated exposures to build a PSF on a grid three
times finer than the detector pixels. It shows how the training stars were cleaned and compares
independent fits from even- and odd-numbered exposures. The light-curve fits use up to eight
processes, capped by the available CPUs and memory. Lower `roman_products.WORKERS` after
the setup cell to use fewer processes.

After a `git pull`, rerun the updated setup cell in the same kernel to reload `roman_products.py`.
If you already built `lc`, you can go straight to the white dwarf preview in section 2.2.

Run `python prepare_more_controls.py` once before the control-loading cell in section 3.

| Step | First run | Later runs |
|---|---|---|
| 1.1–1.6 · Archive, one exposure, catalogs, coadds and color image | A few minutes | Same |
| 2.2 · Read 216 exposure catalogs and plot the white dwarf | About 5 minutes | Seconds (`cache/catalog_rows.parquet`, 25 MB) |
| 2.3 · Cut a 40″ box from each of 216 calibrated images | About 15 minutes, resumes if interrupted | Seconds (`cache/stamps.npz`, about 350 MB) |
| 2.4–2.10 · Aperture and PSF photometry, diagnostics and the search light curve (`cache/white_dwarf_light_curve.csv`) | A few minutes, plus a 67 MB download of Roman's PSF model in section 2.5 | A few minutes (`cache/roman_wfi_epsf_0420.asdf`). The sky and transit recovery cells take under a minute. |
| `prepare_more_controls.py` · Prepare catalogs, stamps and PSFs for six control stars | Still awaiting a timing on the Nexus. Resumes if interrupted. | Reuses `cache/more_control_rows.parquet`, `cache/more_control_stamps.npz`, `cache/roman_wfi_epsf_0366.asdf` and `cache/roman_wfi_epsf_0429.asdf` |
| 3 · Read the 216 catalogs around the three original controls | A few minutes | Seconds (`cache/control_rows.parquet`, under 1 MB) |
| 3 · Cut 61 × 61 pixel boxes around two original controls from the 216 images | About 10–15 minutes, resumes if interrupted | Seconds (`cache/control_stamps.npz`, 19 MB) |
| 3.1–3.4 · Photometry, the three reports and the all-nine comparison | About two minutes after the inputs are prepared | Same |

Inputs and figures are saved in `cache/` and `figures/` and stay out of git. The first
notebook keeps its original output filenames across section changes.

## Finding fainter stars

[Open Finding the Faint Stars That Roman's Catalogs Miss](find_faint_stars.ipynb).
The notebook stacks the 216 LMC exposures, subtracts the halos and diffraction spikes of
saturated and bright off-image stars, and searches below the single-exposure catalog limit.
Light curves from five separated LMC stars and two blends supply the noise for a 70-day
simulated bulge transit survey. The figures show which planets the season search recovers.

The magnitude panels show the Lin & Daylan (2026) sample through its limit of
$J_{\mathrm{AB}} = 25.9$. The table's percentages refer to that sample. The color ranges
come from a separate calculation using model spectra and dust.

Run the cells in order from this folder. Use the medium Nexus server for a rebuild.
On a laptop, allow about 9 minutes of processing with the cached archive inputs and
color stacks in place. Calculations use up to eight worker processes, with one per available
CPU and one per 4 GiB of usable RAM, and a minimum of one. Set `faint_stars.WORKERS = 2` in
the setup cell to cap that count at two. Catalog and color cutout reads use eight threads.
Each step reuses a matching cache. Color-stack downloads resume from completed cutouts.

The Gaia comparison uses `lmc_gaia_dr4.csv`, with astrometry and photometry from Gaia DR4
(ESA/Gaia/DPAC). The query selected all entries from `gaiadr4.gaia_source` within 0.0095° of
RA 80.55666°, Dec −69.76401°.

The notebook stores these results in `cache/`.

- `lmc_catalog_depth.npz` contains the three catalog histograms.
- `lmc_stack.npz`, `lmc_stars.npz` and `lmc_injected.npz` contain the F146 stack, detections and injected-star tests.
- `lmc_F087.npz` and `lmc_F062.npz` contain the color stacks. Interrupted downloads resume from completed cutouts, which are removed after stacking.
- `lmc_F087_flux.npz` and `lmc_F062_flux.npz` contain color measurements with halos subtracted. The corresponding files ending in `_before_flux.npz` contain measurements with halos left in.
- `lmc_light_curves.npz` contains the F146 measurements.
- `white_dwarf_like_light_curves.csv` holds the seven normalized light curves with BJD_TDB times and flags.
- `lmc_planets.npz` contains the planet recovery trials and trial numbers used to recreate the light curves.
- `lmc_planet_examples.npz` contains the three illustrative seasons and their best fits.

The notebook saves thirteen figures under `figures/`. Figure 9 compares the neighbors'
light with a white dwarf's own light in a 0.22″ radius aperture. The notebook samples
random positions in the LMC stack. It reads the measurements of the survey fields
from `measured_blending.csv`.

- `bulge_field_exposures.csv` lists the public Roman commissioning exposures in
  program 1054 on 29–30 September 2026. Each field has 35 F146 exposures on WFI13.
- `predicted_blending.csv` and `predicted_blending_summary.csv` give the forecast
  distributions, percentiles and typical white dwarf colors from Lin & Daylan
  (revised version, in review).
- `predicted_magnitudes_by_field.csv` gives the forecast white dwarf magnitude
  distribution used to turn nearby light into ratios.
- `measured_blending.csv` gives the neighbors' light from detected stars and the
  ceiling estimated from the median cutout. Both are in DN/s in the same aperture.
  The Galactic Center measurements are provided for inspection. The notebook
  omits that field because its detections fell below the repeatability requirement
  at F146 19–20. A missing ceiling means the median image lacked usable pixels in
  that aperture.

Run `python prepare_bulge_blending.py` from this folder to rebuild the survey-field
measurements. The script uses the LMC notebook's in-focus PSF in `cache/`, reads
catalog columns and compressed cutout ranges from the public Roman archive, and
reuses complete cutouts and matching searches. The timed run used existing bulge
cutouts. Their star search and injection checks took about eight minutes on a Mac.
The Galactic Center run took about twelve minutes including archive reads.
The script caps archive reads at 1 GB. A fresh download of both fields is unlikely
to fit within that cap, so use the existing bulge cutouts when available.

## Testing public tools

[Open Public Tools for Finding Transits in Crowded Roman Images](public_roman_tools.ipynb).
The same injected transits test aperture photometry, our PSF fit, CrowdPhot and Dazzle on
the 216 F146 cutouts. A separate 24-exposure test checks the Roman dumo correction.
Run from this directory. The included results reproduce the five figures without
requiring Julia or the input caches. Their labels and measurements come from the
tested LMC run. For fresh results, use the completed caches from the first two notebooks.
The notebook checks that the light curves use the same inputs, hosts and event exposures.

To make fresh results, install the two pinned tools and run the known-answer tests before
using the cutouts.

```bash
bash install_tools.sh
python -m pytest -q test_roman_tools.py
```

The installer puts Julia, the CrowdPhot package and the Dazzle checkout in
`cache/tools/`. Use the Nexus Python environment or a disposable local environment with
the earlier notebooks' packages. Use an environment that matches the finished caches
to avoid numerical differences in their cache keys. Set `rebuild_tools = True` to rerun
both tools with the current inputs. On the Nexus, set `full_dumo = True` to use all 216
exposures in the dumo test.

After installation, the measured steps on the test Mac took about 1½ minutes for the
baseline, 6 minutes for the 24 dumo reads and fits, 6½ minutes for the four CrowdPhot
fits, and 1½ minutes for Dazzle. The saved results take seconds to load once the
original caches are available. Full-series dumo timings on Nexus are pending.
