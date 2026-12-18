# Hunting planets around white dwarfs with Roman

![Roman's view of the Large Magellanic Cloud](rally_data/images/roman_lmc_nasa.jpg)

*Roman's image of the Large Magellanic Cloud (NASA, 7 December 2026). Credits below.*

A white dwarf is what remains of a star like the Sun: a core about the size of the Earth.
A planet passing in front of one can hide most or all of its light, but only for a few
minutes. The Nancy Grace Roman Space Telescope's survey of the Galactic bulge will watch
thousands of white dwarfs for these dips.

This repository contains three independent Roman Rally challenge notebooks (December 2026)
and three guided tutorials for the Roman Research Nexus. The Rally notebooks use real
Roman data from the telescope's first months. Each gives you a starting solution to
improve and a scoring cell to test it.

## The notebooks

### Rally challenges

| Notebook | What you do |
|---|---|
| [`01_planet_hunt.ipynb`](01_planet_hunt.ipynb) | Measure how precise Roman's light curves are, see a planet larger than its star, then write your own planet search. **Challenge 1:** one night of real stars from the Large Magellanic Cloud. **Challenge 2:** a full survey season of a white dwarf in the bulge. |
| [`02_colors_and_motion.ipynb`](02_colors_and_motion.ipynb) | Pick out white dwarfs by color and motion. **Challenge 1:** calibrate Roman against Hubble's standard stars. **Challenge 2:** measure how fast three nearby white dwarfs move across the sky. |
| [`03_raw_images_to_light_curve.ipynb`](03_raw_images_to_light_curve.ipynb) | Turn 216 raw Roman images of a real white dwarf into a light curve, and find out how a few bad pixels can fake a planet. Your light curve can then be searched in Notebook 1. |

You can start with any of the three Rally notebooks. Notebook 1 is the main planet hunt.

### Guided tutorials on the Roman Research Nexus

| Notebook | What you do |
|---|---|
| [From Roman Data Products to Reliable Stellar Light Curves](roman_data_products/explore_roman_products.ipynb) | Explore Roman data products, build a white dwarf light curve from 216 exposures, and test photometry on nine control stars. |
| [Finding the Faint Stars That Roman's Catalogs Miss](roman_data_products/find_faint_stars.ipynb) | Stack 216 exposures of the Large Magellanic Cloud to find faint stars and measure their light curves. Compare blending with a real bulge field and test transit recovery in a simulated bulge survey season. |
| [Public Tools for Finding Transits in Crowded Roman Images](roman_data_products/public_roman_tools.ipynb) | Compare aperture photometry, our PSF fit, CrowdPhot and Dazzle on the same injected transits. Check the Roman dumo correction in a separate 24-exposure test. |

On the Nexus, run the tutorials from `roman_data_products/` in the order shown. Use a
medium Nexus server when rebuilding the faint-star caches. The public-tools tutorial can
reproduce its figures from the saved results without Julia or the input caches. To
rerun the tools, build the caches from the first two tutorials and follow the
[installation and rebuild steps](roman_data_products/README.md#testing-public-tools).
The [tutorial setup guide](roman_data_products/README.md) also covers preparing the
control-star data and gives timings by step.

## Getting started

The three Rally notebooks need Python 3 with numpy, pandas, matplotlib and astropy. They
have been tested with Python 3.11 and 3.12.

**On your own computer**

```bash
git clone https://github.com/Zifan-Lin/roman-rally-wd-planets.git
cd roman-rally-wd-planets
pip install -r requirements.txt
jupyter lab
```

If you use conda, `conda install numpy pandas matplotlib astropy jupyterlab` works too.

**On the Roman Research Nexus**

Log in, open a terminal, and run the `git clone` and `cd` lines above. In the file browser,
open the Rally notebooks from the repository root or the guided tutorials from
`roman_data_products/`. If a Rally notebook is missing a package, run
`pip install -r requirements.txt` in the terminal from the repository root. Notebook 3 has
one extra cell that reads a full Roman exposure straight from the public archive. It runs
only on the Nexus. Elsewhere, skip it.

Keep the `rally_data` folder next to the Rally notebooks so they can read their data.

## How the challenges work

Each challenge has a function for you to rewrite, for example a planet search that takes
`(time, flux)` and returns `(score, time of the best dip)`, or adds the orbital period for full
credit. Keep its inputs and outputs the same, rerun the scoring cell, and compare your grade with
the starting one. The notebooks
suggest ideas, but any approach is welcome.

The answer files (`rally_data/*answers.csv`) are there because the scoring cells need
them. Looking at them spoils the fun.

## What is in `rally_data`

| Files | Contents |
|---|---|
| `lmc_light_curves.npz`, `lmc_stars.csv` | Light curves of 1,800 stars in the Large Magellanic Cloud: 315 Roman exposures of 66 seconds in the F146 filter, 29–30 November 2026 |
| `lmc_challenge/`, `lmc_challenge_answers.csv` | 60 more such light curves, 40 with planets added on purpose |
| `noise_forecast.csv` | The pre-launch forecast of Roman's precision |
| `white_dwarf_light_curve.csv`, `white_dwarf_stamps.npz`, `white_dwarf_field.fits` | A white dwarf with a helium atmosphere (Gaia DR4 4657977695738959104) observed 216 times on 17 November 2026: its light curve, cutout images with quality flags, and the surrounding field |
| `season_challenge.npz`, `season_noise_only.npz`, `season_answers.csv` | Simulated season-long light curves of bulge white dwarfs (8,390 exposures, one every 12.1 minutes), 20 of 30 with planets |
| `hubble_spectra/` | Hubble CALSPEC spectra of four standard white dwarfs |
| `roman_standards.csv` | Roman's measurements of those four stars, October 2026 |
| `roman_filters.csv` | Throughput of Roman's eight imaging filters |
| `moving_white_dwarfs/` | Roman cutouts (F062, F106, F158) of three white dwarfs in the bulge fields, with their Gaia positions and motions |
| `images/` | The pictures shown in the notebooks |

## Credits

- **Roman data:** NASA's Nancy Grace Roman Space Telescope, from the Barbara A. Mikulski
  Archive for Space Telescopes ([MAST](https://archive.stsci.edu/)). Light curves and
  cutouts were made with a planet-search pipeline under development by Zifan Lin.
- **Large Magellanic Cloud image:** NASA, STScI, Caltech/IPAC; Image Processing: Alyssa
  Pagan (STScI), Joseph DePasquale (STScI), Robert Hurt (Caltech/IPAC), Dario Fadda
  (STScI), Maxime Rizzo (NASA-GSFC), Rachel Akeson (Caltech/IPAC), Andrea Bellini (STScI).
- **Other pictures** (`crowding.png`, `galactic_center_white_dwarf.png`,
  `lmc_white_dwarf.png`): made from Roman images for this project.
- **Hubble standard stars:** the CALSPEC database of Hubble flux standards (STScI).
- **Gaia:** this work has made use of data from the European Space Agency (ESA) mission
  Gaia (https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and
  Analysis Consortium (DPAC, https://www.cosmos.esa.int/web/gaia/dpac/consortium).
  Funding for the DPAC has been provided by national institutions, in particular the
  institutions participating in the Gaia Multilateral Agreement.
- **Roman filter throughputs:** Pandeia, the exposure-time calculator of STScI.
- **White dwarf properties:** the [Montreal White Dwarf Database](https://www.montrealwhitedwarfdatabase.org/).
- **Bulge white dwarf settings:** [Lin & Daylan (2026), arXiv:2609.09481](https://arxiv.org/abs/2609.09481).
- **WD 1856+534 b:** [Vanderburg et al. (2020), Nature](https://scixplorer.org/abs/2020Natur.585..363V/abstract).

## License

The code in the notebooks is released under the MIT license (see [LICENSE](LICENSE)). The
data come from public archives and remain credited to their sources above. The NASA image
is used under NASA's media guidelines.

Questions: open an issue on this repository, or ask Zifan Lin at the Rally.
