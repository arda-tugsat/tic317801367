# TIC 317801367: a star disguised as a planet

Data, code, dated records and an interactive 3D model for the paper

> **A Star Disguised as a Planet: Gaia DR4 Weighs the Jupiter-sized Transiting Companion of the Triple TIC 317801367**
> Arda Tuğsat (2026). [arXiv:2612.18653](https://arxiv.org/abs/2612.18653) · [PDF](paper/tic317801367_final.pdf) · Data: [doi:10.5281/zenodo.24982208](https://doi.org/10.5281/zenodo.24982208)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24982208.svg)](https://doi.org/10.5281/zenodo.24982208)

<p align="center"><img src="docs/media/model.jpg" alt="The 3D model: the F star, its transiting M-dwarf companion and the outer M dwarf with their orbits" width="720"></p>

The F star TIC 317801367 ($G = 13.09$, 741 pc) dims by 1.15% for 3.7 h every 11.62 days in eight TESS sectors from 2018 to 2026. The transiting body is Jupiter-sized (1.41 $R_\mathrm{J}$). Gaia DR4's 64 epoch radial velocities, taken at the period and phase of the transits, weigh it at $0.102 \pm 0.019\,M_\odot$, so it is a star. The Gaia epoch astrometry also shows a third star on a 790-day orbit. The two orbits are inclined to each other by at least 14°, so the transits are a passing phase of a precession cycle more than a thousand years long.

**Interactive 3D model:** <https://arda-tugsat.github.io/tic317801367/> (or open `docs/index.html` locally).

<p align="center"><img src="docs/media/figure1.png" alt="Figure 1 of the paper: the transit in all eight TESS sectors" width="720"></p>

## Contents

| Folder | What is in it |
|---|---|
| `paper/` | The paper: `tic317801367_final.pdf`, its LaTeX source as submitted to arXiv (`arxiv-source/`), the scripts and inputs that build it and every number in it (`final/`, `make_tables_v4.py`, `make_tables_v5.py`), and the figures with their script (`figures_v5/`, `make_figs_v5.py`). |
| `docs/` | The interactive 3D model (static web page, no dependencies), served by GitHub Pages. |
| `src/` | Analysis code: transit search, photometry, pixel tests, transit fit, Gaia DR4 tests, the checks of the final paper (`src/final/`). |
| `results/` | Result files (JSON, CSV, NPZ). A few earlier versions, which the scripts in `paper/` still read, are kept and say so in their names (`_v1_...`). |
| `gaia-dr4-data/` | The Gaia DR4 epoch data of the target and the control stars, the runs of the pre-registered tests, and the simulations that tested them before the release. |
| `data/` | TESS PRF models and other inputs. |
| `catalogs/` | The ExoFOP TOI list as downloaded on 2026-11-30, before the discovery was reported. |
| `research/` | The dated record of the detection criteria: the pre-registration, its two addenda, the SHA-256 hash lists of the frozen code and the OpenTimestamps proof. |
| `MANIFEST-SHA256.txt` | SHA-256 hash and size of every file. |

## Where the evidence for each claim is

| What the paper says | Where the evidence is |
|---|---|
| How the paper is built, and every number in it | `paper/final/README.md`, `paper/final/build_final.sh`, `paper/final/numbers.tex`, `paper/final/numbers_new.tex` |
| The transit search that found the signal | `src/search_gpu.py`, `src/search.py`, `src/gpu_bls.py`; the command lines of the runs in `src/README.md` |
| The star was not a TESS candidate on 2026-11-30 | `catalogs/toi_snapshot_20261130_0125.csv` |
| The dimming is on the F star, not the red dwarf | `results/twoap_317801367.json`, `results/pixel_317801371.json`, `results/pixel_maps_317801371.npz`, `results/rotation_maps_317801371.npz`, `results/prf_317801367.json`; code `src/two_aperture.py`, `src/prf_test.py`, `src/pixel_test.py` |
| The transit fit (Table 3) | `results/fitF_317801367.json`, light curves `results/apA_317801367_s*.npz`; code `src/fit_fstar.py` |
| Checks of the transit fit: free limb darkening, TESS PRF dilution, TGLC | `results/final_fitF_ld_*.json`, `results/final_prf_*.json`, `results/final_fitF_prf_*.json`, `results/final_tglc_depth.json`; code in `src/final/`; PRF models in `data/tess_prf/` |
| Transit times and ephemeris (Table A1) | `paper/data/transit_times.csv` (the 18 printed times, taken from `b_events` in `results/system_317801367.json`; code `src/system_search.py`); the ephemeris is the linear fit to them in `paper/make_tables_v4.py`. `results/ttimes_317801367.csv` and `results/ephem_317801367.json` are an earlier look at 14 transits and are not the source of the table |
| Gaia saw a transit in 2017 | `results/dr4_gaia_transit_epochs.json`, `results/dr4_night3_gaia_transit.json` |
| The outer orbit in the Gaia astrometry, tested against 600 control stars | `gaia-dr4-data/live/report_run2_controls/`, `gaia-dr4-data/live/dayone_run2_controls.log`; code `src/dr4/run_day_one.py`; controls `gaia-dr4-data/live/controls.ecsv` |
| The velocity signal, its significance and the 120 control stars | `results/dr4_night2_rv.json`, `results/dr4_night2_rv_controls.json`, `results/dr4_night2_rv_nulls.json`, `results/dr4_night3_rv_adopted.json`; controls `gaia-dr4-data/live/controls_rv.ecsv` |
| The 69 epoch velocities with the re-extractions | `results/dr4_night2_rvs_spectra.json`; Gaia epoch spectra and velocities in `gaia-dr4-data/live/dlstd_target_EPOCH_SPECTRUM_RVS/` and `gaia-dr4-data/live/dlstd_target_EPOCH_PARAMETERS_RVS_SINGLE/` |
| Mass, radius and the class of Ab (Table 5) | `results/dr4_night3_class_mc.json`, `results/dr4_night3_class_mc_loginterp.json`, `results/dr4_night3_class_quad.json` |
| The alternatives: bright B, B an eclipsing pair, a wider pair (Table 6) | `results/dr4_night3_alternatives.json`, `results/final_alternatives_qfix.json`, `results/final_density_q_fix.json`, `results/dr4_night3_cmd*.json` |
| Mutual inclination, precession, the hint of a changing transit | `results/dr4_night2_mutual_inclination.json`, `results/dr4_night2_precession*.json`, `results/dr4_night3_cycle*.json`, `results/dr4_night2_tdv*.json` |

## The tests were fixed before Gaia DR4 was released (2026-12-02)

- `research/05_DR4_PREREGISTRATION.md` and `research/05b_ADDENDUM1.md`: the tests, thresholds and control-star selections, written before the release.
- `research/ADDENDUM1_SHA256.txt`: SHA-256 hashes of the final code of those tests.
- `research/ADDENDUM1_final.ots`: an OpenTimestamps proof that this hash list existed on 2026-12-01. Check it with the OpenTimestamps client: `ots verify research/ADDENDUM1_final.ots`.
- `research/05c_ADDENDUM2_DR4_SCORECARD.md`: how each pre-registered test came out.

These documents are kept exactly as written. In places they name internal working logs, which are not part of this repository.

## What was changed or left out

- **E-mail address in three scripts.** `src/dr4/fetch_dr4.py`, `src/dr4/live_tools.py` and `paper/verify_crossref.py` contained the author's e-mail address, because Crossref and the Gaia archive ask clients for a contact address. In these copies it reads `your.email@example.org`. `src/dr4/fetch_dr4.py` is hashed in `research/ADDENDUM1_SHA256.txt`, so its copy here does not match that hash. The unchanged original, which does, is kept by the author and can be shown on request.
- **Left out because they are public elsewhere:**
  - the TESS light curves, target pixel files and FFI cutouts (MAST; DOIs in the paper);
  - the TESS threshold-crossing-event catalogues;
  - copies of third-party code repositories;
  - the Gaia data-model documentation.
- **Left out because they are other people's work:** texts of other authors' papers used during internal reviews.
- **Left out because they are internal working material:** the working logs, plans and briefs of the analysis, the earlier manuscript versions with their internal review rounds, and superseded copies of scripts and results that nothing here reads.
- **What follows from that:** `paper/make_tables_v4.py` and `paper/make_tables_v5.py` also read the earlier manuscript versions (numbers carried over from the discovery-stage analysis, and checks that quoted wording is unchanged), so they do not run unchanged from this copy. The values they compute are read from `results/` and `gaia-dr4-data/`, and their output is `paper/final/numbers.tex`.

## Running the code

The scripts contain the absolute path of the folder in which they were first run (`C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt`) and of the Gaia data (`C:/Users/tugsat/AppData/Local/exo-hunt/dr4`, which is `gaia-dr4-data/` here). Several of them are frozen by the hash lists in `research/`, so they are not edited. Run them through `src/final/copyenv.py`, which redirects both paths to this copy in memory:

```
python -I -B src/final/copyenv.py <script.py> [args...]
```

Use Python 3.12 with the package versions listed in the paper's Software section. The command lines of the discovery-stage runs are in `src/README.md`.

## AI use

The analysis code, the figures and the text were produced with AI research assistants (a combination of Anthropic Claude models and open-weight frontier models, used in the Hermes Agent framework and in Claude Code) working under the author's direction. AI models that had taken no part in the analysis checked the code and the manuscript. The paper says this in its acknowledgments.

## Citation and licences

Please cite the paper (see `CITATION.cff`). Code is under the Apache License 2.0 (`LICENSE`). The paper, figures, results and records are under CC BY 4.0. Third-party data keep their providers' terms (`LICENSE-DATA.md`).
