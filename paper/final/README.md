# How the paper is built

`paper/tic317801367_final.tex` and `.pdf` are built from the source fragments in `paper/final/src/` (`f00_preamble.tex` to
`f10_appendix.tex`), the numbers in `paper/final/numbers.tex` and `numbers_new.tex`, the bibliography `paper/final/bib.tex` and the
figures in `paper/figures_v5/` (made by `paper/make_figs_v5.py`).

## Build

```
bash paper/final/build_final.sh
```

The chain:

1. `make_numbers_final.py` runs `paper/make_tables_v5.py` (which runs `paper/make_tables_v4.py`) and writes `numbers.tex`,
   `numbers_listing.txt` and the tables `tab_*.tex`. Two inputs are replaced in memory: the alternatives are read from
   `results/final_alternatives_qfix.json`, and the list of coming transits starts on the release date, 2026-12-08.
2. `make_numbers_new.py` writes `numbers_new.tex`: the numbers of the checks in the table below.
3. `assemble_final.py` joins the fragments into `paper/tic317801367_final.tex`, builds `bib.tex` and checks references, labels,
   macros, citations and the length of the abstract. Once `src/final/release/release.json` holds the Zenodo DOI, it adds the
   archive links to the Data and code paragraph.
4. tectonic builds the PDF; the page renders and `paper/scans/overhang_scan.py` check the layout.

`paper/final/make_arxiv_upload.py` then writes the arXiv package (`paper/arxiv-source/` in this repository).

## Checks computed for this paper

| Item | Script | Result file |
|---|---|---|
| Transit-fit density includes the mass of the transiting body: H0 predicts 0.77 g/cm3 (not 0.71); the K/transit likelihood factor of H1 becomes 1.00 (was 1.04); every P(H1) is rescaled | `src/final/density_q_fix.py`, `src/final/alternatives_qfix.py` | `results/final_density_q_fix.json`, `results/final_alternatives_qfix.json` |
| Chance that a spurious catalogue SB1 orbit lands as close to the TESS period (4e-4 for log-uniform 1-100 d) | `paper/final/make_numbers_new.py` | `results/final_new_numbers.json` |
| Transit fit with free limb darkening (q1, q2 uniform; 90 000 steps, 75 autocorrelation times after burn-in) and with Gaussian priors on u1, u2 (45 000 steps, 54) | `src/final/fit_fstar_ld.py` (`free 90000 15000`, `prior 45000 10000`) | `results/final_fitF_ld_{free,prior}_long.json` (`final_fitF_ld_free_45k.json`: a shorter free chain, for comparison) |
| The H1 likelihood factor and P(H1) recomputed with those limb-darkening fits, and the light-conserving H2 solution | `src/final/density_ld_variant.py` (via `copyenv.py`) | `results/final_density_ld_variant.json` |
| Depth in the TGLC (ePSF) light curve of Sector 6 | `src/final/tglc_depth.py` | `results/final_tglc_depth.json` |
| Dilution shares with the TESS PRF (`data/tess_prf/`) and all TIC neighbours in place of the two-star Gaussian of `src/two_aperture.py` (which the script reproduces exactly); variants: PRF alone, proper motion, full scene, jitter blur, flipped PRF, Gaussian with the scene | `src/final/prf_dilution.py` | `results/final_prf_dilution.json` (TIC query cached in `results/final_prf_tic.csv`) |
| Consistency of the four sectors' undiluted depths for each set of shares (chi2 13.2 adopted, 2.6 PRF scene, 3 dof) | `src/final/prf_depth_consistency.py` | `results/final_prf_depth_consistency.json` |
| Adopted transit fit rerun with each set of shares, seeded, 20 000 steps (control reproduces k = 0.10736; PRF scene +1.5%, Gaussian scene +2.5%) | `src/final/fit_fstar_prf.py` (`stored`, `prf_blur`, `gauss_scene`) | `results/final_fitF_prf_*.json` |

## Running the scripts

The analysis scripts hard-code the folder in which they were first run, `C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt`,
and several are frozen (hashes in `research/ADDENDUM1_SHA256.txt`, asserted by `paper/make_tables_v4.py`), so they are kept
byte-identical. Run them through `src/final/copyenv.py`, which redirects that path in memory:

```
python -I -B src/final/copyenv.py <script.py> [args...]
```
