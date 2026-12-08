# TESS PRF models

SPOC pixel response function models for Sector 4 onward, downloaded on 2026-12-05 from
`https://archive.stsci.edu/missions/tess/models/prf_fitsfiles/start_s0004/` (125 FITS files, 28,800,000 bytes, VERSION
`UPDATED_2.0`). Each file is a 117 x 117 image, 13 x 13 pixels sampled 9 times per pixel, at one point of a 5 x 5 grid on a CCD;
the grid coordinates are raw CCD coordinates (`RAWX` from column 45), the same as the TPF origin keywords `1CRV4P`/`2CRV4P`.

| Folder | Sectors of TIC 317801367 on it |
|---|---|
| `start_s0004/cam2_ccd4/` | 6, 33, 87, 110 |
| `start_s0004/cam4_ccd4/` | 107 |
| `start_s0004/cam3_ccd4/` | 108 |
| `start_s0004/cam2_ccd3/` | 98 |
| `start_s0004/cam3_ccd1/` | 109 |

Used by `src/final/prf_dilution.py` (dilution shares of the transit fit). Reference: Vanderspek et al. 2018, TESS Instrument
Handbook v0.1; the MAST readme quotes 1-5% accuracy for bilinear interpolation between grid points.
