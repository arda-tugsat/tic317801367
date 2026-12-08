"""Crowding-scaling test: is the eclipse on the target or on the contaminating light?

For each SPOC sector: raw SAP depth at the ephemeris (rotation-filtered, same pipeline), CROWDSAP (fraction of
aperture flux from the target per TIC model) and FLFRCSAP. On-target eclipse => SAP_depth / CROWDSAP constant;
off-target (contaminant) eclipse => SAP_depth / (1 - CROWDSAP) constant.

python crowd_test.py <TIC> <P> <T0_btjd> <dur_days>
"""
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import lightkurve as lk
from astropy.io import fits

sys.path.insert(0, r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/src")
import search  # noqa: E402

CACHE = r"C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache"
tic, P, T0, D = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
sr = lk.search_lightcurve(f"TIC {tic}", mission="TESS", author="SPOC", exptime=120)
rows = []
for lc in sr.download_all(download_dir=CACHE):
    fn = lc.meta["FILENAME"]
    with fits.open(fn) as h:
        hd1 = h[1].header
        sec = h[0].header["SECTOR"]
        d = h[1].data
        crowd = hd1.get("CROWDSAP"); flfr = hd1.get("FLFRCSAP")
        t = np.asarray(d["TIME"], float); q = np.asarray(d["QUALITY"], int)
        res = {}
        for col in ("SAP_FLUX", "PDCSAP_FLUX"):
            fl = np.asarray(d[col], float)
            ok = np.isfinite(t) & np.isfinite(fl) & (q == 0)
            tt, ff = t[ok], fl[ok] / np.nanmedian(fl[ok])
            ff, _ = search.remove_rotation(tt, ff)
            from wotan import flatten
            ff = flatten(tt, ff, method="biweight", window_length=0.5, break_tolerance=0.4)
            ph = ((tt - T0 + 0.5 * P) % P) - 0.5 * P
            m = np.abs(ph) < 0.5 * D
            o = (np.abs(ph) > D) & (np.abs(ph) < 3 * D) & np.isfinite(ff)
            dd = np.nanmedian(ff[o]) - np.nanmean(ff[m])
            err = np.nanstd(ff[o]) / np.sqrt(max(m.sum(), 1))
            res[col] = (dd * 1e6, err * 1e6, int(m.sum()))
    rows.append((sec, crowd, flfr, res))
print(f"{'sec':>4} {'CROWDSAP':>8} {'FLFRCSAP':>8} {'SAP depth':>16} {'PDCSAP depth':>16}  SAP/CROWD   SAP/(1-CROWD)")
for sec, crowd, flfr, res in sorted(rows):
    s, se, n = res["SAP_FLUX"]; p, pe, _ = res["PDCSAP_FLUX"]
    print(f"{sec:4d} {crowd:8.4f} {flfr:8.4f} {s:8.0f}+-{se:5.0f} {p:8.0f}+-{pe:5.0f}  {s/crowd:9.0f}  {s/max(1-crowd,1e-3):12.0f}   n_in={n}")
