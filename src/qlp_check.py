"""Predicted-epoch test in FFI (QLP) photometry of a star: no fitting, fixed ephemeris.

python qlp_check.py <TIC> <P> <T0_btjd> <dur_d> [author=QLP]
For each FFI sector: SAP flux -> remove_rotation (contaminating fast rotators) -> biweight 0.5 d ->
box depth at every predicted transit and at the half-phase (control) epochs.
"""
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import lightkurve as lk
from wotan import flatten

sys.path.insert(0, r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/src")
import search  # noqa: E402

CACHE = r"C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache"
tic, P, T0, D = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
author = sys.argv[5] if len(sys.argv) > 5 else "QLP"
sr = lk.search_lightcurve(f"TIC {tic}", mission="TESS", author=author)
print(sr)
for i in range(len(sr)):
    lc = sr[i].download(download_dir=CACHE, flux_column="sap_flux", quality_bitmask="default")
    lc = lc.remove_nans().normalize()
    t, f = lc.time.value, lc.flux.value
    f, rot = search.remove_rotation(t, f)
    fl = flatten(t, f, method="biweight", window_length=0.5, break_tolerance=0.4)
    ok = np.isfinite(fl); t, fl = t[ok], fl[ok]
    sig = 1.4826 * np.median(np.abs(fl - np.median(fl)))
    cad = np.median(np.diff(t))
    print(f"--- {lc.meta.get('SECTOR')} {author} cadence {cad*86400:.0f}s  scatter {sig*1e6:.0f} ppm  rot {rot[:2]}")
    stack = []
    for label, off in (("TRANSIT", 0.0), ("control(+0.5P)", 0.5)):
        n0 = int(np.floor((t.min() - T0) / P)) - 1; n1 = int(np.ceil((t.max() - T0) / P)) + 1
        for n in range(n0, n1 + 1):
            tc = T0 + (n + off) * P
            m = np.abs(t - tc) < 0.5 * D
            o = (np.abs(t - tc) > D) & (np.abs(t - tc) < 3 * D)
            if m.sum() < 2 or o.sum() < 5:
                continue
            d = np.median(fl[o]) - np.mean(fl[m]); err = sig / np.sqrt(m.sum())
            print(f"   {label:15s} n={n:4d} tc={tc:10.4f}  depth={d*1e6:7.0f} +- {err*1e6:5.0f} ppm  ({d/err:5.1f} sig, n_in={m.sum()})")
            if off == 0:
                stack.append((d, err))
    if stack:
        w = np.array([1 / e ** 2 for _, e in stack]); dd = np.array([d for d, _ in stack])
        print(f"   weighted mean transit depth this sector: {np.sum(w*dd)/np.sum(w)*1e6:.0f} +- {1/np.sqrt(np.sum(w))*1e6:.0f} ppm")
