"""Epoch-by-epoch table for a candidate: coverage and box depth at every predicted transit,
for P and for P/2 (alias test). Uses the S93-S108 search data products.

python epochs.py <TIC> <P> <t0> <dur>
"""
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/src")
import search  # noqa: E402

DATA = search.DATA
tic, P, t0, dur = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
idx = pd.read_csv(f"{DATA}/targets/lc_index_87_108.csv")
files = [f"{DATA}/lc/s{r.sector:04d}/{r.fname}" for r in idx[(idx.tic == tic) & (idx.sector >= 93)].itertuples()]
t, f, e, s = search.load_star(files)
f, rot = search.remove_rotation(t, f)
t, f, e, s, mad = search.detrend(t, f, e, s)
sig = 1.4826 * np.median(np.abs(f - np.median(f)))
for label, PP in (("P", P), ("P/2", P / 2)):
    n0 = int(np.floor((t.min() - t0) / PP)); n1 = int(np.ceil((t.max() - t0) / PP))
    print(f"--- {label} = {PP:.5f} d   point scatter {sig*1e6:.0f} ppm")
    for n in range(n0, n1 + 1):
        tc = t0 + n * PP
        inn = np.abs(t - tc) < 0.5 * dur
        oot = (np.abs(t - tc) > dur) & (np.abs(t - tc) < 4 * dur)
        cov = inn.sum() / max(1, int(round(dur / (2 / 1440))))
        if oot.sum() < 10 and inn.sum() == 0:
            continue
        d = (np.median(f[oot]) - np.mean(f[inn])) if inn.sum() > 2 else np.nan
        snr = d / (sig / np.sqrt(max(inn.sum(), 1))) if inn.sum() > 2 else np.nan
        sec = int(np.median(s[np.abs(t - tc) < 4 * dur])) if (np.abs(t - tc) < 4 * dur).any() else -1
        print(f"  n={n:4d} tc={tc:10.4f} S{sec:<4d} coverage={cov:4.2f}  depth={d*1e6 if np.isfinite(d) else float('nan'):7.0f} ppm  snr={snr:5.1f}")
