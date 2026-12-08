"""Focused, rotation-aware re-analysis of one candidate across ALL its SPOC 2-min sectors.

python focus.py <TIC> <P_guess> <T0_guess_btjd> [frac_window=0.01]

Uses the search pipeline's own preprocessing (remove_rotation -> biweight -> flare clip), then
1) fine BLS (astropy, exact) over P_guess*(1 +- frac_window) on ALL sectors -> coherent period?
2) per-sector and per-event depths at the best period and at the input ephemeris
3) folded plot of new sectors vs old sectors (independent-data test)
Writes results/focus_<TIC>.json and figures/focus_<TIC>.png
"""
import json
import sys
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import lightkurve as lk
from astropy.timeseries import BoxLeastSquares

sys.path.insert(0, r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/src")
import search  # noqa: E402

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
CACHE = r"C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache"

tic, P0, T00 = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
win = float(sys.argv[4]) if len(sys.argv) > 4 else 0.01
sr = lk.search_lightcurve(f"TIC {tic}", mission="TESS", author="SPOC", exptime=120)
files = [lc.meta["FILENAME"] for lc in sr.download_all(download_dir=CACHE)]
t, f, e, s = search.load_star(files)
f, rot = search.remove_rotation(t, f)
t, f, e, s, mad = search.detrend(t, f, e, s)
# 4-min bins keep ingress/egress shape for a ~2-4 h transit
tb, fb, eb, sb = search.bin_lc(t, f, e, s, minutes=4.0)
scat = 1.4826 * np.median(np.abs(fb - np.median(fb)))
eb = eb * max(1.0, scat / np.median(eb))
base = tb.max() - tb.min()
durs = np.array([0.06, 0.08, 0.10, 0.125, 0.15, 0.17])
dP = 0.05 * 0.08 * P0 / base           # 1/20 of a short duration of phase drift over the baseline
periods = np.arange(P0 * (1 - win), P0 * (1 + win), dP)
bls = BoxLeastSquares(tb, fb, eb)
res = bls.power(periods, durs, objective="snr")
i = int(np.argmax(res.power))
P, T0, D, dep = float(res.period[i]), float(res.transit_time[i]), float(res.duration[i]), float(res.depth[i])
# top distinct peaks (aliases from the big gap)
order = np.argsort(res.power)[::-1]
peaks = []
for j in order:
    if all(abs(res.period[j] - p) > 3 * dP for p, _ in peaks):
        peaks.append((float(res.period[j]), float(res.power[j])))
    if len(peaks) >= 6:
        break


def box(tt, ff, ee, P, T0, D, sel):
    ph = ((tt - T0 + 0.5 * P) % P) - 0.5 * P
    m = sel & (np.abs(ph) < 0.5 * D)
    o = sel & (np.abs(ph) > D) & (np.abs(ph) < 3 * D)
    if m.sum() < 3 or o.sum() < 10:
        return None
    d = np.median(ff[o]) - np.mean(ff[m])
    return float(d * 1e6), float(d / (np.std(ff[o]) / np.sqrt(m.sum())))


def describe(P, T0, D):
    out = {"per_sector": {}, "events": []}
    for sec in np.unique(sb):
        out["per_sector"][int(sec)] = box(tb, fb, eb, P, T0, D, sb == sec)
    n = np.round((tb - T0) / P).astype(int)
    ph = ((tb - T0 + 0.5 * P) % P) - 0.5 * P
    for k in np.unique(n[np.abs(ph) < 0.5 * D]):
        r = box(tb, fb, eb, P, T0, D, n == k)
        if r:
            out["events"].append([int(k), int(np.median(sb[n == k])), round(r[0]), round(r[1], 1)])
    old = sb < 97
    out["old_sectors"] = box(tb, fb, eb, P, T0, D, old)
    out["new_sectors"] = box(tb, fb, eb, P, T0, D, ~old)
    sec_ = box(tb, fb, eb, P, T0 + 0.5 * P, D, np.ones_like(old))
    out["secondary"] = sec_
    out["odd"] = box(tb, fb, eb, P, T0, D, n % 2 == 1)
    out["even"] = box(tb, fb, eb, P, T0, D, n % 2 == 0)
    return out


result = dict(tic=tic, sectors=sorted(set(int(x) for x in sb)), rot=rot, scatter_4min_ppm=scat * 1e6,
              best=dict(P=P, T0=T0, dur_h=D * 24, depth_ppm=dep * 1e6, bls_snr=float(res.power[i])),
              peaks=peaks, at_best=describe(P, T0, D))
json.dump(result, open(f"{PROJ}/results/focus_{tic}.json", "w"), indent=1)
print(json.dumps(result, indent=1)[:4000])

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
ax[0].plot(res.period, res.power, "k-", lw=0.6); ax[0].axvline(P, color="r", alpha=0.4)
ax[0].set_title(f"TIC {tic} fine BLS, all SPOC sectors {result['sectors']}"); ax[0].set_xlabel("P [d]")
ph = (((tb - T0 + 0.5 * P) % P) - 0.5 * P) * 24
for a, sel, lab in ((ax[1], sb < 97, "OLD sectors (independent of discovery)"), (ax[2], sb >= 97, "NEW sectors (discovery data)")):
    m = sel & (np.abs(ph) < 8)
    a.plot(ph[m], fb[m], ".", color="0.75", ms=2)
    bins = np.linspace(-8, 8, 49); k = np.digitize(ph[m], bins)
    yb = [np.mean(fb[m][k == j]) if np.sum(k == j) > 3 else np.nan for j in range(1, len(bins))]
    a.plot(0.5 * (bins[1:] + bins[:-1]), yb, "o-r", ms=4)
    a.set_ylim(1 - 2.5 * dep, 1 + 1.2 * dep); a.set_title(lab); a.set_xlabel("hours from mid-transit")
fig.tight_layout(); fig.savefig(f"{PROJ}/figures/focus_{tic}.png", dpi=110)
