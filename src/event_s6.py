"""S6 BTJD 1472.13 (10 h, ~2 ppt) single dip on TIC 317801367: every independent S6 light curve of the F star.
Each pipeline's own planet-b transit (E0 1475.81, E1 1487.44) calibrates its dilution, so the expected dip
for a REAL event = (our 2-min dip / our b depth) * (pipeline b depth). Reports observed vs expected."""
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import lightkurve as lk

CACHE = r"C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache"
PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
TC, D = 1472.131, 10.0 / 24
BT, BD = (1475.8099, 1487.4344), 3.74 / 24


def arr(x):
    v = getattr(x, "value", x)
    if hasattr(v, "unmasked"):
        m = np.asarray(v.mask, bool); v = np.array(v.unmasked, float); v[m] = np.nan; return v
    return np.asarray(v, float)


def dip(tt, ff, tc, dur, lo=0.7, hi=2.5):
    inn = np.abs(tt - tc) < 0.4 * dur
    oot = (np.abs(tt - tc) > lo * dur) & (np.abs(tt - tc) < hi * dur)
    if inn.sum() < 3 or oot.sum() < 6:
        return np.nan, np.nan
    A = np.vstack([np.ones(oot.sum()), tt[oot] - tc]).T
    c, *_ = np.linalg.lstsq(A, ff[oot], rcond=None)
    base = c[0] + c[1] * (tt - tc)
    r = ff / base
    return 1 - np.mean(r[inn]), np.std(r[oot]) / np.sqrt(inn.sum())


z = np.load(f"{PROJ}/results/apA_317801367_s6.npz")
tt, ff = z["t"], z["f"]
k = np.isfinite(ff) & np.isfinite(tt); tt, ff = tt[k], ff[k] / np.nanmedian(ff[k])
d0, e0 = dip(tt, ff, TC, D)
b0 = np.nanmean([dip(tt, ff, x, BD)[0] for x in BT])
print(f"our 2-min F-star aperture: event {d0*1e6:.0f} ± {e0*1e6:.0f} ppm; planet b {b0*1e6:.0f} ppm; ratio {d0/b0:.3f}")
sr = lk.search_lightcurve("TIC 317801367", sector=6)
tot_w, tot_x = 0, 0
for i in range(len(sr)):
    auth = str(sr.table["author"][i])
    try:
        lc = sr[i].download(download_dir=CACHE, flux_column=None) if False else sr[i].download(download_dir=CACHE)
    except Exception as e:
        print(f"   {auth:18s}: download/read failed ({type(e).__name__})"); continue
    t = arr(lc.time); f = arr(lc.flux)
    k = np.isfinite(t) & np.isfinite(f)
    t, f = t[k], f[k] / np.nanmedian(f[k])
    d, e = dip(t, f, TC, D)
    bb = np.nanmean([dip(t, f, x, BD)[0] for x in BT])
    exp = d0 / b0 * bb
    if np.isfinite(d):
        tot_w += 1 / e ** 2; tot_x += (d / bb) / e ** 2 * bb  # depth relative to b, in this pipeline's units
    print(f"   {auth:18s} cad {np.median(np.diff(t))*1440:5.1f} min | b depth {bb*1e6:6.0f} | event {d*1e6:6.0f} ± {e*1e6:5.0f} ppm "
          f"| expected if real {exp*1e6:6.0f} | (obs-exp)/err {(d-exp)/e:+5.1f} | obs/err {d/e:+5.1f}")
