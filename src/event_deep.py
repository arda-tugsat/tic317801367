"""Two decisive checks for the last unexplained single dips around TIC 317801367.

A) S110 BTJD 4360.25 (10 % drop): 31x31 TESScut. Count how many OTHER stars in the field dip at the same time
   (pointing / scattered light hits everything; a real eclipse hits only the F star). Cadence-level time series too.
B) S6 BTJD 1472.13 (2 ppt, 10 h): independent pipelines for the F star (QLP, TGLC PSF photometry, TASOC, T16,
   GSFC-ELEANOR-LITE) at that time + our 2-min aperture. A real transit appears in all of them.
"""
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import lightkurve as lk

CACHE = r"C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache"
PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
RAF, DECF = 89.1957802, -17.2489311

import os


def arr(x):
    v = getattr(x, "value", x)
    if hasattr(v, "unmasked"):
        m = np.asarray(v.mask, bool); v = np.array(v.unmasked, float); v[m] = np.nan; return v
    return np.asarray(v, float)


# ---------------- A
ONLY_B = bool(os.environ.get("ONLY_B"))
print("=== A) S110 BTJD 4360.25" + (" (skipped)" if ONLY_B else ""))
if ONLY_B:
    raise_skip = True
else:
    raise_skip = False
tpf = lk.search_tesscut("TIC 317801367", sector=110).download(cutout_size=31, download_dir=CACHE, quality_bitmask="none")
t = tpf.time.value; F = tpf.flux.value.astype(float); q = np.asarray(tpf.quality)
ok = np.isfinite(t) & np.all(np.isfinite(F.reshape(len(t), -1)), axis=1)
t, F, q = t[ok], F[ok], q[ok]
tc, D = 4360.252, 2.0 / 24
w = np.abs(t - tc) < 0.5
print("cadence-level around the event (q=quality):")
cf, rf = [float(np.atleast_1d(v)[0]) for v in tpf.wcs.world_to_pixel_values(RAF, DECF)]
ny, nx = F.shape[1:]
yy, xx = np.mgrid[0:ny, 0:nx]
dF = np.hypot(xx - cf, yy - rf)
med = np.median(F, axis=0)
bk = med < np.percentile(med, 30)
bkg = np.median(F[:, bk], axis=1)
Fs = F - bkg[:, None, None]
apF = dF < 1.05
fF = Fs[:, apF].sum(1)
for i in np.where(np.abs(t - tc) < 0.16)[0][::2]:
    print(f"   t={t[i]:.4f} q={q[i]:5d} F-star {fF[i]/np.median(fF[w]):.4f} bkg {bkg[i]:8.1f} e/s")
# stars in the field: local maxima of the median image, > 8 px apart from each other, away from the F star
from scipy.ndimage import maximum_filter
peaks = (med == maximum_filter(med, size=5)) & (med > np.percentile(med, 85)) & (dF > 2.5)
ys, xs = np.where(peaks)
inn = (np.abs(t - tc) < 0.4 * D) & (q == 0)
oot = (np.abs(t - tc) > 0.7 * D) & (np.abs(t - tc) < 3 * D) & (q == 0)
dips = []
for y, x in zip(ys, xs):
    ap = np.hypot(xx - x, yy - y) < 1.05
    f = Fs[:, ap].sum(1)
    if np.median(f[oot]) <= 0:
        continue
    d = 1 - f[inn].mean() / np.median(f[oot]); e = np.std(f[oot]) / np.median(f[oot]) / np.sqrt(max(inn.sum(), 1))
    dips.append((d, e))
dips = np.array(dips)
print(f"F star: {1 - fF[inn].mean() / np.median(fF[oot]):.4f}  ({inn.sum()} quality-0 in-event cadences)")
print(f"{len(dips)} other stars: median dip {np.median(dips[:,0])*1e3:+.1f} ppt; |dip| > 3 sigma: {np.sum(np.abs(dips[:,0]) > 3*dips[:,1])}"
      f"; dip > +2% : {np.sum(dips[:,0] > 0.02)}; brighten < -2%: {np.sum(dips[:,0] < -0.02)}")
# same test at the 4 real b transits in S109/S110 as a control
tpf9 = lk.search_tesscut("TIC 317801367", sector=109).download(cutout_size=31, download_dir=CACHE, quality_bitmask="none")
for name, tp, tc2 in (("b E246 (S109)", tpf9, 4335.440), ("b E247 (S110)", tpf, 4347.065)):
    t2 = tp.time.value; F2 = tp.flux.value.astype(float); q2 = np.asarray(tp.quality)
    o2 = np.isfinite(t2) & np.all(np.isfinite(F2.reshape(len(t2), -1)), axis=1)
    t2, F2, q2 = t2[o2], F2[o2], q2[o2]
    m2 = np.median(F2, axis=0); bk2 = m2 < np.percentile(m2, 30)
    F2 = F2 - np.median(F2[:, bk2], axis=1)[:, None, None]
    D2 = 3.74 / 24
    i2 = (np.abs(t2 - tc2) < 0.4 * D2) & (q2 == 0); o2b = (np.abs(t2 - tc2) > 0.7 * D2) & (np.abs(t2 - tc2) < 3 * D2) & (q2 == 0)
    c2, r2 = [float(np.atleast_1d(v)[0]) for v in tp.wcs.world_to_pixel_values(RAF, DECF)]
    fF2 = F2[:, np.hypot(xx - c2, yy - r2) < 1.05].sum(1)
    dd = []
    for y, x in zip(ys, xs):
        f = F2[:, np.hypot(xx - x, yy - y) < 1.05].sum(1)
        if np.median(f[o2b]) > 0:
            dd.append(1 - f[i2].mean() / np.median(f[o2b]))
    dd = np.array(dd)
    print(f"control {name}: F star {1 - fF2[i2].mean() / np.median(fF2[o2b]):.4f}; other stars median {np.median(dd)*1e3:+.1f} ppt, "
          f"dip>+2%: {np.sum(dd > 0.02)}, brighten<-2%: {np.sum(dd < -0.02)}")

# ---------------- B
print("\n=== B) S6 BTJD 1472.13, 10 h — independent pipelines for the F star")
tc, D = 1472.131, 10.0 / 24
sr = lk.search_lightcurve("TIC 317801367", sector=6)
for i in range(len(sr)):
    auth = sr.table["author"][i]
    try:
        lc = sr[i].download(download_dir=CACHE).remove_nans().normalize()
    except Exception as e:
        print(f"   {auth}: download failed {e!r}"[:120]); continue
    tt = lc.time.value; ff = lc.flux.value.astype(float)
    inn = np.abs(tt - tc) < 0.4 * D
    oot = (np.abs(tt - tc) > 0.7 * D) & (np.abs(tt - tc) < 2.5 * D)
    if inn.sum() < 3 or oot.sum() < 5:
        print(f"   {auth:18s}: no coverage ({inn.sum()} in)"); continue
    # local linear baseline from the out-of-event points
    A = np.vstack([np.ones(oot.sum()), tt[oot] - tc]).T
    c, *_ = np.linalg.lstsq(A, ff[oot], rcond=None)
    base = c[0] + c[1] * (tt - tc)
    d = 1 - np.mean(ff[inn] / base[inn]); e = np.std(ff[oot] / base[oot]) / np.sqrt(inn.sum())
    # same statistic for the b transit E0 (1475.81) as a calibrator of each pipeline's dilution
    tb, Db = 1475.8099, 3.74 / 24
    ib = np.abs(tt - tb) < 0.35 * Db; ob = (np.abs(tt - tb) > 0.7 * Db) & (np.abs(tt - tb) < 3 * Db)
    db = 1 - np.mean(ff[ib]) / np.median(ff[ob]) if ib.sum() >= 2 and ob.sum() > 4 else np.nan
    print(f"   {auth:18s} cad {np.median(np.diff(tt))*1440:5.1f} min: dip at 1472.13 = {d*1e6:6.0f} ± {e*1e6:4.0f} ppm ({d/e:4.1f} sig) "
          f"| planet-b transit depth in same LC {db*1e6:6.0f} ppm")
z = np.load(f"{PROJ}/results/apA_317801367_s6.npz")
tt, ff = z["t"], z["f"] / np.nanmedian(z["f"])
okk = np.isfinite(ff); tt, ff = tt[okk], ff[okk]
inn = np.abs(tt - tc) < 0.4 * D; oot = (np.abs(tt - tc) > 0.7 * D) & (np.abs(tt - tc) < 2.5 * D)
A = np.vstack([np.ones(oot.sum()), tt[oot] - tc]).T
c, *_ = np.linalg.lstsq(A, ff[oot], rcond=None)
base = c[0] + c[1] * (tt - tc)
d = 1 - np.mean(ff[inn] / base[inn]); e = np.std(ff[oot] / base[oot]) / np.sqrt(inn.sum())
print(f"   our 2-min F-star aperture (raw, no detrend): {d*1e6:6.0f} ± {e*1e6:4.0f} ppm")
