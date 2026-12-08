"""Empirical DR4 epoch-astrometry noise model for a G ~ 13-14 single star, from the pre-release.

For each well-behaved pre-release star with 13 < G < 15 (4 stars: G = 13.97-14.26), fit the 5-parameter model at CCD
level (formal errors, AGIS-used CCDs only, 5-sigma clip) and decompose the residuals into
  (a) per-CCD white noise scale  k = sqrt(<r^2 / sigma^2>) within transits (after removing transit means),
  (b) a per-transit (correlated, attitude/calibration) component  s_tr  [mas],
by maximum likelihood on the transit-mean residuals.
These two numbers drive the DR4 detection simulation for TIC 317801367 (G = 13.07).
"""
import sys, json, io, contextlib, logging
import numpy as np
sys.path.insert(0, __file__.rsplit("\\", 1)[0] if "\\" in __file__ else ".")
logging.disable(logging.CRITICAL)
with contextlib.redirect_stdout(io.StringIO()):
    from ea_io import read_votable, ccd_table
from astrofit import Fitter
from scipy.optimize import minimize_scalar

XML = r"C:/Users/tugsat/AppData/Local/exo-hunt/dr4/prerelease/x/GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml"
STARS = [2309425390592896, 20694084440761600, 435469040545191680, 1663617687609809280]   # G = 14.01, 14.05, 13.97, 14.26
with contextlib.redirect_stdout(io.StringIO()):
    df = read_votable(XML)
out = {}
for sid in STARS:
    d, _ = ccd_table(df[df["source_id"] == sid])
    f = Fitter(d, jitter=0.0, clip=5.0)
    f.robust("5p")
    r = f.fit_linear("5p")
    m = f.mask
    res, sig, tid = r["res"][m], f.sig[m], d["transit_id"].values[m]
    # (a) within-transit white scale
    num, den = 0.0, 0
    tr_mean, tr_var_formal, tr_n = [], [], []
    for u in np.unique(tid):
        k = tid == u
        if k.sum() < 2:
            continue
        wgt = 1 / sig[k] ** 2
        mu = np.sum(wgt * res[k]) / wgt.sum()
        num += np.sum(((res[k] - mu) / sig[k]) ** 2); den += k.sum() - 1
        tr_mean.append(mu); tr_var_formal.append(1 / wgt.sum()); tr_n.append(k.sum())
    kw = np.sqrt(num / den)
    tr_mean, tr_var_formal = np.array(tr_mean), np.array(tr_var_formal)
    # (b) per-transit extra variance (white part inflated by kw)
    def nll(s):
        v = kw ** 2 * tr_var_formal + s ** 2
        return 0.5 * np.sum(tr_mean ** 2 / v + np.log(v))
    s_tr = minimize_scalar(nll, bounds=(0, 2.0), method="bounded").x
    uwe = np.sqrt(r["chi2"] / (m.sum() - 5))
    out[str(sid)] = dict(n_ccd=int(m.sum()), n_tr=len(tr_mean), med_sig_ccd=float(np.median(sig)), uwe_ccd=float(uwe),
                         k_white=float(kw), s_transit_mas=float(s_tr), med_ccd_per_tr=float(np.median(tr_n)),
                         eff_sigma_tr=float(np.sqrt(np.median(kw ** 2 * tr_var_formal) + s_tr ** 2)))
    print(sid, {a: round(b, 4) if isinstance(b, float) else b for a, b in out[str(sid)].items()})
kws = [v["k_white"] for v in out.values()]; sts = [v["s_transit_mas"] for v in out.values()]
summary = dict(k_white_median=float(np.median(kws)), s_transit_median=float(np.median(sts)), s_transit_max=float(np.max(sts)), stars=out)
print("SUMMARY k_white median %.3f, s_transit median %.4f mas (max %.4f)" % (summary["k_white_median"], summary["s_transit_median"], summary["s_transit_max"]))
json.dump(summary, open(r"C:/Users/tugsat/AppData/Local/exo-hunt/dr4/noise_calib.json", "w"), indent=1)
