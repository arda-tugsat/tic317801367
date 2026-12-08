"""Transit depth in the TGLC light curve of the F star (Sector 6), against the adopted transit model.

TGLC (Han & Brandt 2023) fits an effective PSF to the full-frame images and removes the light of every Gaia neighbour, so its
calibrated PSF flux of the F star needs no dilution correction of the kind of Equation (2) of the paper, which uses a Gaussian
PSF model of the scene. The shape of the adopted fit (results/fitF_317801367.json: k, b, a/R*, fixed limb darkening) is held
fixed and only a depth scale s (model 1 - s (1 - m)) and a linear baseline per transit are fitted; s = 1 means TGLC sees the
adopted depth. Error of s: from the scatter of the out-of-transit points, checked against fits of the same model at 200 shifted
phases (the transits masked). Output: results/final_tglc_depth.json
"""
import glob, json
import numpy as np, batman
from astropy.io import fits

PROJ = "C:/Users/tugsat/Documents/Claude/projects/exoplanet-hunt"
HLSP = "C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache/mastDownload/HLSP"
fn = glob.glob(f"{HLSP}/hlsp_tglc_tess_ffi_gaiaid-2991678303464551808-s0006*/*.fits")[0]
fit = json.load(open(f"{PROJ}/results/fitF_317801367.json"))
P, T0 = 11.6245058, 2458475.81296 - 2457000.0
k, b, aR = fit["k"][1], fit["b"][1], fit["aR"][1]
d = fits.open(fn)[1].data
t, fl, q1, q2 = d["time"].astype(float), d["cal_psf_flux"].astype(float), d["TESS_flags"], d["TGLC_flags"]
ok = np.isfinite(t) & np.isfinite(fl) & (q1 == 0) & (q2 == 0)
t, fl = t[ok], fl[ok] / np.nanmedian(fl[ok])
exp = float(np.median(np.diff(t)))


def model(tt, t0):
    pm = batman.TransitParams(); pm.t0, pm.per, pm.rp, pm.a, pm.inc, pm.ecc, pm.w = t0, P, k, aR, np.degrees(np.arccos(b / aR)), 0.0, 90.0
    pm.u, pm.limb_dark = [0.22, 0.31], "quadratic"
    return batman.TransitModel(pm, tt, supersample_factor=15, exp_time=exp).light_curve(pm)


def depth_scale(t0, use):
    """least squares for s and a linear baseline in each 0.8-d window around the transits of epoch phase t0"""
    ph = ((t - t0 + 0.5 * P) % P) - 0.5 * P; w = use & (np.abs(ph) < 0.4)
    ep = np.round((t[w] - t0) / P); m = model(t[w], t0)
    cols = [-(1 - m)]
    for e in np.unique(ep):
        s_ = (ep == e).astype(float); cols += [s_, s_ * (t[w] - t0 - e * P)]
    A = np.vstack(cols).T; y = fl[w] - 1.0 + 0 * fl[w]
    y = fl[w]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef; sig = 1.4826 * np.median(np.abs(res - np.median(res)))
    cov = np.linalg.inv(A.T @ A) * sig ** 2
    return float(coef[0]), float(np.sqrt(cov[0, 0])), int(w.sum()), int(len(np.unique(ep)))


s, es, n, ntr = depth_scale(T0, np.ones_like(t, bool))
ph0 = ((t - T0 + 0.5 * P) % P) - 0.5 * P; out_mask = np.abs(ph0) > 0.25
rng = np.random.default_rng(5); null = []
for sh in rng.uniform(0.6, P - 0.6, 200):
    try:
        s_, _, n_, nt_ = depth_scale(T0 + sh, out_mask)
        if nt_ >= 2 and n_ > 40:
            null.append(s_)
    except np.linalg.LinAlgError:
        pass
null = np.array(null)
out = dict(file=fn.split("/")[-1], cadence_min=exp * 1440, n_points=n, n_transits=ntr, depth_scale=s, depth_scale_err_formal=es,
           null_scale_sd=float(np.std(null)), null_scale_mean=float(np.mean(null)), n_null=len(null),
           depth_scale_err=float(max(es, np.std(null))), adopted_depth_ppm=k ** 2 * 1e6)
json.dump(out, open(f"{PROJ}/results/final_tglc_depth.json", "w"), indent=1)
print(json.dumps(out, indent=1))
