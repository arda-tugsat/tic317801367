"""Do the four 2-min sectors give the same undiluted depth? A test of the dilution shares fA.

python -I -B src/final/prf_depth_consistency.py   ->  results/final_prf_depth_consistency.json

For each sector the aperture light curve of results/apA_317801367_s<sec>.npz (diluted, flattened) is fitted, within
0.4 d of each transit, with f = a - c (1 - m), where m is the adopted transit model (results/fitF_317801367.json,
medians; u = 0.22, 0.31). c is the diluted depth relative to the model; c / fA should be the same in every sector if
fA is right. The error of c is the scatter of the same fit with the model moved to 60 other orbital phases (it
includes the correlated variability of the red dwarf). For each set of fA (stored Gaussian model and the variants of
results/final_prf_dilution.json) the chi2 of c / fA about its weighted mean (3 degrees of freedom) is reported.
"""
import glob
import json
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import batman

PROJ = "C:/Users/tugsat/Documents/Claude/projects/exoplanet-hunt"
P0, T00 = 11.624551, 1475.80409  # window ephemeris of the adopted fit
G = 6.674e-8
fit = json.load(open(f"{PROJ}/results/fitF_317801367.json"))
T0, P, k, b, rho = (fit[x][1] for x in ("T0_btjd", "P", "k", "b", "rho_star_fit"))
aR = ((G * rho * (P * 86400) ** 2) / (3 * np.pi)) ** (1 / 3)
inc = np.degrees(np.arccos(b / aR))


def model(t, t0):
    pm = batman.TransitParams()
    pm.t0, pm.per, pm.rp, pm.a, pm.inc, pm.ecc, pm.w, pm.u, pm.limb_dark = t0, P, k, aR, inc, 0.0, 90.0, [0.22, 0.31], "quadratic"
    return batman.TransitModel(pm, t, supersample_factor=3, exp_time=2 / 1440).light_curve(pm)


def depth_scale(t, f, t0):
    ph = ((t - t0 + 0.5 * P) % P) - 0.5 * P
    w = np.abs(ph) < 0.4
    if w.sum() < 200:
        return None
    x = 1 - model(t[w], t0)
    if x.max() <= 0:
        return None
    A = np.stack([np.ones(w.sum()), -x], 1)
    coef, *_ = np.linalg.lstsq(A, f[w], rcond=None)
    return float(coef[1])


dil = json.load(open(f"{PROJ}/results/final_prf_dilution.json"))["sectors"]
c, ec, fa = {}, {}, {"stored": {}}
for fn in sorted(glob.glob(f"{PROJ}/results/apA_317801367_s*.npz")):
    z = np.load(fn)
    sec = fn.split("_s")[-1].split(".")[0]
    t, f = z["t"], z["f"]
    ok = np.isfinite(f)
    t, f = t[ok], f[ok]
    c[sec] = depth_scale(t, f, T0)
    null = [depth_scale(t, f, T0 + P * s) for s in np.linspace(0.08, 0.92, 60) if abs(s - 0.5) > 0.04]
    null = np.array([v for v in null if v is not None])
    ec[sec] = float(1.4826 * np.median(np.abs(null - np.median(null))))
    fa["stored"][sec] = float(z["fracA"])
for v in ("gauss", "prf", "prf_pm", "prf_scene", "gauss_scene", "prf_blur"):
    fa[v] = {s: float(dil[s][v]["fA"]) for s in c}

out = dict(c=c, c_err=ec, sets={})
for name, fset in fa.items():
    s = np.array([c[x] / fset[x] for x in c])
    e = np.array([ec[x] / fset[x] for x in c])
    wm = float(np.sum(s / e ** 2) / np.sum(1 / e ** 2))
    chi2 = float(np.sum(((s - wm) / e) ** 2))
    out["sets"][name] = dict(fA=fset, undiluted_scale={x: float(c[x] / fset[x]) for x in c}, weighted_mean=wm, chi2=chi2,
                             spread_max_min=float(s.max() / s.min()))
    print(f"{name:12s} chi2 {chi2:6.2f} (3 dof)  mean {wm:.3f}  per sector " +
          "  ".join(f"S{x} {c[x] / fset[x]:.3f}+-{ec[x] / fset[x]:.3f}" for x in c))
json.dump(out, open(f"{PROJ}/results/final_prf_depth_consistency.json", "w"), indent=1)
