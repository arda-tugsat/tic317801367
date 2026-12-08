"""Adopted transit fit of the F star (src/fit_fstar.py) with the dilution share fA of each sector replaced.

python -I -B src/final/fit_fstar_prf.py <variant> [n_steps n_burn]   ->  results/final_fitF_prf_<variant>.json
<variant>: "stored" (the fracA saved in results/apA_*.npz, i.e. the Gaussian model of two_aperture.py: the control run)
           or a variant of results/final_prf_dilution.json ("prf_blur", "gauss_scene", ...).
Everything else is as in fit_fstar.py run with the arguments of REPORT.md line 164 (window ephemeris 11.624551 /
1475.80409, u = (0.22, 0.31), 40 walkers, uniform priors); the chain is longer (default 20 000 steps, 5 000 discarded)
and the sampler is seeded, so runs with different fA differ only through fA.
"""
import glob
import json
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import batman
import emcee
from scipy.optimize import minimize

PROJ = "C:/Users/tugsat/Documents/Claude/projects/exoplanet-hunt"
VAR = sys.argv[1]
NSTEP = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
NBURN = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
tic, P0, T00, u1, u2 = 317801367, 11.624551, 1475.80409, 0.22, 0.31
G = 6.674e-8
dil = None if VAR == "stored" else json.load(open(f"{PROJ}/results/final_prf_dilution.json"))["sectors"]
T, F, FA = [], [], {}
for fn in sorted(glob.glob(f"{PROJ}/results/apA_{tic}_s*.npz")):
    z = np.load(fn)
    sec = fn.split("_s")[-1].split(".")[0]
    fr = float(z["fracA"]) if dil is None else float(dil[sec][VAR]["fA"])
    FA[sec] = fr
    t, f = z["t"], z["f"]
    ok = np.isfinite(f)
    ph = ((t - T00 + 0.5 * P0) % P0) - 0.5 * P0
    w = ok & (np.abs(ph) < 0.4)
    T.append(t[w]); F.append(1 - (1 - f[w]) / fr)
t, f = np.concatenate(T), np.concatenate(F)
ph = ((t - T00 + 0.5 * P0) % P0) - 0.5 * P0
sig0 = 1.4826 * np.median(np.abs(f[np.abs(ph) > 0.15] - np.median(f[np.abs(ph) > 0.15])))


def lc(th, tt):
    T0, P, k, b, lrho, _ = th
    aR = ((G * 10 ** lrho * (P * 86400) ** 2) / (3 * np.pi)) ** (1 / 3)
    if b >= aR:
        return None
    pm = batman.TransitParams()
    pm.t0, pm.per, pm.rp, pm.a, pm.inc, pm.ecc, pm.w = T0, P, k, aR, np.degrees(np.arccos(b / aR)), 0.0, 90.0
    pm.u, pm.limb_dark = [u1, u2], "quadratic"
    return batman.TransitModel(pm, tt, supersample_factor=3, exp_time=2 / 1440).light_curve(pm)


def lnp(th):
    T0, P, k, b, lrho, lnj = th
    if not (0.02 < k < 0.4 and 0 <= b < 1 + k and -2 < lrho < 1.5 and -12 < lnj < -3 and abs(P - P0) < 0.005 and abs(T0 - T00) < 0.05):
        return -np.inf
    m = lc(th, t)
    if m is None:
        return -np.inf
    v = sig0 ** 2 + np.exp(2 * lnj)
    return -0.5 * np.sum((f - m) ** 2 / v + np.log(v))


best = None
for b0 in (0.2, 0.5, 0.8, 0.95):
    r = minimize(lambda th: -lnp(th), [T00, P0, 0.1, b0, -0.15, -8], method="Nelder-Mead",
                 options=dict(maxiter=8000, xatol=1e-8, fatol=1e-4))
    if best is None or r.fun < best.fun:
        best = r
nw, nd = 40, 6
rng = np.random.default_rng(7)
p0 = best.x + rng.standard_normal((nw, nd)) * np.array([5e-4, 5e-6, 2e-3, 2e-2, 2e-2, 0.1])
p0[:, 3] = np.abs(p0[:, 3])
sam = emcee.EnsembleSampler(nw, nd, lnp)
sam.random_state = np.random.RandomState(7).get_state()
sam.run_mcmc(p0, NSTEP, progress=False)
ch = sam.get_chain(discard=NBURN, thin=10, flat=True)
k, b, rho, Pp = ch[:, 2], ch[:, 3], 10 ** ch[:, 4], ch[:, 1]
aR = ((G * rho * (Pp * 86400) ** 2) / (3 * np.pi)) ** (1 / 3)
inc = np.degrees(np.arccos(b / aR))
T14 = Pp / np.pi * np.arcsin(np.sqrt(np.clip((1 + k) ** 2 - b ** 2, 0, None)) / aR / np.sin(np.radians(inc))) * 24
q = lambda x: [float(v) for v in np.percentile(x, [16, 50, 84])]
tau = sam.get_autocorr_time(quiet=True)
out = dict(variant=VAR, fA=FA, n=len(t), sig0=float(sig0), k=q(k), b=q(b), rho_star_fit=q(rho), aR=q(aR), inc_deg=q(inc),
           T14_h=q(T14), depth_ppm=q(k ** 2 * 1e6), P_grazing=float(np.mean(b > 1 - k)),
           acceptance=float(np.mean(sam.acceptance_fraction)), autocorr=[float(x) for x in tau],
           n_steps=NSTEP, discard=NBURN, walkers=nw, chain_over_tau=float(NSTEP / np.max(tau)))
json.dump(out, open(f"{PROJ}/results/final_fitF_prf_{VAR}.json", "w"), indent=1)
print(json.dumps({x: out[x] for x in ("variant", "fA", "k", "b", "rho_star_fit", "T14_h", "chain_over_tau")}, indent=1))
