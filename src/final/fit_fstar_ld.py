"""Transit fit of the F star with the limb darkening free (final version of the paper; a robustness check of Table 4).

Same data, dilution correction, model and priors as src/fit_fstar.py (the adopted fit, results/fitF_317801367.json), except
that the quadratic limb-darkening coefficients are fitted instead of fixed at (u1, u2) = (0.22, 0.31):
  mode "free":  q1, q2 uniform in (0, 1) (Kipping 2013 parametrisation; every physical quadratic law allowed)
  mode "prior": u1, u2 with Gaussian priors of width 0.1 around (0.22, 0.31), restricted to physical laws
python -I src/final/fit_fstar_ld.py <mode> [n_steps n_burn]   ->  results/final_fitF_ld_<mode>[_long].json
"""
import glob, json, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import batman, emcee
from scipy.optimize import minimize

PROJ = r"C:/Users/tugsat/Documents/Claude/projects/exoplanet-hunt"
MODE = sys.argv[1]; assert MODE in ("free", "prior")
NSTEP = int(sys.argv[2]) if len(sys.argv) > 2 else 15000; NBURN = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
TAG = f"{MODE}" if NSTEP == 15000 else f"{MODE}_long"
TIC, P0, T00, U0 = 317801367, 11.6245271, 1475.8103417, (0.22, 0.31)
G = 6.674e-8
T, F = [], []
for fn in sorted(glob.glob(f"{PROJ}/results/apA_{TIC}_s*.npz")):
    z = np.load(fn); t, f, fr = z["t"], z["f"], float(z["fracA"]); ok = np.isfinite(f)
    ph = ((t - T00 + 0.5 * P0) % P0) - 0.5 * P0; w = ok & (np.abs(ph) < 0.4)
    T.append(t[w]); F.append(1 - (1 - f[w]) / fr)
t, f = np.concatenate(T), np.concatenate(F)
ph = ((t - T00 + 0.5 * P0) % P0) - 0.5 * P0
sig0 = 1.4826 * np.median(np.abs(f[np.abs(ph) > 0.15] - np.median(f[np.abs(ph) > 0.15])))
pm = batman.TransitParams(); pm.t0, pm.per, pm.rp, pm.a, pm.inc, pm.ecc, pm.w, pm.u, pm.limb_dark = T00, P0, 0.1, 18.0, 87.6, 0.0, 90.0, list(U0), "quadratic"
MOD = batman.TransitModel(pm, t, supersample_factor=3, exp_time=2 / 1440)


def u_of(a, c):
    if MODE == "free":                                   # a, c = q1, q2
        s = np.sqrt(a); return 2 * s * c, s * (1 - 2 * c)
    return a, c                                          # a, c = u1, u2


def lc(th):
    T0, P, k, b, lrho, _, a, c = th
    aR = ((G * 10 ** lrho * (P * 86400) ** 2) / (3 * np.pi)) ** (1 / 3)
    if b >= aR:
        return None
    pm.t0, pm.per, pm.rp, pm.a, pm.inc = T0, P, k, aR, np.degrees(np.arccos(b / aR)); pm.u = list(u_of(a, c))
    return MOD.light_curve(pm)


def lnp(th):
    T0, P, k, b, lrho, lnj, a, c = th
    if not (0.02 < k < 0.4 and 0 <= b < 1 + k and -2 < lrho < 1.5 and -12 < lnj < -3 and abs(P - P0) < 0.005 and abs(T0 - T00) < 0.05):
        return -np.inf
    if MODE == "free":
        if not (0 < a < 1 and 0 < c < 1):
            return -np.inf
        lpri = 0.0
    else:
        if not (a > 0 and a + c < 1 and a + 2 * c > 0):   # physical quadratic law: positive, monotonic brightness profile
            return -np.inf
        lpri = -0.5 * (((a - U0[0]) / 0.1) ** 2 + ((c - U0[1]) / 0.1) ** 2)
    m = lc(th)
    if m is None:
        return -np.inf
    v = sig0 ** 2 + np.exp(2 * lnj)
    return lpri - 0.5 * np.sum((f - m) ** 2 / v + np.log(v))


ld0 = (0.28, 0.21) if MODE == "free" else U0          # (q1, q2) of (0.22, 0.31) is (0.28, 0.21)
best = None
for b0 in (0.3, 0.6, 0.8):
    r = minimize(lambda th: -lnp(th), [T00, P0, 0.107, b0, -0.03, -8, *ld0], method="Nelder-Mead", options=dict(maxiter=20000, xatol=1e-8, fatol=1e-4))
    if best is None or r.fun < best.fun:
        best = r
nw, nd = 48, 8
rng = np.random.default_rng(17)
p0 = best.x + rng.standard_normal((nw, nd)) * np.array([5e-4, 5e-6, 2e-3, 2e-2, 2e-2, 0.1, 0.03, 0.03])
p0[:, 3] = np.abs(p0[:, 3])
if MODE == "free":
    p0[:, 6:] = np.clip(p0[:, 6:], 0.01, 0.99)
sam = emcee.EnsembleSampler(nw, nd, lnp)
sam.run_mcmc(p0, NSTEP, progress=False)
ch = sam.get_chain(discard=NBURN, thin=10, flat=True)
k, b, rho, Pp = ch[:, 2], ch[:, 3], 10 ** ch[:, 4], ch[:, 1]
aR = ((G * rho * (Pp * 86400) ** 2) / (3 * np.pi)) ** (1 / 3)
inc = np.degrees(np.arccos(b / aR))
T14 = Pp / np.pi * np.arcsin(np.sqrt(np.clip((1 + k) ** 2 - b ** 2, 0, None)) / aR / np.sin(np.radians(inc))) * 24
u1, u2 = u_of(ch[:, 6], ch[:, 7])
q = lambda x: [float(v) for v in np.percentile(x, [16, 50, 84])]
out = dict(mode=MODE, n=len(t), sig0=float(sig0), k=q(k), b=q(b), rho_star_fit=q(rho), aR=q(aR), inc_deg=q(inc), T14_h=q(T14),
           depth_ppm=q(k ** 2 * 1e6), u1=q(u1), u2=q(u2), P_grazing=float(np.mean(b > 1 - k)), acceptance=float(np.mean(sam.acceptance_fraction)),
           autocorr=[float(x) for x in sam.get_autocorr_time(quiet=True)], n_steps=NSTEP, discard=NBURN, walkers=nw,
           max_lnp_map=float(-best.fun))
json.dump(out, open(f"{PROJ}/results/final_fitF_ld_{TAG}.json", "w"), indent=1)
print(json.dumps({x: out[x] for x in ("mode", "k", "b", "rho_star_fit", "T14_h", "u1", "u2", "acceptance", "autocorr")}, indent=1))
