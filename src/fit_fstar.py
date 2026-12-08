"""Dilution-corrected MCMC transit fit (batman + emcee) of the F-star aperture light curves.

python fit_fstar.py <TIC> <P> <T0> <u1> <u2> <R_star> <R_star_err> <M_star>
Input: results/apA_<TIC>_s*.npz from two_aperture.py (flux, fraction of aperture light from the star).
Each sector is undiluted: f_true = 1 - (1 - f_obs) / fracA. Free: T0, P, k=Rp/R*, b, log10 rho* (uniform),
ln jitter. Reports Rp in R_earth / R_jup, a/R*, T14, inclination, P(grazing), and rho* vs. the Gaia/TIC value.
"""
import glob
import json
import sys
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import batman
import emcee
from scipy.optimize import minimize

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
tic, P0, T00, u1, u2 = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
Rs, eRs, Ms = float(sys.argv[6]), float(sys.argv[7]), float(sys.argv[8])
G = 6.674e-8
T, F, S = [], [], []
for fn in sorted(glob.glob(f"{PROJ}/results/apA_{tic}_s*.npz")):
    z = np.load(fn)
    t, f, fr = z["t"], z["f"], float(z["fracA"])
    ok = np.isfinite(f)
    ph = ((t - T00 + 0.5 * P0) % P0) - 0.5 * P0
    w = ok & (np.abs(ph) < 0.4)
    T.append(t[w]); F.append(1 - (1 - f[w]) / fr); S.append(np.full(w.sum(), fn))
t, f = np.concatenate(T), np.concatenate(F)
print("points in transit windows:", len(t), "files:", sorted(set(np.concatenate(S))))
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
print("MAP:", best.x, -best.fun)
nw, nd = 40, 6
rng = np.random.default_rng(7)
p0 = best.x + rng.standard_normal((nw, nd)) * np.array([5e-4, 5e-6, 2e-3, 2e-2, 2e-2, 0.1])
p0[:, 3] = np.abs(p0[:, 3])
sam = emcee.EnsembleSampler(nw, nd, lnp)
sam.run_mcmc(p0, 8000, progress=False)
ch = sam.get_chain(discard=3000, thin=10, flat=True)
k, b, rho, Pp = ch[:, 2], ch[:, 3], 10 ** ch[:, 4], ch[:, 1]
aR = ((G * rho * (Pp * 86400) ** 2) / (3 * np.pi)) ** (1 / 3)
inc = np.degrees(np.arccos(b / aR))
T14 = Pp / np.pi * np.arcsin(np.sqrt(np.clip((1 + k) ** 2 - b ** 2, 0, None)) / aR / np.sin(np.radians(inc))) * 24
Rs_s = rng.normal(Rs, eRs, len(k))
Rp_e = k * Rs_s * 109.076
Rp_j = k * Rs_s * 9.731
q = lambda x: [float(v) for v in np.percentile(x, [16, 50, 84])]
rho_star_cat = Ms / Rs ** 3 * 1.4097
out = dict(tic=tic, n=len(t), T0_btjd=q(ch[:, 0]), P=q(Pp), k=q(k), b=q(b), rho_star_fit=q(rho), rho_star_catalog=rho_star_cat,
           aR=q(aR), inc_deg=q(inc), T14_h=q(T14), depth_ppm=q(k ** 2 * 1e6), Rp_earth=q(Rp_e), Rp_jup=q(Rp_j),
           P_grazing=float(np.mean(b > 1 - k)), acceptance=float(np.mean(sam.acceptance_fraction)),
           autocorr=[float(x) for x in sam.get_autocorr_time(quiet=True)])
json.dump(out, open(f"{PROJ}/results/fitF_{tic}.json", "w"), indent=1)
print(json.dumps(out, indent=1))
med = np.median(ch, axis=0)
phh = ((t - med[0] + 0.5 * med[1]) % med[1]) - 0.5 * med[1]
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(phh * 24, f, ".", color="0.8", ms=2, label="2-min, F-star aperture, undiluted")
bins = np.linspace(-9.6, 9.6, 97); kk = np.digitize(phh * 24, bins)
yb = [np.mean(f[kk == j]) if np.sum(kk == j) > 5 else np.nan for j in range(1, len(bins))]
ax.plot(0.5 * (bins[1:] + bins[:-1]), yb, "o", color="k", ms=4, label="12-min bins")
tm = np.linspace(-0.4, 0.4, 3000) + med[0]
ax.plot((tm - med[0]) * 24, lc(med, tm), "r-", lw=2, label="batman MAP-median model")
ax.set_xlim(-8, 8); ax.set_ylim(1 - 1.9 * med[2] ** 2, 1 + 0.9 * med[2] ** 2)
ax.set_xlabel("hours from mid-transit"); ax.set_ylabel("relative flux")
ax.set_title(f"TIC {tic}: P={med[1]:.5f} d  Rp={np.median(Rp_j):.2f} RJ  b={np.median(b):.2f}  rho*={np.median(rho):.2f} (cat {rho_star_cat:.2f}) g/cc")
ax.legend(loc="lower left", fontsize=8)
fig.tight_layout(); fig.savefig(f"{PROJ}/figures/fitF_{tic}.png", dpi=110)
