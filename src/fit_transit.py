"""MCMC transit fit (batman + emcee) of a candidate on its rotation-filtered SPOC 2-min data.

python fit_transit.py <data_TIC> <P> <T0> <u1> <u2> <tag>
Free: T0, P, k_obs (apparent Rp/R* in the PDCSAP flux), b, log10 rho_star [g/cc], jitter.
Circular orbit. The fitted stellar density tests WHICH star hosts the transit (shape-only constraint).
Writes results/fit_<tag>.json and figures/fit_<tag>.png
"""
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
import lightkurve as lk
from scipy.optimize import minimize

sys.path.insert(0, r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/src")
import search  # noqa: E402

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
CACHE = r"C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache"
tic, P0, T00, u1, u2, tag = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
G = 6.674e-8
sr = lk.search_lightcurve(f"TIC {tic}", mission="TESS", author="SPOC", exptime=120)
files = [lc.meta["FILENAME"] for lc in sr.download_all(download_dir=CACHE)]
t, f, e, s = search.load_star(files)
f, rot = search.remove_rotation(t, f)
t, f, e, s, mad = search.detrend(t, f, e, s)
ph = ((t - T00 + 0.5 * P0) % P0) - 0.5 * P0
w = np.abs(ph) < 0.4          # +-0.4 d windows around transits
t, f, e = t[w], f[w], e[w]
sig0 = 1.4826 * np.median(np.abs(f - np.median(f)))


def model(th, tt):
    T0, P, k, b, lrho, lnjit = th
    rho = 10 ** lrho
    aR = ((G * rho * (P * 86400) ** 2) / (3 * np.pi)) ** (1 / 3)
    if b >= aR or b < 0:
        return None
    inc = np.degrees(np.arccos(b / aR))
    pm = batman.TransitParams()
    pm.t0, pm.per, pm.rp, pm.a, pm.inc, pm.ecc, pm.w = T0, P, k, aR, inc, 0.0, 90.0
    pm.u, pm.limb_dark = [u1, u2], "quadratic"
    m = batman.TransitModel(pm, tt, supersample_factor=3, exp_time=2 / 1440)
    return m.light_curve(pm)


def lnp(th):
    T0, P, k, b, lrho, lnjit = th
    if not (0.01 < k < 0.5 and 0 <= b < 1 + k and -2.5 < lrho < 2.5 and -12 < lnjit < -2
            and abs(P - P0) < 0.01 and abs(T0 - T00) < 0.1):
        return -np.inf
    mdl = model(th, t)
    if mdl is None:
        return -np.inf
    var = sig0 ** 2 + np.exp(2 * lnjit)
    return -0.5 * np.sum((f - mdl) ** 2 / var + np.log(var))


x0 = np.array([T00, P0, 0.09, 0.5, 0.0, -7.0])
best = minimize(lambda th: -lnp(th), x0, method="Nelder-Mead", options=dict(maxiter=6000, xatol=1e-7, fatol=1e-3))
x0 = best.x
nw, nd = 32, 6
p0 = x0 + 1e-4 * np.random.default_rng(1).standard_normal((nw, nd)) * np.array([0.01, 0.0001, 0.1, 1, 1, 1])
sam = emcee.EnsembleSampler(nw, nd, lnp)
sam.run_mcmc(p0, 6000, progress=False)
ch = sam.get_chain(discard=2000, thin=10, flat=True)
names = ["T0", "P", "k_obs", "b", "log10_rho", "lnjit"]
q = {n: [float(x) for x in np.percentile(ch[:, i], [16, 50, 84])] for i, n in enumerate(names)}
rho = 10 ** ch[:, 4]
aR = ((G * rho * (ch[:, 1] * 86400) ** 2) / (3 * np.pi)) ** (1 / 3)
k, b = ch[:, 2], ch[:, 3]
T14 = ch[:, 1] / np.pi * np.arcsin(np.sqrt(np.clip((1 + k) ** 2 - b ** 2, 0, None)) / aR / np.sin(np.arccos(b / aR))) * 24
grazing = float(np.mean(b > 1 - k))
out = dict(tic=tic, tag=tag, n_points=int(len(t)), quantiles=q, rho_star_gcc=[float(x) for x in np.percentile(rho, [16, 50, 84])],
           aR=[float(x) for x in np.percentile(aR, [16, 50, 84])], T14_h=[float(x) for x in np.percentile(T14, [16, 50, 84])],
           P_grazing=grazing, acceptance=float(np.mean(sam.acceptance_fraction)))
json.dump(out, open(f"{PROJ}/results/fit_{tag}.json", "w"), indent=1)
print(json.dumps(out, indent=1))
med = np.median(ch, axis=0)
phh = ((t - med[0] + 0.5 * med[1]) % med[1]) - 0.5 * med[1]
o = np.argsort(phh)
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(phh * 24, f, ".", color="0.75", ms=2)
bins = np.linspace(-9.6, 9.6, 97); kk = np.digitize(phh * 24, bins)
yb = [np.mean(f[kk == j]) if np.sum(kk == j) > 5 else np.nan for j in range(1, len(bins))]
ax.plot(0.5 * (bins[1:] + bins[:-1]), yb, "o", color="k", ms=4)
tm = np.linspace(-0.4, 0.4, 2000) + med[0]
ax.plot((tm - med[0]) * 24, model(med, tm), "r-", lw=2)
ax.set_xlim(-8, 8); ax.set_ylim(1 - 2.2 * med[2] ** 2, 1 + 1.0 * med[2] ** 2)
ax.set_xlabel("hours from mid-transit"); ax.set_ylabel("relative flux (PDCSAP, rotation-filtered)")
ax.set_title(f"{tag}: P={med[1]:.5f} d  k_obs={med[2]:.3f}  b={med[3]:.2f}  rho*={10**med[4]:.2f} g/cc  P(grazing)={grazing:.2f}")
fig.tight_layout(); fig.savefig(f"{PROJ}/figures/fit_{tag}.png", dpi=110)
