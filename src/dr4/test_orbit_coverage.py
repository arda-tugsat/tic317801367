"""Coverage of the DR4 orbit posterior (profile-likelihood MCMC over P, e, M0) for the S1-like orbit
(P 6.1 yr, e 0.40, alpha 1.19 mas), 16 noise realisations at nominal noise. Reports the fraction of realisations whose
true a0 / P fall inside the central 68 % and 95 % intervals. Expected for a calibrated posterior: ~0.68 / ~0.95."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dr4_predict import epochs, orbit_xy, SIG_CCD, S_TR, J2016, J2017_5
from astrofit import Fitter, mcmc_orbit, campbell

ORB = dict(Pyr=6.1, e=0.40, om=1.1, Om=2.3, inc=1.66, ph0=0.35, alpha=1.19)
rng = np.random.default_rng(2026)
M0_true = np.mod(2 * np.pi * (((J2017_5 - J2016) / 365.25) / ORB["Pyr"] + ORB["ph0"]), 2 * np.pi)
rows = []
for k in range(12):
    d, tt, noise = epochs(rng, SIG_CCD, S_TR)
    dra, ddec = orbit_xy(tt, ORB["Pyr"], ORB["e"], ORB["om"], ORB["Om"], ORB["inc"], ORB["ph0"], ORB["alpha"])
    d = d.assign(w=dra * d.sin_t.values + ddec * d.cos_t.values + 1.3793 * d.pf.values + noise)   # include the parallax (cap uses it)
    f = Fitter(d, jitter=0.0, clip=1e9)
    f.phys_cap = (1.29, 1.4)
    best, _, _ = f.grid_search(Pmin=150, Pmax=20000, nP=120, e_grid=(0.0, 0.2, 0.4, 0.6, 0.8), nM=12)
    r = f.refine(*best[1])
    f.phys_cap = None
    _, ft = f.chi2_orbit(ORB["Pyr"] * 365.25, ORB["e"], M0_true)
    chi2_truth = ft["chi2"]
    f.phys_cap = (1.29, 1.4)
    a0_true_lin = campbell(*ft["beta"][5:9])[0]
    ch, lin, acc = mcmc_orbit(f, r["P"], r["e"], r["M0"], nwalkers=24, nsteps=1200, burn=400, seed=k, M1=1.29, Mmax=1.4)
    a0 = np.array([campbell(*b[5:9])[0] for b in lin]); P = ch[:, 0] / 365.25
    def inside(x, v, lo, hi):
        a, b = np.percentile(x, [lo, hi]); return bool(a <= v <= b)
    rows.append(dict(k=k, chi2_best=r["chi2"], chi2_truth=chi2_truth, acc=acc,
                     a0_med=float(np.median(a0)), P_med=float(np.median(P)),
                     a0_in68=inside(a0, ORB["alpha"], 16, 84), a0_in95=inside(a0, ORB["alpha"], 2.5, 97.5),
                     P_in68=inside(P, ORB["Pyr"], 16, 84), P_in95=inside(P, ORB["Pyr"], 2.5, 97.5), a0_true_linear=a0_true_lin))
    print(rows[-1], flush=True)
s = {key: float(np.mean([r[key] for r in rows])) for key in ("a0_in68", "a0_in95", "P_in68", "P_in95")}
s["dchi2_truth_minus_best_median"] = float(np.median([r["chi2_truth"] - r["chi2_best"] for r in rows]))
print("COVERAGE", s)
json.dump(dict(summary=s, rows=rows), open("C:/Users/tugsat/AppData/Local/exo-hunt/dr4/test_orbit_coverage.json", "w"), indent=1)
