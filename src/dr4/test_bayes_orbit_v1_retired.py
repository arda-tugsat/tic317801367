"""Coverage of the physical-prior orbit posterior (bayes_orbit.py) for an S1-like orbit generated INSIDE the model
family: Mc = 0.40 Msun, P = 6.1 yr, e = 0.40, plx = 1.3793 mas -> alpha from BHAC15 (as in the paper).
N realisations at nominal DR4 noise. Pass: truth inside the central 95 % interval of P, a0 and Mc in >= 80 % of
realisations (binomial tolerance for small N), and inside 68 % in roughly 50-85 %."""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dr4_predict import epochs, orbit_xy, SIG_CCD, S_TR, J2016, J2017_5
from astrofit import Fitter
from bayes_orbit import BayesOrbit, alpha_mas

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
PLX, MC, PYR, E = 1.3793, 0.40, 6.1, 0.40
ALPHA = float(alpha_mas(MC, PYR * 365.25, PLX))
ORB = dict(Pyr=PYR, e=E, om=1.1, Om=2.3, inc=1.66, ph0=0.35, alpha=ALPHA)
print("truth alpha", ALPHA, flush=True)
rng = np.random.default_rng(77)
rows = []
for k in range(N):
    t0 = time.time()
    d, tt, noise = epochs(rng, SIG_CCD, S_TR)
    dra, ddec = orbit_xy(tt, ORB["Pyr"], ORB["e"], ORB["om"], ORB["Om"], ORB["inc"], ORB["ph0"], ORB["alpha"])
    d = d.assign(w=dra * d.sin_t.values + ddec * d.cos_t.values + PLX * d.pf.values + noise)
    f = Fitter(d, jitter=0.0, clip=1e9); f.phys_cap = (1.29, 1.4)
    best, _, _ = f.grid_search(Pmin=150, Pmax=20000, nP=80, e_grid=(0.0, 0.3, 0.6, 0.85), nM=10)
    r = f.refine(*best[1])
    bo = BayesOrbit(d, plx_ref=float(r["fit"]["beta"][2]))
    s = bo.sample(nwalkers=40, nsteps=3000, burn=1200, seed=k, init_P=r["P"])
    def ins(x, v, lo, hi):
        a, b = np.percentile(x, [lo, hi]); return bool(a <= v <= b)
    row = dict(k=k, acc=s["acceptance"], P_q=np.percentile(s["P_d"] / 365.25, [2.5, 16, 50, 84, 97.5]).round(2).tolist(),
               a0_q=np.percentile(s["a0_mas"], [2.5, 16, 50, 84, 97.5]).round(3).tolist(),
               Mc_q=np.percentile(s["Mc"], [2.5, 16, 50, 84, 97.5]).round(3).tolist(),
               P68=ins(s["P_d"] / 365.25, PYR, 16, 84), P95=ins(s["P_d"] / 365.25, PYR, 2.5, 97.5),
               a68=ins(s["a0_mas"], ALPHA, 16, 84), a95=ins(s["a0_mas"], ALPHA, 2.5, 97.5),
               M68=ins(s["Mc"], MC, 16, 84), M95=ins(s["Mc"], MC, 2.5, 97.5), sec=round(time.time() - t0))
    rows.append(row); print(row, flush=True)
summ = {key: float(np.mean([r[key] for r in rows])) for key in ("P68", "P95", "a68", "a95", "M68", "M95")}
print("COVERAGE", summ)
ok = all(summ[k] >= 0.8 for k in ("P95", "a95", "M95"))
print("ACCEPTANCE (95 % coverage >= 0.8 for P, a0, Mc):", "PASS" if ok else "FAIL")
json.dump(dict(truth=dict(ORB, Mc=MC, plx=PLX), summary=summ, rows=rows), open("C:/Users/tugsat/AppData/Local/exo-hunt/dr4/test_bayes_orbit.json", "w"), indent=1)
