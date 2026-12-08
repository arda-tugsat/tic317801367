"""Simulation-based calibration (SBC) of bayes_orbit v2 in the long-period regime that worried us.

Truths are drawn from the SAME prior the fit uses (prior="paper", restricted for this test to P in 1000-15000 d), with
isotropic angles, e ~ U(0, 0.8); data simulated at DR4 noise (nominal or pessimistic per-transit term) on the target's
GOST scan law. For each draw: posterior rank u = P(param_post < truth) for P, a0, Mc. A calibrated posterior gives
u ~ Uniform(0,1): ~68 % inside the central 68 % interval, ~95 % inside the 95 % interval.
Usage: python test_bayes_sbc.py N noise shard nshard      (then: python test_bayes_sbc.py combine noise)
"""
import os, sys, json, time, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/sbc"
os.makedirs(OUT, exist_ok=True)


def combine(noise):
    from scipy.stats import kstest
    rows = []
    for f in sorted(glob.glob(f"{OUT}/sbc_{noise}_shard*.json")):
        rows += json.load(open(f))
    summ = dict(n=len(rows))
    for key in ("P_d", "a0_mas", "Mc"):
        uu = np.array([r["u"][key] for r in rows])
        summ[key] = dict(in68=float(np.mean((uu > 0.16) & (uu < 0.84))), in95=float(np.mean((uu > 0.025) & (uu < 0.975))),
                         ks_p=float(kstest(uu, "uniform").pvalue), mean_u=float(uu.mean()))
    det = [r for r in rows if r["dlnZ"] > 5]
    summ["n_dlnZ_gt5"] = len(det)
    if det:
        for key in ("P_d", "a0_mas", "Mc"):
            uu = np.array([r["u"][key] for r in det])
            summ[key + "_detected"] = dict(in68=float(np.mean((uu > 0.16) & (uu < 0.84))), in95=float(np.mean((uu > 0.025) & (uu < 0.975))))
    ok = all(summ[k]["in95"] >= 0.85 and summ[k]["ks_p"] > 0.01 for k in ("P_d", "a0_mas", "Mc"))
    summ["ACCEPTANCE"] = "PASS" if ok else "FAIL"
    json.dump(dict(noise=noise, summary=summ, rows=rows), open(f"{OUT}/sbc_{noise}_combined.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__" and sys.argv[1] == "combine":
    combine(sys.argv[2]); sys.exit()

PLX, PMIN, PMAX = 1.3793, 1000.0, 15000.0
N, NOISE, SH, NSH = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
from dr4_predict import epochs, orbit_xy, SIG_CCD, S_TR
from bayes_orbit import BayesOrbit, alpha_mas, sample_prior_PM
s_tr = S_TR if NOISE == "nominal" else float(np.sqrt(0.092 ** 2 - SIG_CCD ** 2 / 9))
rng = np.random.default_rng(4242 if NOISE == "nominal" else 4343)
truths = sample_prior_PM(rng, N, kind="paper", Pmin=PMIN, Pmax=PMAX)
rows = []
for k, (P_d, Mc) in enumerate(truths):
    if k % NSH != SH:
        continue
    rng = np.random.default_rng(10_000 + k)
    t0 = time.time()
    e = rng.uniform(0, 0.8); om, Om, ph0 = rng.uniform(0, 2 * np.pi, 3); inc = np.arccos(rng.uniform(-1, 1))
    alpha = float(alpha_mas(Mc, P_d, PLX))
    d, tt, noise = epochs(rng, SIG_CCD, s_tr)
    dra, ddec = orbit_xy(tt, P_d / 365.25, e, om, Om, inc, ph0, alpha)
    d = d.assign(w=dra * d.sin_t.values + ddec * d.cos_t.values + PLX * d.pf.values + noise)
    bo = BayesOrbit(d, plx_ref=PLX, prior="paper", Pmin=PMIN, Pmax=PMAX)
    s = bo.sample_ns(nlive=300, seed=k)
    u = {key: float(np.mean(s[key] < tv)) for key, tv in (("P_d", P_d), ("a0_mas", alpha), ("Mc", Mc))}
    row = dict(k=k, P_true=round(P_d / 365.25, 2), Mc_true=round(Mc, 3), a0_true=round(alpha, 3), e_true=round(e, 2),
               P_med=round(float(np.median(s["P_d"])) / 365.25, 2), a0_med=round(float(np.median(s["a0_mas"])), 3),
               Mc_med=round(float(np.median(s["Mc"])), 3), u=u, dlnZ=round(s["lnZ"] - bo.lnZ_null(), 2),
               ncall=s["ncall"], sec=round(time.time() - t0))
    rows.append(row); print(row, flush=True)
    json.dump(rows, open(f"{OUT}/sbc_{NOISE}_shard{SH}.json", "w"), indent=1)

