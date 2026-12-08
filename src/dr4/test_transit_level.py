"""Does the transit-level test control false orbits when the noise has a per-transit correlated part that the CCD-level
formal errors ignore?  40 null data sets per noise level; the Keplerian is searched AT TRANSIT LEVEL with the profiled
jitter and the physical cap (astrofit.TL, exactly the code path run_day_one uses), and nothing is clipped.

Acceptance: Delta-BIC(Kep) < 20 in >= 95 % of nulls at both noise levels (the CCD-level statistic fails this: median
+31 in dr4_predictions_pessimistic.json).
"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dr4_predict import epochs, SIG_CCD
from astrofit import TL, Fitter

rng = np.random.default_rng(99)
out = {}
M_F = 1.29
for lab, s_tr in (("nominal", 0.015), ("pessimistic", float(np.sqrt(0.092 ** 2 - SIG_CCD ** 2 / 9)))):
    ccd, tl = [], []
    for k in range(40):
        d, tt, noise = epochs(rng, SIG_CCD, s_tr)
        d = d.assign(w=1.3793103 * d.pf.values + noise)    # the parallax term matters: without it the cap rejects every orbit
        f = Fitter(d, jitter=0.0, clip=1e9)
        j5, _ = f.fit_jitter("5p")
        f.jitter = j5
        fits = {m: f.fit_linear(m) for m in ("5p", "jerk")}
        ccd.append(fits["5p"]["chi2"] - fits["jerk"]["chi2"])      # CCD-level diagnostic, not a decision
        t = TL(d)
        t.phys_cap = (M_F, 1.4)
        n5, _ = t.nll("5p")
        best, _, _ = t.grid_search(Pmin=150, Pmax=15000, nP=60, e_grid=(0.0, 0.4, 0.8), nM=8)
        if best[1] is None:
            tl.append(-np.inf); continue
        r = t.refine(*best[1])
        tl.append(t.dbic(n5, r["nll"], 7))
    ccd, tl = np.array(ccd), np.array(tl)
    out[lab] = dict(ccd_dchi2_jerk_q=np.percentile(ccd, [50, 95, 100]).round(1).tolist(),
                    transit_dbic_kep_q=np.nanpercentile(tl, [50, 95, 100]).round(1).tolist(),
                    frac_transit_gt20=float(np.mean(tl > 20)))
    print(lab, out[lab], flush=True)
ok = out["pessimistic"]["frac_transit_gt20"] <= 0.05 and out["nominal"]["frac_transit_gt20"] <= 0.05
print("ACCEPTANCE transit-level false-orbit rate <= 5 % at DBIC > 20:", "PASS" if ok else "FAIL")
json.dump(out, open("C:/Users/tugsat/AppData/Local/exo-hunt/dr4/test_transit_level.json", "w"), indent=1)
