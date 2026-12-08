"""EXPLORATORY (2026-12-04, NOT pre-registered). Version 2 of the density constraint on the eccentricity of the inner orbit.

Why a new version: night2_ecc_mimic.py took the photo-eccentric ratio g = (a/R*)_transit / (a/R*)_Kepler and its uncertainty from
numbers typed into the script (18.85/17.69 +- 0.072). The uncertainty was too small: the transit posterior alone has
a/R* = 18.85 +2.49 -1.58. Here g and its (asymmetric) distribution are computed from the result files:
  (a/R*)_transit : quantiles of the MCMC posterior, paper/data/fitF_317801367.json (split normal through the 16/50/84 % points)
  (a/R*)_Kepler  : the semi-major axis of the inner orbit and R* from results/dr4_night2_system.json (both parallax branches)
The three-body grid (apsidal slope and g for each e, omega) is re-used from results/dr4_night2_ecc_mimic.json: it does not depend
on the uncertainty.  The old script and its output are kept unchanged.
Output: results/dr4_night3_ecc.json
"""
import json
import numpy as np
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
R = lambda n: json.load(open(f"{PROJ}/results/{n}"))
old = R("dr4_night2_ecc_mimic.json"); fit = json.load(open(f"{PROJ}/paper/data/fitF_317801367.json")); sysj = R("dr4_night2_system.json")
es, ws = np.array(old["e"]), np.array(old["omega_deg"]); grid = np.array(old["apsidal_slope_min_per_yr"], float); G = np.array(old["g"], float)
gaia = old["gaia_sb1"]
rng = np.random.default_rng(317801367); NS = 400000
q16, q50, q84 = fit["aR"]
def split_normal(lo, med, hi, n):
    z = rng.standard_normal(n); return med + np.where(z < 0, z * (med - lo), z * (hi - med))
aR_tr = split_normal(q16, q50, q84, NS)
a_in = sysj["inner"]["joint"]["a_in_au"]; A_IN, A_IN_ERR = float(a_in[2]), float(a_in[3] - a_in[1]) / 2          # the same definition as in paper/make_tables_v4.py (nARkep)
out = dict(inputs=dict(aR_transit_q=[q16, q50, q84], a_in_au=[A_IN, A_IN_ERR], n_samples=NS,
                       grid_from="dr4_night2_ecc_mimic.json", old_g_sigma_typed_by_hand=[old["branches"][k]["sigma"] for k in old["branches"]]), branches={})
for lab, key in (("R* = 1.352 (741 pc)", "corr"), ("R* = 1.420 (779 pc)", "raw")):
    hR = sysj["host"][key]["R_star"]; Rs = float(hR[2]); assert abs(Rs - float(lab[5:10])) < 0.005, (Rs, lab)
    aR_kep = 215.032 * rng.normal(A_IN, A_IN_ERR, NS) / rng.normal(Rs, float(hR[3] - hR[1]) / 2, NS)
    g = aR_tr / aR_kep; gq = np.percentile(g, [2.5, 16, 50, 84, 97.5])
    # likelihood of a model value of g: the density of the samples (smoothed histogram)
    edges = np.linspace(0.5, 2.2, 341); h, _ = np.histogram(g, bins=edges, density=True); cen = 0.5 * (edges[1:] + edges[:-1])
    ker = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2); h = np.convolve(h, ker / ker.sum(), mode="same")
    W = np.interp(G, cen, h, left=0.0, right=0.0); W[~np.isfinite(grid)] = 0.0; W = np.nan_to_num(W)
    res = dict(g_q=gq.tolist(), g_obs=float(gq[2]), g_plus=float(gq[3] - gq[2]), g_minus=float(gq[2] - gq[1]), aR_kepler=[float(np.median(aR_kep)), float(np.std(aR_kep))],
               e_sin_omega_approx=float(gq[2] - 1))
    print(f"--- {lab}: (a/R)_Kepler = {np.median(aR_kep):.2f} +- {np.std(aR_kep):.2f};  g = {gq[2]:.3f} +{gq[3] - gq[2]:.3f} -{gq[2] - gq[1]:.3f}  (old script: {old['branches'][lab]['g_obs']:.3f} +- {old['branches'][lab]['sigma']:.3f})")
    for plab, pe in (("flat in e, 0-0.4", np.ones(len(es))), ("half-normal, sigma 0.2", np.exp(-0.5 * (es / 0.2) ** 2)), ("Gaia SB1: N(0.14, 0.16)", np.exp(-0.5 * ((es - gaia["e"]) / gaia["e_err"]) ** 2))):
        de = np.gradient(es); P = (pe * de)[:, None] * W / len(ws); P /= P.sum()
        # the same with no density information at all: what the prior alone gives
        P0 = (pe * de)[:, None] * np.isfinite(grid) / len(ws); P0 /= P0.sum()
        res[plab] = dict(P_gt_1p5=float(P[grid > 1.5].sum()), P_gt_2p5=float(P[grid > 2.5].sum()), P_lt_m1p5=float(P[grid < -1.5].sum()),
                         e_post_median=float(es[np.searchsorted(np.cumsum(P.sum(1)), 0.5)]), P_e_gt_0p2=float(P[es > 0.2].sum()), P_e_gt_0p2_prior_only=float(P0[es > 0.2].sum()),
                         old=dict(P_e_gt_0p2=old["branches"][lab][plab]["P_e_gt_0p2"], P_gt_1p5=old["branches"][lab][plab]["P_gt_1p5"]))
        print(f"   prior '{plab}': P(e > 0.2) = {res[plab]['P_e_gt_0p2']:.3f} (prior alone {res[plab]['P_e_gt_0p2_prior_only']:.3f}; old script {res[plab]['old']['P_e_gt_0p2']:.3f});  "
              f"P(apsidal slope > +1.5 min/yr) = {res[plab]['P_gt_1p5']:.4f} (old {res[plab]['old']['P_gt_1p5']:.4f}); > +2.5: {res[plab]['P_gt_2p5']:.4f}; < -1.5: {res[plab]['P_lt_m1p5']:.4f}")
    out["branches"][lab] = res
json.dump(out, open(f"{PROJ}/results/dr4_night3_ecc.json", "w"), indent=1, default=float)
print("grid: e =", es.tolist(), "| omega step", ws[1] - ws[0], "| max |apsidal slope| on the grid:", float(np.nanmax(np.abs(grid))))
