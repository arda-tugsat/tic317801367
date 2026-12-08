"""EXPLORATORY (2026-12-04, NOT pre-registered). Version 3 of the density constraint on the eccentricity of the inner orbit.

Version 3 (second referee round; version 2 kept as night3_ecc_v2_coarse_grid.py with its output): P(e > 0.2) was integrated on the
8 eccentricities by 24 angles of the three-body grid. That grid is too coarse for an integral over e (the referee obtained
17-38 % on a fine grid against 15-37 %; I reproduce that here). The integral needs no three-body run: the density ratio is
g = (1 + e sin w) / sqrt(1 - e^2) (Dawson & Johnson 2012). It is now done on 400 x 360 points, with and without the geometric
probability of transit in the prior. The slopes of the duration (three-body grid) are interpolated to the same points as
slope / e^2, which is smooth in e. The prior-only values are now exact (28.5, 39.5, 50.0 %).

Why a new version: night2_ecc_mimic.py took the photo-eccentric ratio g = (a/R*)_transit / (a/R*)_Kepler and its uncertainty from
numbers typed into the script (18.85/17.69 +- 0.072). The uncertainty was too small: the transit posterior alone has
a/R* = 18.85 +2.49 -1.58. Here g and its (asymmetric) distribution are computed from the result files:
  (a/R*)_transit : quantiles of the MCMC posterior, paper/data/fitF_317801367.json (split normal through the 16/50/84 % points)
  (a/R*)_Kepler  : the semi-major axis of the inner orbit and R* from results/dr4_night2_system.json (both parallax branches)
The three-body grid (apsidal slope and g for each e, omega) is re-used from results/dr4_night2_ecc_mimic.json: it does not depend
on the uncertainty.  The old script and its output are kept unchanged.
Third referee round: a last block repeats P(e > 0.2) with a/R* from the refits of the transit that have the red dwarf's
modulation in the model (night3_refit_modulation.py), corrected-parallax branch. The adopted numbers are unchanged.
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
# fine grid: g analytic; the three-body slopes interpolated as slope / e^2 (periodic in the angle)
ef = (np.arange(400) + 0.5) * 0.4 / 400; wf = np.radians((np.arange(360) + 0.5)); EF, WF = np.meshgrid(ef, wf, indexing="ij"); GF = (1 + EF * np.sin(WF)) / np.sqrt(1 - EF ** 2)
wsr = np.radians(ws); s2 = np.where(np.isfinite(grid), grid, 0.0) / es[:, None] ** 2
s2w = np.array([np.interp(np.degrees(wf), np.r_[ws, ws[0] + 360.0], np.r_[row, row[0]], period=360.0) for row in s2])               # (n_e, 360)
SF = np.array([np.interp(ef, es, s2w[:, j_]) for j_ in range(len(wf))]).T * EF ** 2
# check of the angle convention: the analytic g against the g of the three-body grid
gchk = (1 + es[:, None] * np.sin(wsr)[None, :]) / np.sqrt(1 - es[:, None] ** 2); okg = np.isfinite(G)
print(f"g: analytic formula against the three-body grid: largest difference {np.max(np.abs(gchk[okg] - G[okg])):.3f} (median {np.median(np.abs(gchk[okg] - G[okg])):.4f})")
out["g_check_max_abs_diff"] = float(np.max(np.abs(gchk[okg] - G[okg])))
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
    for plab, pef in (("flat in e, 0-0.4", lambda e_: np.ones_like(e_)), ("half-normal, sigma 0.2", lambda e_: np.exp(-0.5 * (e_ / 0.2) ** 2)), ("Gaia SB1: N(0.14, 0.16)", lambda e_: np.exp(-0.5 * ((e_ - gaia["e"]) / gaia["e_err"]) ** 2))):
        pe = pef(es); de = np.gradient(es); P = (pe * de)[:, None] * W / len(ws); P /= P.sum()                           # version 2, coarse grid (kept for comparison)
        Wf = np.interp(GF, cen, h, left=0.0, right=0.0); res[plab] = {}
        for tlab, wt in (("", np.ones_like(GF)), ("_transit_weighted", (1 + EF * np.sin(WF)) / (1 - EF ** 2))):
            Pf = pef(EF) * Wf * wt; Pf /= Pf.sum(); P0 = pef(EF) * wt; P0 /= P0.sum()
            res[plab].update({f"P_e_gt_0p2{tlab}": float(Pf[EF > 0.2].sum()), f"P_e_gt_0p2_prior_only{tlab}": float(P0[EF > 0.2].sum()),
                              f"P_gt_1p5{tlab}": float(Pf[SF > 1.5].sum()), f"P_gt_2p5{tlab}": float(Pf[SF > 2.5].sum()), f"P_lt_m1p5{tlab}": float(Pf[SF < -1.5].sum())})
        Pf = pef(EF) * Wf; Pf /= Pf.sum(); ce = np.cumsum(Pf.sum(1))
        res[plab].update(e_post_median=float(ef[np.searchsorted(ce, 0.5)]), coarse_grid=dict(P_e_gt_0p2=float(P[es > 0.2].sum()), P_gt_1p5=float(P[grid > 1.5].sum())),
                         old=dict(P_e_gt_0p2=old["branches"][lab][plab]["P_e_gt_0p2"], P_gt_1p5=old["branches"][lab][plab]["P_gt_1p5"]))
        r_ = res[plab]
        print(f"   prior '{plab}': P(e > 0.2) = {r_['P_e_gt_0p2']:.3f} (prior alone {r_['P_e_gt_0p2_prior_only']:.3f}; with the transit probability in the prior {r_['P_e_gt_0p2_transit_weighted']:.3f}, prior alone {r_['P_e_gt_0p2_prior_only_transit_weighted']:.3f}; "
              f"coarse grid {r_['coarse_grid']['P_e_gt_0p2']:.3f});  P(slope > +1.5 min/yr) = {r_['P_gt_1p5']:.4f} ({r_['P_gt_1p5_transit_weighted']:.4f}; coarse {r_['coarse_grid']['P_gt_1p5']:.4f}); > +2.5: {r_['P_gt_2p5']:.4f}; < -1.5: {r_['P_lt_m1p5']:.4f}")
    out["branches"][lab] = res
rf = R("dr4_night3_refit_modulation.json")["summary"]; hR = sysj["host"]["corr"]["R_star"]; out["refit_variants"] = {}
PRI = (("flat in e, 0-0.4", lambda e_: np.ones_like(e_)), ("half-normal, sigma 0.2", lambda e_: np.exp(-0.5 * (e_ / 0.2) ** 2)), ("Gaia SB1: N(0.14, 0.16)", lambda e_: np.exp(-0.5 * ((e_ - gaia["e"]) / gaia["e_err"]) ** 2)))
for mode in ("harm", "pre"):
    aR_r = rng.normal(rf[mode]["aR"], rf[mode]["aR_sd"], NS); aR_kep = 215.032 * rng.normal(A_IN, A_IN_ERR, NS) / rng.normal(float(hR[2]), float(hR[3] - hR[1]) / 2, NS)
    g = aR_r / aR_kep; edges = np.linspace(0.3, 2.2, 381); h, _ = np.histogram(g, bins=edges, density=True); cen = 0.5 * (edges[1:] + edges[:-1])
    h = np.convolve(h, ker / ker.sum(), mode="same"); Wf = np.interp(GF, cen, h, left=0.0, right=0.0); v = {}
    for plab, pef in PRI:
        Pf = pef(EF) * Wf; Pf /= Pf.sum(); v[plab] = float(Pf[EF > 0.2].sum())
    out["refit_variants"][mode] = dict(aR=[rf[mode]["aR"], rf[mode]["aR_sd"]], g_q=[float(x) for x in np.percentile(g, [16, 50, 84])], P_e_gt_0p2=v)
    print(f"refit '{mode}': a/R* = {rf[mode]['aR']:.1f} +- {rf[mode]['aR_sd']:.1f}; g = {np.median(g):.2f} ({np.percentile(g, 16):.2f}-{np.percentile(g, 84):.2f}); P(e > 0.2) = " + ", ".join(f"{100 * x:.1f} %" for x in v.values()))
json.dump(out, open(f"{PROJ}/results/dr4_night3_ecc.json", "w"), indent=1, default=float)
print("grid: e =", es.tolist(), "| omega step", ws[1] - ws[0], "| max |apsidal slope| on the grid:", float(np.nanmax(np.abs(grid))))
