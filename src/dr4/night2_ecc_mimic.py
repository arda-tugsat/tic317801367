"""EXPLORATORY (2026-12-04; NOT pre-registered): can an eccentric inner orbit fake the duration trend, once the geometry is
MATCHED to the observed transit (b = 0.757, T14 as observed) and the eccentricity is limited by the star's density?

Photo-eccentric constraint: a circular fit to the transit gives a/R* = 18.85; Kepler's law with the star's mass and radius
gives (a/R*)_true = 17.7 +- 0.9 (R* = 1.352) or 16.8 +- 0.9 (R* = 1.420). Their ratio g = (1 + e sin w)/sqrt(1 - e^2).
For each (e, w): build the triple with nodes aligned (no nodal drift at first order), inclination and R* chosen so that the
transit today has the observed b and duration; integrate 8 yr; slope of T14. Weight by the density constraint.
Output: results/dr4_night2_ecc_mimic.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N
import rebound
PROJ, YEAR = N.PROJ, 365.25
el = N.system_elements(); AR_FIT, k, B0 = 18.85, N.K_RR, 0.757
from astropy.table import Table
nss = Table.read("C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live/tab_nss_two_body_orbit.ecsv"); sb1 = nss[[str(x).startswith("SB1") for x in nss["solution_type"]]][0]
gaia = dict(e=float(sb1["eccentricity"]), e_err=float(sb1["eccentricity_error"]), omega_primary_deg=float(sb1["arg_periastron"]), omega_err=float(sb1["arg_periastron_error"]))
print("Gaia SB1:", gaia)

def run(e_in, w_deg, span=8.0):
    w = np.radians(w_deg); g = (1 + e_in * np.sin(w)) / np.sqrt(1 - e_in ** 2)
    aR_true = AR_FIT / g; fac = (1 - e_in ** 2) / (1 + e_in * np.sin(w)); cosi = B0 / (aR_true * fac)
    if cosi >= 1:
        return None
    sim = rebound.Simulation(); sim.G = 4 * np.pi ** 2; sim.integrator = "ias15"
    sim.add(m=el["m1"]); sim.add(m=el["m2"], P=N.P_B / YEAR, e=e_in, inc=np.arccos(cosi), Omega=0.0, omega=w, M=0.3)
    sim.add(m=el["m3"], P=el["P_out"] / YEAR, e=el["e_out"], inc=np.radians(el["i_out"]), Omega=0.0, omega=np.radians(el["w_out"]), M=el["M0"])
    sim.move_to_com(); a0 = sim.particles[1].orbit(primary=sim.particles[0]).a; Rs = a0 / aR_true
    ts = np.arange(0.0, span + 1e-9, N.P_B / YEAR); T = []
    for t in ts:
        sim.integrate(t); o = sim.particles[1].orbit(primary=sim.particles[0])
        f = (1 - o.e ** 2) / (1 + o.e * np.sin(o.omega)); b = o.a * np.cos(o.inc) / Rs * f
        P = 2 * np.pi * np.sqrt(o.a ** 3 / (sim.G * (el["m1"] + el["m2"])))
        arg = np.sqrt(max((1 + k) ** 2 - b ** 2, 0.0)) / (o.a / Rs * np.sin(o.inc))
        T.append(P / np.pi * np.arcsin(min(arg, 1.0)) * np.sqrt(1 - o.e ** 2) / (1 + o.e * np.sin(o.omega)) * YEAR * 1440.0)
    T = np.array(T)
    return dict(g=float(g), T14_h=float(T[:20].mean() / 60), slope=float(np.polyfit(ts, T, 1)[0]), i_deg=float(np.degrees(np.arccos(cosi))))

base = run(0.0, 0.0); print(f"circular: T14 {base['T14_h']:.2f} h, slope {base['slope']:+.3f} min/yr (second-order nodal term; subtracted below)")
es = np.array([0.03, 0.06, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]); ws = np.arange(0, 360, 15.0)
grid = np.full((len(es), len(ws)), np.nan); G = np.full_like(grid, np.nan)
for i, e_in in enumerate(es):
    for j, w in enumerate(ws):
        r = run(float(e_in), float(w))
        if r is not None:
            grid[i, j] = r["slope"] - base["slope"]; G[i, j] = r["g"]
out = dict(gaia_sb1=gaia, baseline=base, e=es.tolist(), omega_deg=ws.tolist(), apsidal_slope_min_per_yr=grid.tolist(), g=G.tolist(), branches={})
for lab, g_obs, sg in (("R* = 1.352 (741 pc)", 18.85 / 17.69, 0.072), ("R* = 1.420 (779 pc)", 18.85 / 16.84, 0.076)):
    W = np.exp(-0.5 * ((G - g_obs) / sg) ** 2); W[~np.isfinite(grid)] = 0.0
    rows = []
    print(f"--- density branch {lab}: g = {g_obs:.3f} +- {sg:.3f}  (e sin w ~ {g_obs - 1:+.3f})")
    for i, e_in in enumerate(es):
        w = W[i] / W[i].sum(); s = grid[i]; keep = W[i] > 0.05
        rows.append(dict(e=float(e_in), share_of_omega_allowed=float(np.mean(W[i] > 0.135)), slope_weighted_mean=float(np.nansum(w * s)), slope_min=float(np.nanmin(s[keep])) if keep.any() else None, slope_max=float(np.nanmax(s[keep])) if keep.any() else None,
                         P_gt_1p5=float(np.nansum(w[s > 1.5])), P_gt_2p5=float(np.nansum(w[s > 2.5])), rel_evidence=float(W[i].mean())))
        print(f"   e = {e_in:.2f}: periastron directions within 2 sigma of the density: {100 * rows[-1]['share_of_omega_allowed']:3.0f} %; apsidal slope there {rows[-1]['slope_min']:+.2f} .. {rows[-1]['slope_max']:+.2f} min/yr; "
              f"P(> +1.5) {rows[-1]['P_gt_1p5']:.3f}, P(> +2.5) {rows[-1]['P_gt_2p5']:.3f}; relative weight of this e {rows[-1]['rel_evidence']:.3f}")
    res = dict(g_obs=g_obs, sigma=sg, rows=rows)
    for plab, pe in (("flat in e, 0-0.4", np.ones(len(es))), ("half-normal, sigma 0.2", np.exp(-0.5 * (es / 0.2) ** 2)), ("Gaia SB1: N(0.14, 0.16)", np.exp(-0.5 * ((es - gaia["e"]) / gaia["e_err"]) ** 2))):
        de = np.gradient(es); P = (pe * de)[:, None] * W / len(ws); P /= P.sum()
        res[plab] = dict(P_gt_1p5=float(P[grid > 1.5].sum()), P_gt_2p5=float(P[grid > 2.5].sum()), P_lt_m1p5=float(P[grid < -1.5].sum()), e_post_median=float(es[np.searchsorted(np.cumsum(P.sum(1)), 0.5)]),
                         P_e_gt_0p2=float(P[es > 0.2].sum()))
        print(f"   prior on e '{plab}': P(apsidal turning lengthens the transit by > 1.5 min/yr) = {res[plab]['P_gt_1p5']:.3f}; by > 2.5 min/yr = {res[plab]['P_gt_2p5']:.3f}; shortens by > 1.5 = {res[plab]['P_lt_m1p5']:.3f}; P(e > 0.2 | density) = {res[plab]['P_e_gt_0p2']:.2f}")
    out["branches"][lab] = res
json.dump(out, open(f"{PROJ}/results/dr4_night2_ecc_mimic.json", "w"), indent=1, default=float)
