"""EXPLORATORY (2026-12-04; NOT pre-registered): three checks prompted by the advisors' reports.

A  K_b with the outer orbit FIXED at its astrometric amplitude and the RV-chosen node (referee: 7.80 +- 1.33 km/s),
   for Gaia's pipeline RVs and for my two re-extractions from the epoch spectra, both parallax zero points.
D  How fast does a near-perpendicular inner orbit reach contact? (IAS15; referee: 381-389 yr at 85/100 deg, not ~200)
E  Eclipse-timing variations from the three-body dynamics alone (advisors disagree: 0.3-0.6 min vs 6.5-20 min).
Output: results/dr4_night2_advisor_checks.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_day_one as R
import night2_rv as V
import night2_precession as N

PROJ, LIVE, YEAR = N.PROJ, V.LIVE, 365.25
out = {}

# ---------------------------------------------------------------- A
from astropy.table import Table
nss = Table.read(LIVE + "/tab_nss_two_body_orbit.ecsv"); orb = nss[[str(x) == "Orbital" for x in nss["solution_type"]]][0]
el = dict(P_d=float(orb["period"]), e=float(orb["eccentricity"]), tperi_d=float(orb["t_periastron"]), omega_deg=float(orb["arg_periastron"]),
          i_deg=float(orb["inclination"]), a0_mas=float(orb["semi_major_axis"]), plx_mas=float(orb["parallax"]))
df = R.load_epoch_rv(LIVE, "target"); g = df[df.good].sort_values("bjd_tdb")
sets = {"gaia_pipeline": (g["bjd_tdb"].values.astype(float), g["v"].values.astype(float), g["ev"].values.astype(float))}
ep = json.load(open(f"{PROJ}/results/dr4_night2_rvs_spectra.json"))["epochs"]
for lab, kv, ke in (("spectra_CaT_template", "vB", "eB"), ("spectra_leave_one_out", "vA", "eA")):
    ok = [e for e in ep if np.isfinite(e[kv]) and np.isfinite(e[ke]) and e[ke] < 40]
    sets[lab] = (np.array([e["bjd"] for e in ok]), np.array([e[kv] for e in ok]), np.array([e[ke] for e in ok]))
A = {}
for lab, (t, v, e) in sets.items():
    row = {}
    for plab, plx in (("raw_1.284", None), ("corr_1.349", el["plx_mas"] + 0.0651)):
        vo = V.v_outer(t, el, plx=plx)[0] if plx is not None else V.v_outer(t, el)[0]
        free = V.fit_model(t, v, e, inner="fixed", outer=vo)
        fixed = V.fit_model(t, v + vo, e, inner="fixed")           # S fixed at -1 (the node the RVs choose)
        # node test at ONE common jitter (the free-S fit's): chi-squares of fits with different fitted jitters are not comparable
        right_j = V.fit_model(t, v + vo, e, inner="fixed", jitter=free["jitter"]); wrong_j = V.fit_model(t, v - vo, e, inner="fixed", jitter=free["jitter"])
        quad = V.fit_model(t, v, e, inner="fixed", trend=2)
        row[plab] = dict(n=int(len(t)), K_free=V.par(free, "K_b"), S_free=V.par(free, "S"), bic_free=free["bic"], K_fixed=V.par(fixed, "K_b"), jitter_fixed=fixed["jitter"],
                         bic_fixed=fixed["bic"], K_quadratic=V.par(quad, "K_b"), bic_quadratic=quad["bic"], chi2_node_wrong_minus_right=wrong_j["chi2"] - right_j["chi2"], jitter_common=free["jitter"],
                         K_out_amplitude=float((vo.max() - vo.min()) / 2))
    A[lab] = row
    r = row["corr_1.349"]; r0 = row["raw_1.284"]
    print(f"A {lab:22s} n={r['n']}: K free-S {r['K_free'][0]:.2f}+-{r['K_free'][1]:.2f} (S {r['S_free'][0]:+.2f}+-{r['S_free'][1]:.2f}, BIC {r['bic_free']:.1f}) | outer FIXED: {r['K_fixed'][0]:.2f}+-{r['K_fixed'][1]:.2f} "
          f"[1.349 mas], {r0['K_fixed'][0]:.2f}+-{r0['K_fixed'][1]:.2f} [1.284 mas] (BIC {r['bic_fixed']:.1f}, jitter {r['jitter_fixed']:.2f}) | quadratic {r['K_quadratic'][0]:.2f}+-{r['K_quadratic'][1]:.2f} (BIC {r['bic_quadratic']:.1f}) | "
          f"chi2(rejected node)-chi2(chosen node) at common jitter {r['jitter_common']:.2f}: {r['chi2_node_wrong_minus_right']:+.1f}; outer half-range at the sampled epochs {r['K_out_amplitude']:.2f}")
out["A_K_outer_fixed"] = A

# ---------------------------------------------------------------- D
import rebound
base = N.system_elements()
def build(dOm, i_in=87.65, integ="ias15"):
    sim = rebound.Simulation(); sim.G = 4 * np.pi ** 2; sim.integrator = integ
    sim.add(m=base["m1"]); sim.add(m=base["m2"], P=N.P_B / YEAR, e=0.0, inc=np.radians(i_in), Omega=np.radians(dOm), omega=0.0, M=0.3)
    sim.add(m=base["m3"], P=base["P_out"] / YEAR, e=base["e_out"], inc=np.radians(base["i_out"]), Omega=0.0, omega=np.radians(base["w_out"]), M=base["M0"])
    sim.move_to_com(); return sim
def e_in(sim):
    p = sim.particles; r = np.array([p[1].x - p[0].x, p[1].y - p[0].y, p[1].z - p[0].z]); v = np.array([p[1].vx - p[0].vx, p[1].vy - p[0].vy, p[1].vz - p[0].vz])
    mu = sim.G * (p[0].m + p[1].m); h = np.cross(r, v); return float(np.linalg.norm(np.cross(v, h) / mu - r / np.linalg.norm(r)))
ci, co, si, so = np.cos(np.radians(87.65)), np.cos(np.radians(base["i_out"])), np.sin(np.radians(87.65)), np.sin(np.radians(base["i_out"]))
D = {}
e_contact = 1 - (1.35 + 0.145) * 0.00465047 / 0.1112      # periastron = R* + R_b (1.35 + 0.145 Rsun, a = 0.1112 au) -> 0.9375
for imut in (45.0, 60.0, 75.0, 85.0, 100.0):
    dOm = float(np.degrees(np.arccos(np.clip((np.cos(np.radians(imut)) - ci * co) / (si * so), -1, 1))))
    sim = build(dOm); emax, t_hit, tt, t_max = 0.0, None, 0.0, 0.0
    while tt < 1200.0:
        tt += 1.0; sim.integrate(tt); ee = e_in(sim)
        if ee > emax:
            emax, t_max = ee, tt
        if ee > e_contact and t_hit is None:
            t_hit = tt
    D[f"{imut:.0f}"] = dict(dOmega=dOm, e_max_1200yr=emax, t_of_e_max_yr=t_max, t_contact_yr=t_hit, periastron_over_Rstar=float((1 - emax) * 0.1112 / (1.35 * 0.00465047)))
    print(f"D i_mut {imut:5.1f} deg (dOmega {dOm:5.1f}): e_max {emax:.3f} (first reached at {t_max:.0f} yr) -> closest approach {(1 - emax) * 0.1112 / (1.35 * 0.00465047):.2f} R*; "
          f"surfaces touch (e > {e_contact:.4f}) after {t_hit} yr   [point masses, no tides, no GR]")
out["D_kozai"] = dict(e_contact=e_contact, runs=D, note="point masses; tides and GR not included")

# ---------------------------------------------------------------- E
def transit_times(dOm, i_in, span_yr):
    sim = build(dOm, i_in, "whfast"); sim.dt = (N.P_B / YEAR) / 400.0
    p = sim.particles; ts, lt = [], []
    f_prev = None; t_prev = 0.0
    while sim.t < span_yr:
        sim.steps(1) if hasattr(sim, "steps") and callable(getattr(sim, "steps")) else sim.integrate(sim.t + sim.dt, exact_finish_time=0)
        x, y, z = p[1].x - p[0].x, p[1].y - p[0].y, p[1].z - p[0].z; vx, vy = p[1].vx - p[0].vx, p[1].vy - p[0].vy
        f = x * vx + y * vy
        if f_prev is not None and f_prev < 0 <= f and z > 0:
            tc = t_prev + (sim.t - t_prev) * (-f_prev) / (f - f_prev)
            ts.append(tc); lt.append(-(p[0].z) * 499.004784 / 60.0)       # light time of the F star (min): z towards the observer -> earlier
        f_prev, t_prev = f, sim.t
    return np.array(ts), np.array(lt)
E = {}
for lab, dOm, i_in in (("prograde, i_mut 17", 9.8, 87.65), ("prograde, i_mut 14 (no drift)", 0.0, 87.65), ("retrograde, i_mut 159", 189.8, 87.65), ("perpendicular-ish, i_mut 45", 43.4, 87.65)):
    ts, lt = transit_times(dOm, i_in, 30.0)
    n = np.arange(len(ts)); oc = (ts - np.polyval(np.polyfit(n, ts, 1), n)) * YEAR * 1440.0
    lt = lt - np.polyval(np.polyfit(n, lt, 1), n)
    m8 = ts < 8.0
    oc8 = (ts[m8] - np.polyval(np.polyfit(n[m8], ts[m8], 1), n[m8])) * YEAR * 1440.0
    E[lab] = dict(n=int(len(ts)), dyn_rms_min_30yr=float(oc.std()), dyn_half_range_min_30yr=float((oc.max() - oc.min()) / 2), dyn_rms_min_8yr=float(oc8.std()), dyn_half_range_min_8yr=float((oc8.max() - oc8.min()) / 2),
                  ltte_half_range_min=float((lt.max() - lt.min()) / 2))
    print(f"E {lab:32s}: {len(ts)} transits; dynamical O-C over 8 yr: rms {oc8.std():.2f} min, half-range {(oc8.max() - oc8.min()) / 2:.2f} min; over 30 yr: rms {oc.std():.2f}, half-range {(oc.max() - oc.min()) / 2:.2f}; light-travel half-range {(lt.max() - lt.min()) / 2:.2f} min")
out["E_etv"] = E
json.dump(out, open(f"{PROJ}/results/dr4_night2_advisor_checks.json", "w"), indent=1, default=float)
