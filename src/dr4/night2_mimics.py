"""EXPLORATORY (2026-12-04; NOT pre-registered): two "could something else explain it" checks.

A  Can an ECCENTRIC inner orbit fake the duration trend? The third star turns the inner orbit's periastron at a rate similar
   to the nodal precession; with e > 0 that changes the speed and the impact parameter at transit. Three-body integration
   (IAS15) with the nodes ALIGNED (so the nodal term is zero at first order), e_in = 0.07 / 0.14 / 0.30 (Gaia: 0.14 +- 0.16)
   and every periastron direction; slope of the transit duration over the 8 years of TESS data.
B  Which white dwarfs does GALEX exclude as the outer companion? Blackbody of 0.02 / 0.03 Rsun at 741 pc behind
   E(B-V) = 0.089, against the nominal depth of the GALEX all-sky survey in the far ultraviolet (19.9 AB at 5 sigma;
   nominal, not measured at this position) and against the measured near-UV magnitude 17.28.
Output: results/dr4_night2_mimics.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N
import rebound
PROJ, YEAR = N.PROJ, 365.25
el = N.system_elements(); aR, k = 18.85, N.K_RR
out = {}

def run(e_in, w_in, dOm=0.0, i_in=87.65, span=8.0):
    sim = rebound.Simulation(); sim.G = 4 * np.pi ** 2; sim.integrator = "ias15"
    sim.add(m=el["m1"]); sim.add(m=el["m2"], P=N.P_B / YEAR, e=e_in, inc=np.radians(i_in), Omega=np.radians(dOm), omega=np.radians(w_in), M=0.3)
    sim.add(m=el["m3"], P=el["P_out"] / YEAR, e=el["e_out"], inc=np.radians(el["i_out"]), Omega=0.0, omega=np.radians(el["w_out"]), M=el["M0"])
    sim.move_to_com()
    a0 = sim.particles[1].orbit(primary=sim.particles[0]).a; Rs = a0 / aR
    ts = np.arange(0.0, span + 1e-9, N.P_B / YEAR); T, B, E, W = [], [], [], []
    for t in ts:
        sim.integrate(t); o = sim.particles[1].orbit(primary=sim.particles[0])
        fac = (1 - o.e ** 2) / (1 + o.e * np.sin(o.omega))
        b = o.a * np.cos(o.inc) / Rs * fac
        arg = np.sqrt(max((1 + k) ** 2 - b ** 2, 0.0)) / (o.a / Rs * np.sin(o.inc))
        P = 2 * np.pi * np.sqrt(o.a ** 3 / (sim.G * (el["m1"] + el["m2"])))
        T.append(P / np.pi * np.arcsin(min(arg, 1.0)) * np.sqrt(1 - o.e ** 2) / (1 + o.e * np.sin(o.omega)) * YEAR * 1440.0); B.append(abs(b)); E.append(o.e); W.append(o.omega)
    T, B = np.array(T), np.array(B); W = np.unwrap(np.array(W))
    return dict(T14_min_start=float(T[0]), slope_min_per_yr=float(np.polyfit(ts, T, 1)[0]), db_dt=float(np.polyfit(ts, B, 1)[0]), domega_deg_per_yr=float(np.degrees(np.polyfit(ts, W, 1)[0])), e_mean=float(np.mean(E)), b_start=float(B[0]))

A = {}
r0 = run(0.0, 0.0); print(f"A circular, nodes aligned: T14 {r0['T14_min_start'] / 60:.2f} h, slope {r0['slope_min_per_yr']:+.3f} min/yr, db/dt {r0['db_dt']:+.5f}")
A["e=0"] = r0
for e_in in (0.07, 0.14, 0.30):
    rows = [dict(omega=w, **run(e_in, w)) for w in range(0, 360, 30)]
    sl = np.array([r["slope_min_per_yr"] for r in rows]); tr = [r for r in rows if r["b_start"] < 1 + k]
    A[f"e={e_in}"] = dict(rows=rows, max_abs_slope=float(np.max(np.abs(sl))), max_abs_slope_transiting=float(np.max(np.abs([r["slope_min_per_yr"] for r in tr]))) if tr else None,
                          apsidal_rate_deg_per_yr=float(np.median([r["domega_deg_per_yr"] for r in rows])))
    print(f"A e = {e_in:.2f}: periastron turns by {np.median([r['domega_deg_per_yr'] for r in rows]):+.3f} deg/yr; duration slope over 8 yr, by periastron direction (deg: min/yr): "
          + " ".join(f"{r['omega']}:{r['slope_min_per_yr']:+.2f}" for r in rows) + f"  -> largest |slope| {np.max(np.abs(sl)):.2f} min/yr")
out["A_eccentric_mimic"] = A

# ---------------------------------------------------------------- B
h, c, kB = 6.62607015e-27, 2.99792458e10, 1.380649e-16
def m_ab(T, R_sun, lam_A, A_lam, d_pc=741.0):
    nu = c / (lam_A * 1e-8); Bnu = 2 * h * nu ** 3 / c ** 2 / np.expm1(h * nu / (kB * T))
    f = np.pi * Bnu * (R_sun * 6.957e10 / (d_pc * 3.0857e18)) ** 2
    return -2.5 * np.log10(f) - 48.60 + A_lam
EBV = 0.275 / 3.1; A_FUV, A_NUV = 8.06 * EBV, 7.95 * EBV
B = dict(EBV=EBV, A_FUV=A_FUV, A_NUV=A_NUV, fuv_limit_AB_nominal=19.9, nuv_measured=17.28, rows=[])
Tg = np.array([8000, 10000, 12000, 15000, 20000, 25000, 30000, 40000.0])
for R in (0.02, 0.03):
    fu = np.array([m_ab(T, R, 1528.0, A_FUV) for T in Tg]); nu_ = np.array([m_ab(T, R, 2271.0, A_NUV) for T in Tg])
    Tfine = np.linspace(8000, 60000, 5201); T_lim = float(Tfine[np.argmax(np.array([m_ab(T, R, 1528.0, A_FUV) for T in Tfine]) < 19.9)])
    # share of the measured NUV flux that such a white dwarf would supply
    share = 10 ** (-0.4 * (nu_ - 17.28))
    B["rows"].append(dict(R_sun=R, T=Tg.tolist(), FUV_AB=fu.tolist(), NUV_AB=nu_.tolist(), share_of_measured_NUV=share.tolist(), T_excluded_above=T_lim))
    print(f"B white dwarf R = {R} Rsun: FUV(AB) at T = " + ", ".join(f"{int(T/1000)}kK:{m:.1f}" for T, m in zip(Tg, fu)) + f"  -> brighter than FUV 19.9 above {T_lim:.0f} K; share of the measured NUV flux at 15/20/30 kK: "
          + "/".join(f"{100*s:.0f}%" for s in share[[3, 4, 6]]))
out["B_white_dwarf_uv"] = B
json.dump(out, open(f"{PROJ}/results/dr4_night2_mimics.json", "w"), indent=1, default=float)
