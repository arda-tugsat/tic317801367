"""Validation of nbody_timing.py: (1) sign of the light-travel-time term, (2) size of the dynamical delay vs the
Borkovits et al. (2016) leading-order amplitude, (3) independence from the inner mass. Prints a table; no files written."""
import csv, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nbody_timing as nt

PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
tt = list(csv.DictReader(open(f"{PROJ}/paper/data/transit_times.csv")))
E = np.array([int(r["epoch"]) for r in tt]); TC = np.array([float(r["tc_bjd_tdb"]) for r in tt])
OC = np.array([float(r["oc_min_vs_18tr_ephemeris"]) for r in tt]) / 1440
SG = np.array([float(r["sigma_min_formal"]) for r in tt]) / 1440 * 1.73
T = nt.Timing(TC, E, OC, SG, 11.6245054)


def oz(t, P, e, w, inc, ph0):
    Mn = 2 * np.pi * (((t - nt.J2016) / 365.25) / P + ph0); Ek = Mn.copy()
    for _ in range(30):
        Ek = Ek - (Ek - e * np.sin(Ek) - Mn) / (1 - e * np.cos(Ek))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(Ek / 2), np.sqrt(1 - e) * np.cos(Ek / 2))
    return (1 - e * np.cos(Ek)) * np.sin(nu + w) * np.sin(inc)


A = np.column_stack([np.ones_like(E, dtype=float), E])
res = lambda y: y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
CASES = ((40., 0.5, 0.3, 1.0, 1.2, 0.3, 0.001), (5., 0.3, 0.2, 2.0, 1.4, 0.7, 0.001), (2., 0.3, 0., 0., 1.5708, 0.2, 0.001), (5., 0.3, 0.2, 2.0, 1.4, 0.7, 0.11))
print("LTTE sign and dynamical part (z toward observer; analytic formula of scenario_v3: delay = +frac a z / c)")
for (P_o, m_o, e_o, w_o, inc_o, ph_o, mb) in CASES:
    tm = T.model_times("onF", 1.29, mb, m_o, P_o, e_o, w_o, 0.0, inc_o, ph_o)
    Mt = 1.29 + mb + m_o; a = (Mt * P_o ** 2) ** (1 / 3)
    lt = (m_o / Mt) * a * oz(TC, P_o, e_o, w_o, inc_o, ph_o) * 499.004784 / 86400
    d, l = res(tm - E * T.P * 365.25), res(lt)
    Ad = (1 / (2 * np.pi)) * (m_o / Mt) * (11.6245 ** 2 / (P_o * 365.25)) * (1 - e_o ** 2) ** -1.5 * 1440
    print(f"  P_out={P_o:5.1f} yr m_C={m_o} m_b={mb}: rms LTTE {np.std(l)*1440:5.2f} | rms(NB - LTTE) {np.std(d - l)*1440:5.2f}"
          f" | rms(NB + LTTE) {np.std(d + l)*1440:5.2f} | A_dyn (formula) {Ad:5.2f} min")
nt.C_AU_YR = 1e30          # switch off light travel: dynamical delay alone
print("dynamical delay alone (c -> infinity):")
for (P_o, m_o, e_o, w_o, inc_o, ph_o, mb) in CASES[:3]:
    tm = T.model_times("onF", 1.29, mb, m_o, P_o, e_o, w_o, 0.0, inc_o, ph_o); d = res(tm - E * T.P * 365.25)
    Ad = (1 / (2 * np.pi)) * (m_o / (1.29 + mb + m_o)) * (11.6245 ** 2 / (P_o * 365.25)) * (1 - e_o ** 2) ** -1.5 * 1440
    print(f"  P_out={P_o:5.1f} yr: rms {np.std(d)*1440:5.2f} min, peak-to-peak {np.ptp(d)*1440:5.2f} min; A_dyn formula {Ad:5.2f} min")
