"""EXPLORATORY (2026-12-04, second referee round; NOT pre-registered).

One place for the adopted masses and orbit sizes. Before this script three values of the mass of Ab were in use (0.102 from
the adopted K in the tables, 0.106 inside the block that gave M_B and a_out, 0.11 typed in night3_alternatives.py), and the
inputs of the mass of Ab were typed normal distributions in make_tables_v4.py (second science referee, two findings).
Everything here is drawn from result files:
  M*      results/dr4_night2_system.json (adopted 1.25 +- 0.08; the same on both parallax branches)
  i_in    paper/data/fitF_317801367.json (posterior quantiles of the transit fit, split normal)
  K       results/dr4_night3_rv_adopted.json (adopted fit) - other values of K through mass_ab()
  alpha   frozen report, Keplerian fit and its posterior (photocentre semi-major axis), P_out the same
  parallax  results/dr4_night2_system.json, per branch
M_Ab from the mass function of a circular orbit; M_B (dark companion) from the photocentre orbit with the inner-pair mass of
the same draw. Output: results/dr4_night3_masses.json
"""
import json, os, sys
import numpy as np

PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"; LIVE = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live"
KCONST = 212.905            # (2 pi G Msun / day)^(1/3), km/s
P_IN = 11.6245058; YEAR = 365.25; NMC = 400000
Q = [2.5, 16, 50, 84, 97.5]


def split_normal(rng, lo, med, hi, n):
    z = rng.standard_normal(n); return med + np.where(z < 0, z * (med - lo), z * (hi - med))


def inputs():
    sysj = json.load(open(f"{PROJ}/results/dr4_night2_system.json")); fit = json.load(open(f"{PROJ}/paper/data/fitF_317801367.json"))
    rep = json.load(open(f"{LIVE}/report_run2_controls/report.json"))["B"]; ms = sysj["host"]["corr"]["M_star"]
    return sysj, fit, rep, (ms[2], (ms[3] - ms[1]) / 2)


def mass_ab(K, sK, seed=5, n=NMC, full=False):
    """mass of Ab (Msun) for a semi-amplitude K +- sK (km/s): returns quantiles (2.5, 16, 50, 84, 97.5 %); circular orbit"""
    sysj, fit, rep, (M1, M1E) = inputs(); rng = np.random.default_rng(seed)
    m1 = rng.normal(M1, M1E, n); inc = np.radians(split_normal(rng, *fit["inc_deg"], n)); Kd = rng.normal(K, sK, n)
    m2 = np.full(n, 0.1)
    for _ in range(60):                                             # fixed-point solution of the mass function
        m2 = Kd * P_IN ** (1 / 3) * (m1 + m2) ** (2 / 3) / (KCONST * np.sin(inc))
    return (m2, m1, inc) if full else [float(x) for x in np.percentile(m2, Q)]


def main():
    sysj, fit, rep, (M1, M1E) = inputs(); rva = json.load(open(f"{PROJ}/results/dr4_night3_rv_adopted.json"))
    m2, m1, inc = mass_ab(rva["K"], rva["sigma_K"], full=True); rng = np.random.default_rng(6); n = len(m2)
    a0q = rep["kep_posterior"]["a0_mas"]; a0 = rng.normal(rep["kep"]["a0_mas"], (a0q[3] - a0q[1]) / 2, n)
    Pq = rep["kep_posterior"]["P_yr"]; Pout = rng.normal(rep["kep"]["P_d"], (Pq[3] - Pq[1]) / 2 * YEAR, n) / YEAR
    out = dict(inputs=dict(M_star=[M1, M1E], K=[rva["K"], rva["sigma_K"]], inc_deg=fit["inc_deg"], a0_mas=[rep["kep"]["a0_mas"], (a0q[3] - a0q[1]) / 2], P_out_d=[rep["kep"]["P_d"], (Pq[3] - Pq[1]) / 2 * YEAR]),
               quantiles=Q, M_Ab=[float(x) for x in np.percentile(m2, Q)], M_Ab_MJ=[float(x) for x in np.percentile(m2 * 1047.57, Q)], P_Ab_below_0p075=float(np.mean(m2 < 0.075)),
               a_in_au=[float(x) for x in np.percentile(((m1 + m2) * (P_IN / YEAR) ** 2) ** (1 / 3), Q)], branches={})
    for lab in ("corr", "raw"):
        pl = sysj["host"][lab]["parallax_mas"]; plx = float(pl[2]) if isinstance(pl, list) else float(pl); plx_e = float((pl[3] - pl[1]) / 2) if isinstance(pl, list) else 0.0081
        aph = a0 / rng.normal(plx, plx_e, n); m_in = m1 + m2; m3 = np.full(n, 0.26)
        for _ in range(80):                                         # a_phot = M_B P^(2/3) / (M_in + M_B)^(2/3)
            m3 = aph * (m_in + m3) ** (2 / 3) / Pout ** (2 / 3)
        aout = ((m_in + m3) * Pout ** 2) ** (1 / 3); ain = (m_in * (P_IN / YEAR) ** 2) ** (1 / 3)
        q = lambda x: [float(v) for v in np.percentile(x, Q)]
        out["branches"][lab] = dict(parallax_mas=[plx, plx_e], a_phot_au=q(aph), M_B_dark=q(m3), a_out_au=q(aout), a_out_mas=q(aout * plx), ratio_a=q(aout / ain), M_total=q(m_in + m3), M_in=q(m_in),
                                    ratio_P=float(rep["kep"]["P_d"] / P_IN))
        b = out["branches"][lab]
        print(f"[{lab}] parallax {plx:.4f}: M_Ab {out['M_Ab'][2]:.4f} (+{out['M_Ab'][3] - out['M_Ab'][2]:.4f} -{out['M_Ab'][2] - out['M_Ab'][1]:.4f}); M_B (dark) {b['M_B_dark'][2]:.4f} (+{b['M_B_dark'][3] - b['M_B_dark'][2]:.4f} -{b['M_B_dark'][2] - b['M_B_dark'][1]:.4f}; 95 %: {b['M_B_dark'][0]:.3f}-{b['M_B_dark'][4]:.3f}); "
              f"a_out {b['a_out_au'][2]:.4f} +- {(b['a_out_au'][3] - b['a_out_au'][1]) / 2:.4f} au; a_out/a_in {b['ratio_a'][2]:.2f}; total mass {b['M_total'][2]:.3f}; a_in {out['a_in_au'][2]:.4f} +- {(out['a_in_au'][3] - out['a_in_au'][1]) / 2:.4f} au")
    json.dump(out, open(f"{PROJ}/results/dr4_night3_masses.json", "w"), indent=1)


if __name__ == "__main__":
    main()
