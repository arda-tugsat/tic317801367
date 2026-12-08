"""Transit (eclipse) times of a hierarchical triple by direct 3-body integration (REBOUND, WHFast), including the
light-travel time across the outer orbit, for comparison with the 18 measured transit times of TIC 317801367.

nbody_dchi2(kind, ...) -> chi2(times with the companion's full effect) - chi2(linear ephemeris), ephemeris refitted,
with the same O-C values and inflated errors as the light-travel-only likelihood of scenario_v3.py.
  kind 'onF' : inner pair = F star (m_a) + transiting object (m_b); outer body = companion (relative orbit as simulated)
  kind 'SEB' : inner pair = eclipsing pair of the companion (m_a eclipsed, m_b eclipser); outer body = F star
               (the F star's orbit relative to the pair is the companion's relative orbit reversed: omega + pi)
  kind 'STP' : inner pair = companion star (m_a) + planet (m_b); outer body = F star (omega + pi)
Conventions: REBOUND's right-handed frame with x = North (= scenario_v3 ddec) and y = East (= dra), so z = x cross y points
TOWARD the observer; arrival time = event time - z(emitting body)/c; the transiting body is in front when its z is larger.
The inner orbit's node Om_in is free (the transit fixes only its inclination).
Self-test: python nbody_timing.py
"""
import numpy as np
import rebound
from scipy.optimize import brentq

C_AU_YR = 63241.07708426628
J2016 = 2457389.0


class Timing:
    def __init__(self, tc_bjd, epochs, oc_days, sig_days, p_in_days, inc_in_deg=87.65):
        self.TC, self.E, self.OC, self.SIG = np.asarray(tc_bjd), np.asarray(epochs), np.asarray(oc_days), np.asarray(sig_days)
        self.P = p_in_days / 365.25
        self.inc = np.radians(inc_in_deg)
        A = np.column_stack([np.ones_like(self.E, dtype=float), self.E]) / self.SIG[:, None]
        self.A, self.H = A, np.linalg.pinv(A)
        self.chi0 = self._chi2(self.OC)

    def _chi2(self, Y):
        Yw = Y / self.SIG; c = self.H @ Yw; return float(np.sum((Yw - self.A @ c) ** 2))

    def model_times(self, kind, m_a, m_b, m_out, P_out_yr, e_out, w_out, Om_out, inc_out, ph0_out, Om_in=0.0, dt_frac=1 / 60.0):
        """Arrival times (days, relative to the first event) of the inner transits/eclipses at the observed epochs."""
        sim = rebound.Simulation()
        sim.G = 4 * np.pi ** 2                                    # au, yr, Msun
        sim.integrator = "whfast"
        sim.dt = self.P * dt_frac
        t0 = (self.TC[0] - J2016) / 365.25                        # sim time 0 = first observed transit
        sim.add(m=m_a)
        sim.add(m=m_b, P=self.P, e=0.0, inc=self.inc, Omega=Om_in, omega=0.0, f=0.5 * np.pi)   # z = +r: in front at t = 0
        w_o = w_out + (np.pi if kind in ("SEB", "STP") else 0.0)
        sim.add(m=m_out, P=P_out_yr, e=e_out, inc=inc_out, Omega=Om_out, omega=w_o, M=2 * np.pi * (t0 / P_out_yr + ph0_out))
        sim.move_to_com()
        emit = 0 if kind in ("onF", "SEB", "STP") else 0         # light from body 0 (the star being crossed)

        def gfun(s):
            p = s.particles
            dx, dy = p[1].x - p[0].x, p[1].y - p[0].y
            return dx * (p[1].vx - p[0].vx) + dy * (p[1].vy - p[0].vy)

        out = []
        prev_t, prev_E = 0.0, int(self.E[0])
        Peff = self.P
        for E in self.E:
            guess = prev_t + (E - prev_E) * Peff
            ta, tb = guess - 0.25 / 365.25, guess + 0.25 / 365.25
            sim.integrate(ta)
            base = sim.copy()

            def g(t):
                s = base.copy(); s.integrate(t); return gfun(s)
            ga, gb = g(ta), g(tb)
            if not (ga < 0 < gb):                                 # transit not bracketed within +-0.25 d: flag the draw
                return None
            tt = brentq(g, ta, tb, xtol=1e-10)
            s = base.copy(); s.integrate(tt)
            p = s.particles
            if p[1].z < p[0].z:                                   # occultation, not transit
                return None
            out.append(tt - p[emit].z / C_AU_YR)
            if E > prev_E and len(out) >= 2:
                Peff = (out[-1] - out[0]) / (E - self.E[0])
            prev_t, prev_E = tt, E
        return (np.array(out) - out[0]) * 365.25

    def dchi2(self, *args, **kw):
        tm = self.model_times(*args, **kw)
        if tm is None:
            return np.nan
        delay = tm - (self.E - self.E[0]) * self.P * 365.25       # any linear part is absorbed by the refit
        return self._chi2(self.OC - delay) - self.chi0


if __name__ == "__main__":
    import csv, sys, time
    PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
    tt = list(csv.DictReader(open(f"{PROJ}/paper/data/transit_times.csv")))
    E = np.array([int(r["epoch"]) for r in tt]); TC = np.array([float(r["tc_bjd_tdb"]) for r in tt])
    OC = np.array([float(r["oc_min_vs_18tr_ephemeris"]) for r in tt]) / 1440.0
    SG = np.array([float(r["sigma_min_formal"]) for r in tt]) / 1440.0 * 1.73
    T = Timing(TC, E, OC, SG, 11.6245054)
    # 1) negligible companion -> delays ~ 0
    t0 = time.time()
    tm = T.model_times("onF", 1.29, 0.11, 1e-9, 5.0, 0.0, 0.0, 0.0, np.pi / 2, 0.1)
    print("test 1 (no companion): max |delay| = %.4f min ; time %.3f s" % (np.max(np.abs(tm - E * T.P * 365.25 - (tm - E * T.P * 365.25).mean())) * 1440, time.time() - t0))
    # 2) wide companion: dynamical term ~ 0, LTTE must match the analytic Keplerian formula
    def orbit_z(t, P, e, w, Om, inc, ph0):
        Mn = 2 * np.pi * (((t - J2016) / 365.25) / P + ph0)
        Ek = Mn.copy()
        for _ in range(30):
            Ek = Ek - (Ek - e * np.sin(Ek) - Mn) / (1 - e * np.cos(Ek))
        nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(Ek / 2), np.sqrt(1 - e) * np.cos(Ek / 2))
        return (1 - e * np.cos(Ek)) * np.sin(nu + w) * np.sin(inc)
    for (P_o, m_o, e_o, w_o, inc_o, ph_o) in ((40.0, 0.5, 0.3, 1.0, 1.2, 0.3), (5.0, 0.3, 0.2, 2.0, 1.4, 0.7), (2.0, 0.3, 0.0, 0.0, 1.5708, 0.2)):
        tm = T.model_times("onF", 1.29, 0.001, m_o, P_o, e_o, w_o, 0.0, inc_o, ph_o)
        Mtot = 1.29 + 0.001 + m_o; a_rel = (Mtot * P_o ** 2) ** (1 / 3)
        lt = (m_o / Mtot) * a_rel * orbit_z(TC, P_o, e_o, w_o, 0.0, inc_o, ph_o) * 499.004784 / 86400.0
        d_nb = tm - E * T.P * 365.25
        A = np.column_stack([np.ones_like(E, dtype=float), E]); res = lambda y: y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        r_nb, r_lt = res(d_nb), res(lt - lt[0])
        A_dyn = (1 / (2 * np.pi)) * (m_o / Mtot) * (11.6245 ** 2 / (P_o * 365.25)) * (1 - e_o ** 2) ** -1.5 * 1440
        print(f"test 2 P_out={P_o} yr m={m_o}: rms(N-body - LTTE, detrended) = {np.std(r_nb - r_lt)*1440:.2f} min; rms LTTE = {np.std(r_lt)*1440:.2f} min;"
              f" A_dyn formula = {A_dyn:.2f} min; dchi2 N-body {T.dchi2('onF', 1.29, 0.001, m_o, P_o, e_o, w_o, 0.0, inc_o, ph_o):.2f}")
    t0 = time.time()
    for k in range(20):
        T.dchi2("onF", 1.29, 0.11, 0.3, 5.0, 0.2, 1.0, 0.5, 1.2, 0.3)
    print("timing per configuration: %.3f s" % ((time.time() - t0) / 20))
