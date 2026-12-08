"""EXPLORATORY (2026-12-04, after the referees' reports on paper v4; NOT pre-registered).

Transit times of an eclipsing pair with a third body, from a three-body integration, with the light-travel term.

Why: night3_alternatives.py (v1, v2) compared the transit times with the light-travel term alone. The science referee showed
that for a heavy third body (hypotheses H1 and H2) the dynamical delays are not small against it, so the timing factors of
the paper's Table 8 were too strong. This module computes the full prediction.

Convention (as in the astrometric fit): +z points away from the observer; an orbit with elements (i, Omega, omega) has
z = r sin(omega + f) sin i. A transit happens when the companion is nearer than its star (z_rel < 0) and the projected
separation is smallest. The observed time is the coordinate time plus z_pair / c, with z_pair the line-of-sight position of
the centre of mass of the eclipsing pair relative to the centre of mass of all three.
The outer orbit is the frozen astrometric orbit with the node that the velocities chose (night2_advisor_checks.py). The
position angle of the inner node is unknown, so every result is a function of the node difference dOmega.
"""
import numpy as np
import rebound

YR = 365.25
C_AU_MIN = 499.004784 / 60.0
J2017_5 = 2451545.0 + 17.5 * 365.25


def transit_times(m1, m2, m3, omega_rel_deg, kep, E, T0, P_in_d, dOm_deg, i_in_deg, e_in=0.0):
    """m1: the eclipsed star, m2: the body that transits it, m3: the third body (all in Msun).
    omega_rel_deg: argument of periastron of the third body's orbit around the pair.
    Returns, for each transit number E: (coordinate transit time of the model minus the LINEAR EPHEMERIS T0 + E P, light-travel
    term), both in minutes. Nothing observed enters here.
    (v1 of this function, 2026-12-04 12:05-12:20, subtracted the OBSERVED times instead, so the 'model' contained the
    observed residuals with the opposite sign: chi2 came out four times too large and the 'dynamical half-range' was the
    half-range of the observed residuals, 10 min, for every hypothesis. Caught because H0 fitted worse than a straight line by
    30 in chi2. No number from v1 was used.)"""
    sim = rebound.Simulation(); sim.G = 4 * np.pi ** 2; sim.integrator = "ias15"
    P_in, P_out = P_in_d / YR, kep["P_d"] / YR
    Om_out = np.radians(kep["Omega_deg"] + 180.0)                    # the node chosen by the velocities
    sim.add(m=m1)
    f0 = np.radians(270.0) - 2 * np.pi * (((T0 - J2017_5) / YR) % P_in) / P_in      # at T0 the companion is nearest the observer
    sim.add(m=m2, P=P_in, e=e_in, inc=np.radians(i_in_deg), Omega=Om_out + np.radians(dOm_deg), omega=0.0, f=f0)
    sim.add(m=m3, P=P_out, e=kep["e"], inc=np.radians(kep["i_deg"]), Omega=Om_out, omega=np.radians(omega_rel_deg), M=kep["M0"])
    sim.move_to_com(); p = sim.particles

    def g():                                                        # d/dt of the squared projected separation, / 2
        return (p[1].x - p[0].x) * (p[1].vx - p[0].vx) + (p[1].y - p[0].y) * (p[1].vy - p[0].vy)

    t_lin = (T0 + np.asarray(E, float) * P_in_d - J2017_5) / YR
    dt, lt = [], []
    for t0 in t_lin:
        ts = np.linspace(t0 - 0.55 * P_in, t0 + 0.55 * P_in, 45); gs, zs = [], []
        for t_ in ts:
            sim.integrate(t_); gs.append(g()); zs.append(p[1].z - p[0].z)
        br = [(ts[i], ts[i + 1]) for i in range(len(ts) - 1) if gs[i] < 0 <= gs[i + 1] and 0.5 * (zs[i] + zs[i + 1]) < 0]
        if not br:
            raise RuntimeError("no conjunction found")
        a, b = min(br, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - t0))
        for _ in range(48):
            mid = 0.5 * (a + b); sim.integrate(mid)
            if g() < 0:
                a = mid
            else:
                b = mid
        tm = 0.5 * (a + b); sim.integrate(tm)
        zc = (p[0].m * p[0].z + p[1].m * p[1].z) / (p[0].m + p[1].m)
        dt.append((tm - t0) * YR * 1440.0); lt.append(zc * C_AU_MIN)
    return np.array(dt), np.array(lt)


def mutual_inclination(i_in_deg, i_out_deg, dOm_deg):
    a, b, d = np.radians(i_in_deg), np.radians(i_out_deg), np.radians(dOm_deg)
    return float(np.degrees(np.arccos(np.cos(a) * np.cos(b) + np.sin(a) * np.sin(b) * np.cos(d))))


def detrend(y, E, sig):
    A = np.vstack([np.ones_like(E), E - E.mean()]).T / sig[:, None]
    b, *_ = np.linalg.lstsq(A, y / sig, rcond=None)
    return y - (A * sig[:, None]) @ b


def scan(m1, m2, m3, omega_rel_deg, kep, E, tc_bjd, sig_min, T0, P_in_d, dOm_step=15.0):
    """chi2 of the observed transit times against the three-body prediction, for both mirror inclinations of the inner orbit
    and a grid of node differences. sig_min: timing errors (min) to use in chi2."""
    E = np.asarray(E, float); tc = np.asarray(tc_bjd, float); sig = np.asarray(sig_min, float)
    y_obs = detrend((tc - tc.mean()) * 1440.0, E, sig)
    rows = []
    for i_in in (87.65, 180.0 - 87.65):
        for dOm in np.arange(-180.0, 180.0, dOm_step):
            dt, lt = transit_times(m1, m2, m3, omega_rel_deg, kep, E, T0, P_in_d, dOm, i_in)
            dyn, ltd, tot = detrend(dt, E, sig), detrend(lt, E, sig), detrend(dt + lt, E, sig)
            rows.append(dict(i_in=i_in, dOm=float(dOm), i_mut=mutual_inclination(i_in, kep["i_deg"], dOm),
                             chi2=float(np.sum(((y_obs - tot) / sig) ** 2)), chi2_light_time_only=float(np.sum(((y_obs - ltd) / sig) ** 2)),
                             half_range_dyn=float((dyn.max() - dyn.min()) / 2), half_range_lt=float((ltd.max() - ltd.min()) / 2), half_range_total=float((tot.max() - tot.min()) / 2)))
    return rows, float(np.sum((y_obs / sig) ** 2))


def marginal(rows, key="chi2", sel=lambda r: r["i_mut"] < 39.2 or r["i_mut"] > 140.8):
    """mean likelihood over the node difference (flat prior), restricted by sel; returned as exp(-chi2/2) averaged"""
    c = np.array([r[key] for r in rows if sel(r)])
    return float(np.mean(np.exp(-0.5 * (c - c.min()))) * np.exp(-0.5 * c.min())), float(c.min()), int(len(c))
