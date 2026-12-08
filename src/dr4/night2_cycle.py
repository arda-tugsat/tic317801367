"""EXPLORATORY (2026-12-04; NOT pre-registered): the long-term eclipse history of TIC 317801367 as a precessing triple.

The inner (11.62-d) orbit's normal precesses about the total angular momentum, which is dominated by the outer orbit
(L_out / L_in ~ 10). Its inclination to our line of sight therefore swings by roughly +-i_mut around i_out = 73.5 deg, and
eclipses happen only while |cos i_in| < (1 + k) / (a/R*). This script integrates the three bodies directly (REBOUND,
WHFast) for +-1,500 yr for draws from the measured quantities and reports, per solution family:
  nodal period, the years in which the present eclipse season starts and ends, the year of the deepest (most central)
  eclipses, the fraction of time the system eclipses at all, and the eccentricity the inner orbit acquires.

Two measurements of the present drift are propagated separately (they are not independent, so they are NOT averaged):
  "tdv"    db/dt = -0.0085 +- 0.0026 /yr   (per-transit durations, injection-calibrated; results/dr4_night2_tdv.json)
  "global" db/dt = -0.0120 +- 0.0032 /yr   (joint light-curve fit; results/dr4_night2_precession.json)
and a third case "nodrift" (db/dt = 0 +- 0.0026), i.e. what the same data say if the trend is NOT real.
Solution families: the transit fixes |cos i_in| only, so i_in = 87.65 or 92.35 deg; and a given db/dt is produced by a
node difference dOmega near 0 (prograde, i_mut ~ 15-20 deg) or near 180 deg (retrograde, i_mut ~ 160-165 deg).
The near-perpendicular solutions (i_mut ~ 80-100 deg) are not propagated: they are Kozai-unstable (e_in -> 0.99 in ~200 yr).
"""
import json, os, sys, time

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N

PROJ = N.PROJ
YEAR = 365.25
P_IN = N.P_B / YEAR
K_RR = N.K_RR
T_NOW = 2024.88                      # reference epoch of the drift measurements (mean year of the 18 transits)


def build(dOm, i_in, el, aR):
    import rebound
    sim = rebound.Simulation(); sim.G = 4 * np.pi ** 2
    sim.integrator = "whfast"; sim.dt = P_IN / 25.0
    sim.add(m=el["m1"])
    sim.add(m=el["m2"], P=P_IN, e=0.0, inc=np.radians(i_in), Omega=np.radians(dOm), omega=0.0, M=0.3)
    sim.add(m=el["m3"], P=el["P_out"] / YEAR, e=el["e_out"], inc=np.radians(el["i_out"]), Omega=0.0, omega=np.radians(el["w_out"]), M=el["M0"])
    sim.move_to_com()
    return sim


def track(sim, t_end, step=0.5):
    """cos i_in, e_in sampled every `step` years out to t_end (may be negative)."""
    sgn = 1.0 if t_end > 0 else -1.0
    sim.dt = sgn * abs(sim.dt)
    ts = np.arange(0.0, abs(t_end) + step, step) * sgn
    ci = np.empty(len(ts)); ec = np.empty(len(ts))
    for j, t in enumerate(ts):
        sim.integrate(t, exact_finish_time=0)
        p = sim.particles
        r = np.array([p[1].x - p[0].x, p[1].y - p[0].y, p[1].z - p[0].z]); v = np.array([p[1].vx - p[0].vx, p[1].vy - p[0].vy, p[1].vz - p[0].vz])
        h = np.cross(r, v); ci[j] = h[2] / np.linalg.norm(h)
        mu = sim.G * (p[0].m + p[1].m)
        evec = np.cross(v, h) / mu - r / np.linalg.norm(r); ec[j] = np.linalg.norm(evec)
    return ts, ci, ec


def smooth(x, n=9):
    """running mean over n samples (removes the 2.16-yr and 11.6-d wiggles)"""
    k = np.ones(n) / n
    return np.convolve(np.pad(x, n // 2, mode="edge"), k, mode="valid")


def one(dOm, i_in, el, aR, span=1500.0):
    tf, cf, ef = track(build(dOm, i_in, el, aR), +span)
    tb, cb, eb = track(build(dOm, i_in, el, aR), -span)
    t = np.r_[tb[::-1][:-1], tf]; c = np.r_[cb[::-1][:-1], cf]; e = np.r_[eb[::-1][:-1], ef]
    b = aR * np.abs(smooth(c))
    ecl = b < 1 + K_RR
    i0 = int(np.argmin(np.abs(t)))
    # present season: contiguous eclipsing interval containing t = 0
    if not ecl[i0]:
        return None
    lo = i0
    while lo > 0 and ecl[lo - 1]:
        lo -= 1
    hi = i0
    while hi < len(t) - 1 and ecl[hi + 1]:
        hi += 1
    seg = slice(lo, hi + 1)
    j = lo + int(np.argmin(b[seg]))
    # nodal period from the autocorrelation-free route: successive maxima of the smoothed cos i
    cs = smooth(c, 21)
    pk = [k for k in range(1, len(cs) - 1) if cs[k] > cs[k - 1] and cs[k] >= cs[k + 1] and cs[k] > np.percentile(cs, 90)]
    pk = [k for n_, k in enumerate(pk) if n_ == 0 or (t[k] - t[pk[n_ - 1]]) > 100]
    per = float(np.median(np.diff(t[pk]))) if len(pk) >= 2 else float("nan")
    inc = np.degrees(np.arccos(smooth(c)))
    return dict(season_start=float(T_NOW + t[lo]), season_end=float(T_NOW + t[hi]), open_start=bool(lo == 0), open_end=bool(hi == len(t) - 1),
                b_min=float(b[j]), b_min_year=float(T_NOW + t[j]), frac_eclipsing=float(np.mean(ecl)), nodal_period_yr=per,
                i_in_min=float(inc.min()), i_in_max=float(inc.max()), e_in_max=float(e.max()), e_in_median=float(np.median(e)),
                grazing_until=float(T_NOW + t[lo + int(np.argmax(b[lo:j + 1] < 1 - K_RR))]) if np.any(b[lo:j + 1] < 1 - K_RR) else float("nan"),
                b_2030=float(np.interp(2030 - T_NOW, t, b)), b_2040=float(np.interp(2040 - T_NOW, t, b)), b_2000=float(np.interp(2000 - T_NOW, t, b)),
                b_1990=float(np.interp(1990 - T_NOW, t, b)), b_2018=float(np.interp(2018.98 - T_NOW, t, b)), b_now=float(np.interp(2026.9 - T_NOW, t, b)))


def solve_dOm(target_bdot, i_in, el, aR, family):
    """node difference that gives the target db/dt (secular formula; the N-body agrees to 4e-5 /yr)"""
    sign = 1.0 if np.cos(np.radians(i_in)) > 0 else -1.0

    def f(d):
        return aR * N.secular_dcosi(d, i_in, el)[0] * sign - target_bdot
    # brackets around 0 (prograde) and 180 (retrograde); the branch crossing zero slope sits at exactly 0 / 180
    centre = 0.0 if family == "prograde" else 180.0
    for lo, hi in ((centre - 40, centre), (centre, centre + 40)):
        try:
            if f(lo) * f(hi) < 0:
                return brentq(f, lo, hi, xtol=1e-4)
        except Exception:
            pass
    return None


def main(n_draw=40, seed=4):
    rng = np.random.default_rng(seed)
    base = N.system_elements()
    # v2 (2026-12-04 00:46): drift values after the injection bug in night2_tdv.py was fixed. The first run used
    # "tdv" -0.0085 +- 0.0026 (wrong errors) and "global" -0.0120 +- 0.0032; kept in dr4_night2_cycle_v1_old_drift_values.json
    cases = {"tdv_v2": (-0.0151, 0.0032),          # my reduction, corrected injection errors (+4.14 +- 0.86 min/yr)
             "referee_raw": (-0.0109, 0.0032),     # referee's re-extraction from raw pixels, same aperture (+2.99 +- 0.88)
             "referee_grown": (-0.0092, 0.0035),   # referee's larger aperture, the most hostile reduction (+2.52 +- 0.95)
             "nodrift": (0.0, 0.0030)}
    out = dict(T_NOW=T_NOW, n_draw=n_draw, cases={})
    t0 = time.time()
    for cname, (mu, sd) in cases.items():
        res = {}
        for i_in in (87.65, 92.35):
            for fam in ("prograde", "retrograde"):
                rows = []
                for _ in range(n_draw):
                    el = dict(base)
                    el["i_out"] = float(rng.normal(base["i_out"], 1.3)); el["m3"] = float(rng.normal(base["m3"], 0.007))
                    el["m2"] = float(np.clip(rng.normal(0.1065, 0.019), 0.05, 0.2)); el["m1"] = float(rng.normal(1.25, 0.08))
                    el["P_out"] = float(rng.normal(base["P_out"], 3.8))
                    aR = float(rng.normal(18.85, 0.6))
                    # the present inclination follows from b(2024.9) = 0.757 and the drawn a/R*
                    b0 = float(rng.normal(0.757, 0.03))
                    inc = np.degrees(np.arccos(b0 / aR)); ii = inc if i_in < 90 else 180.0 - inc
                    d = solve_dOm(float(rng.normal(mu, sd)), ii, el, aR, fam)
                    if d is None:
                        continue
                    r = one(d, ii, el, aR)
                    if r is None:
                        continue
                    n1 = np.array([np.sin(np.radians(ii)) * np.sin(np.radians(d)), -np.sin(np.radians(ii)) * np.cos(np.radians(d)), np.cos(np.radians(ii))])
                    n2 = np.array([0.0, -np.sin(np.radians(el["i_out"])), np.cos(np.radians(el["i_out"]))])
                    r.update(dOmega=float(d), i_mut=float(np.degrees(np.arccos(np.clip(n1 @ n2, -1, 1)))), i_in=float(ii), i_out=el["i_out"])
                    rows.append(r)
                key = f"i_in={i_in:.2f}/{fam}"
                res[key] = rows
                if rows:
                    q = lambda k: [float(x) for x in np.nanpercentile([r[k] for r in rows], [16, 50, 84])]
                    print(f"[{cname}] {key}: n={len(rows)}  i_mut {q('i_mut')}  dOmega {q('dOmega')}  season {q('season_start')} -> {q('season_end')}  "
                          f"b_min {q('b_min')} in {q('b_min_year')}  nodal period {q('nodal_period_yr')} yr  eclipsing {q('frac_eclipsing')}  "
                          f"e_in max {q('e_in_max')}  b(2030) {q('b_2030')}  [{time.time() - t0:.0f}s]", flush=True)
        out["cases"][cname] = res
    json.dump(out, open(f"{PROJ}/results/dr4_night2_cycle.json", "w"), indent=1, default=float)
    print("written")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
