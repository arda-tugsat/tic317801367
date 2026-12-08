"""EXPLORATORY (2026-12-04, after the fifth referee round; NOT pre-registered): could a planet orbit the F star INSIDE the
orbit of Ab?

The transit search for further planets covers periods below 33 d. night2_planets.py tested orbits around the inner pair
(from 0.18 au), around B and around all three stars, and none inside the 11.62-d orbit. The reader referee of the fifth round
pointed out that the periods of the search are therefore orbits on which no tested planet survives, except possibly those
around the F star alone, for which the formula of Holman & Wiegert (1999) gives a limit of about 0.048 au (3.5 d).

Here: the same three massive bodies and the same configuration as night2_planets.py (REBOUND, IAS15; inner orbit tilted by
17 deg against the outer one), with massless test planets on initially circular orbits around the F star, coplanar with the
inner orbit, a = 0.020 ... 0.100 au in steps of 0.004 au. A planet counts as lost when its osculating semi-major axis about
the F star has changed by more than 25 % or its eccentricity exceeds 0.5 (the rule of night2_planets.py), checked every year.
Survival for the run is not proof of stability over the age of the system. No tides, no relativity, point masses.

Usage: night3_planets_inner.py [T_END_yr, default 2000]. Output: results/dr4_night3_planets_inner.json
"""
import json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N
from night2_planets import hw99_s, elements

PROJ, YEAR = N.PROJ, 365.25
T_END = float(sys.argv[1]) if len(sys.argv) > 1 else 2000.0
STEP = 1.0
A_GRID = np.round(np.arange(0.020, 0.1001, 0.004), 3)


def main():
    import rebound
    el = N.system_elements(); rng = np.random.default_rng(13); i_in, dOm = 87.65, 9.8          # as in night2_planets.py
    sim = rebound.Simulation(); sim.G = 4 * np.pi ** 2; sim.integrator = "ias15"
    sim.add(m=el["m1"], name="F")
    sim.add(m=el["m2"], P=N.P_B / YEAR, e=0.0, inc=np.radians(i_in), Omega=np.radians(dOm), omega=0.0, M=0.3, name="b")
    sim.add(m=el["m3"], P=el["P_out"] / YEAR, e=el["e_out"], inc=np.radians(el["i_out"]), Omega=0.0, omega=np.radians(el["w_out"]), M=el["M0"], name="C")
    sim.N_active = 3; p = sim.particles; a_in = p[1].orbit(primary=p[0]).a; tp = []
    for k, a in enumerate(A_GRID):
        sim.add(m=0.0, a=float(a), e=0.0, M=float(rng.uniform(0, 2 * np.pi)), omega=0.0, primary=p[0], inc=np.radians(i_in), Omega=np.radians(dOm), name=f"S{k}")
        tp.append(dict(hash=f"S{k}", a0=float(a), P0_d=float(YEAR * np.sqrt(a ** 3 / el["m1"])), t_lost=None, e_max=0.0, a_min=float(a), a_max=float(a), why=None))
    sim.move_to_com(); alive = {d["hash"]: d for d in tp}; t0 = time.time(); t = 0.0
    mu_in = el["m2"] / (el["m1"] + el["m2"]); a_hw = float(hw99_s(mu_in, 0.0) * a_in)
    print(f"a_in {a_in:.4f} au; Holman-Wiegert limit for orbits around the F star {a_hw:.4f} au ({YEAR * np.sqrt(a_hw ** 3 / el['m1']):.2f} d); {len(tp)} test planets, T_END {T_END:.0f} yr", flush=True)
    out_fn = f"{PROJ}/results/dr4_night3_planets_inner.json"

    def dump(done):
        ok = [d for d in tp if d["t_lost"] is None]; lost = [d for d in tp if d["t_lost"] is not None]
        json.dump(dict(note=__doc__.split("Usage")[0].strip(), complete=bool(done), t_reached_yr=float(t), T_END_yr=T_END, n_orbits_Ab=float(t * YEAR / N.P_B), a_in_au=float(a_in), mu_in=float(mu_in),
                       holman_wiegert_1999_S_au=a_hw, holman_wiegert_1999_S_period_d=float(YEAR * np.sqrt(a_hw ** 3 / el["m1"])), particles=tp,
                       summary=dict(n=len(tp), n_survive=len(ok), survivors_a=[d["a0"] for d in ok], outermost_survivor_au=(max(d["a0"] for d in ok) if ok else None),
                                    outermost_survivor_period_d=(max(d["P0_d"] for d in ok) if ok else None), innermost_lost_au=(min(d["a0"] for d in lost) if lost else None),
                                    innermost_lost_period_d=(min(d["P0_d"] for d in lost) if lost else None), t_lost_max_yr=(max(d["t_lost"] for d in lost) if lost else None),
                                    e_max_survivors=[d["e_max"] for d in ok])), open(out_fn if done else out_fn + ".part", "w"), indent=1, default=float)

    while t < T_END - 1e-9:
        t = min(t + STEP, T_END); sim.integrate(t); P_ = sim.particles; F = P_["F"]; c = np.array([F.x, F.y, F.z]); v = np.array([F.vx, F.vy, F.vz]); lost = []
        for h, d in alive.items():
            q = P_[h]; a, e, _ = elements(np.array([[q.x, q.y, q.z]]) - c, np.array([[q.vx, q.vy, q.vz]]) - v, sim.G * F.m); a, e = float(a[0]), float(e[0])
            bad_a = (not np.isfinite(a)) or a <= 0 or abs(a / d["a0"] - 1) > 0.25
            if bad_a or e > 0.5:
                d["t_lost"] = t; d["why"] = "a" if bad_a else "e"; lost.append(h)
            else:
                d["e_max"] = max(d["e_max"], e); d["a_min"] = min(d["a_min"], a); d["a_max"] = max(d["a_max"], a)
        for h in lost:
            sim.remove(h); del alive[h]
        if int(round(t)) % 50 == 0 or t >= T_END or t in (1.0, 5.0, 10.0):
            print(f"  t = {t:6.0f} yr: alive {len(alive)} of {len(tp)}, outermost {max((d['a0'] for d in alive.values()), default=float('nan')):.3f} au  [{time.time() - t0:.0f} s, dt {sim.dt:.2e}]", flush=True)
            dump(False)
    dump(True)
    if os.path.exists(out_fn + ".part"):
        os.remove(out_fn + ".part")
    for d in tp:
        print(f"  a0 {d['a0']:.3f} au (P {d['P0_d']:.2f} d): " + ("survives, e_max %.3f, a %.4f-%.4f" % (d["e_max"], d["a_min"], d["a_max"]) if d["t_lost"] is None else f"lost at {d['t_lost']:.0f} yr ({d['why']})"))
    print(f"written {out_fn}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
