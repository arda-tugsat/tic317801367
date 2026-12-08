"""EXPLORATORY (2026-12-04, after the referees' reports on paper v4; NOT pre-registered).

The long-term eclipse history, as night2_cycle.py, with two changes asked for by the referees:
  1. the present drift of the impact parameter is READ from results/dr4_night2_tdv_uniform.json (the two calibrated joint
     fits that the paper reports), not typed in. night2_cycle.py used three typed-in slopes, one of them from the reduction
     that the paper lists as faulty.
  2. the masses are the adopted ones (Ab 0.102 +- 0.019, B 0.264 +- 0.013 Msun), not the values of an earlier fit.
Cases:  "joint_harm"  modulation fitted together with the transit
        "joint_pre"   modulation subtracted first
        "nodrift"     no drift at present, with the error of the better reduction
Output: results/dr4_night3_cycle.json   (night2 output is kept as results/dr4_night2_cycle.json)
"""
import json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_cycle as C
import night2_precession as N

PROJ = N.PROJ


def main(n_draw=40, seed=4):
    rng = np.random.default_rng(seed)
    base = N.system_elements()
    tu = json.load(open(f"{PROJ}/results/dr4_night2_tdv_uniform.json"))["modes"]
    cases = {"joint_harm": tuple(tu["harm"]["bdot_calibrated"]), "joint_pre": tuple(tu["pre"]["bdot_calibrated"]), "nodrift": (0.0, tu["harm"]["bdot_calibrated"][1])}
    out = dict(T_NOW=C.T_NOW, n_draw=n_draw, drift_per_yr=cases, masses=dict(m1=[1.25, 0.08], m2=[0.102, 0.019], m3=[0.264, 0.013]), cases={})
    t0 = time.time()
    for cname, (mu, sd) in cases.items():
        res = {}; n_try = {}
        for i_in in (87.65, 92.35):
            for fam in ("prograde", "retrograde"):
                rows = []; tried = 0
                for _ in range(n_draw):
                    tried += 1
                    el = dict(base)
                    el["i_out"] = float(rng.normal(base["i_out"], 1.3)); el["m3"] = float(rng.normal(0.264, 0.013))
                    el["m2"] = float(np.clip(rng.normal(0.102, 0.019), 0.05, 0.2)); el["m1"] = float(rng.normal(1.25, 0.08))
                    el["P_out"] = float(rng.normal(base["P_out"], 3.8))
                    aR = float(rng.normal(18.85, 0.6))
                    b0 = float(rng.normal(0.757, 0.03))
                    inc = np.degrees(np.arccos(b0 / aR)); ii = inc if i_in < 90 else 180.0 - inc
                    d = C.solve_dOm(float(rng.normal(mu, sd)), ii, el, aR, fam)
                    if d is None:
                        continue
                    r = C.one(d, ii, el, aR)
                    if r is None:
                        continue
                    n1 = np.array([np.sin(np.radians(ii)) * np.sin(np.radians(d)), -np.sin(np.radians(ii)) * np.cos(np.radians(d)), np.cos(np.radians(ii))])
                    n2 = np.array([0.0, -np.sin(np.radians(el["i_out"])), np.cos(np.radians(el["i_out"]))])
                    r.update(dOmega=float(d), i_mut=float(np.degrees(np.arccos(np.clip(n1 @ n2, -1, 1)))), i_in=float(ii), i_out=el["i_out"])
                    rows.append(r)
                key = f"i_in={i_in:.2f}/{fam}"
                res[key] = rows; n_try[key] = tried
                if rows:
                    q = lambda k: [round(float(x), 3) for x in np.nanpercentile([r[k] for r in rows], [16, 50, 84])]
                    print(f"[{cname}] {key}: n={len(rows)}/{tried}  i_mut {q('i_mut')}  season {q('season_start')} -> {q('season_end')}  nodal period {q('nodal_period_yr')} yr  "
                          f"eclipsing {q('frac_eclipsing')}  e_in max {q('e_in_max')}  b(2030) {q('b_2030')}  [{time.time() - t0:.0f}s]", flush=True)
        out["cases"][cname] = res; out.setdefault("n_tried", {})[cname] = n_try
        json.dump(out, open(f"{PROJ}/results/dr4_night3_cycle.json", "w"), indent=1, default=float)
    print("written")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
