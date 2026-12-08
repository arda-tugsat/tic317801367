"""EXPLORATORY (2026-12-05, 02:39, after the sixth referee round; NOT pre-registered): survival of the test planets as a share
over starting positions.

The science referee of the sixth round integrated my starting conditions with other sets of co-integrated test particles and got
other outcomes next to every edge, with the same masses (IAS15 takes its step from all particles, so the rounding differs): the
outcome of one starting position near an edge is a chaotic draw. This script repeats the two integrations of the paper as they
are (night2_planets.py: 133 test planets, 20 000 yr; night3_planets_inner.py: 21 test planets, 3000 yr; adopted masses) with other
seeds for the starting positions, one process per seed, and counts the survivors per radius.

DESIGN AND RULE FOR THE TEXT: working log, entry of the same time, written before the first run. Seeds: outer 101-107, inner
201-207; with the installed runs (seeds 12 and 13) eight starting positions per radius. A zone of survival is the range of radii
on which all eight survive; no single loss time is printed.

Usage: night3_planets_phases.py run outer|inner <seed> [T_END_yr]   |   night3_planets_phases.py collect
Output: results/phases/dr4_night3_planets_<zone>_seed<seed>.json, results/dr4_night3_planets_phases.json
"""
import json, os, shutil, sys, time

import numpy as np

ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]            # the imported scripts read T_END from argv at import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N

PROJ = N.PROJ; OUT = f"{PROJ}/results/phases"
CFG = {"outer": ("night2_planets", "dr4_night2_planets.json", 20000.0, 12, tuple(range(101, 108))),
       "inner": ("night3_planets_inner", "dr4_night3_planets_inner.json", 3000.0, 13, tuple(range(201, 208)))}


def run(which, seed, t_end):
    name, fn, t_def, seed0, seeds = CFG[which]; t_end = t_def if t_end is None else t_end; assert seed != seed0
    work = f"{OUT}/_work_{which}_{seed}"; os.makedirs(f"{work}/results", exist_ok=True); os.makedirs(f"{work}/figures/dr4", exist_ok=True)
    orig = np.random.default_rng; np.random.default_rng = lambda *a, **k: orig(seed)        # the scripts call default_rng(12) and (13)
    mod = __import__(name); mod.PROJ = work; mod.T_END = float(t_end); t0 = time.time(); mod.main(); np.random.default_rng = orig
    d = json.load(open(f"{work}/results/{fn}")); el = N.system_elements()
    d["phase_run"] = dict(seed=seed, T_END_yr=float(t_end), masses=[el["m1"], el["m2"], el["m3"]], seconds=time.time() - t0, script=name + ".py")
    out = f"{OUT}/dr4_night3_planets_{which}_seed{seed}" + ("" if t_end == t_def else f"_T{t_end:.0f}") + ".json"
    json.dump(d, open(out, "w"), indent=1, default=float); shutil.rmtree(work, ignore_errors=True); print(f"written {out}, {time.time() - t0:.0f} s")


def collect():
    el = N.system_elements(); res = dict(masses=[el["m1"], el["m2"], el["m3"]], zones={}, runs={})
    for which, (name, fn, t_def, seed0, seeds) in CFG.items():
        files = [(seed0, f"{PROJ}/results/{fn}")] + [(s, f"{OUT}/dr4_night3_planets_{which}_seed{s}.json") for s in seeds]
        runs = [(s, json.load(open(f))) for s, f in files if os.path.exists(f)]; res["runs"][which] = [s for s, _ in runs]
        assert all(abs(r["T_END_yr"] - t_def) < 1e-6 and r.get("complete", True) for _, r in runs), which
        m0 = runs[0][1].get("masscheck", {}).get("masses_adopted"); assert m0 is not None and abs(m0[1] - el["m2"]) < 1e-12 and abs(m0[2] - el["m3"]) < 1e-12, "the installed run is not the one with the adopted masses"
        assert all(abs(r["phase_run"]["masses"][1] - el["m2"]) < 1e-12 for _, r in runs[1:])
        tab = {}
        for s, r in runs:
            for p in r["particles"]:
                tab.setdefault((p.get("zone", "S"), round(p["a0"], 4)), []).append((s, p["t_lost"], p["e_max"]))
        for z in sorted({k[0] for k in tab}):
            rows = [dict(a0=a, n=len(v), n_survive=sum(t is None for _, t, _ in v), t_lost=[t for _, t, _ in v], e_max_survivors=[e for _, t, e in v if t is None]) for (zz, a), v in sorted(tab.items()) if zz == z]
            assert len({r_["n"] for r_ in rows}) == 1
            full = [r_["a0"] for r_ in rows if r_["n_survive"] == r_["n"]]; mixed = [(r_["a0"], r_["n_survive"]) for r_ in rows if 0 < r_["n_survive"] < r_["n"]]
            res["zones"][z] = dict(script=name + ".py", T_END_yr=t_def, n_phases=rows[0]["n"], rows=rows, all_survive=full, mixed=mixed, all_lost=[r_["a0"] for r_ in rows if r_["n_survive"] == 0])
            print(f"zone {z} ({name}, {rows[0]['n']} starting positions, {t_def:.0f} yr): all survive at {full}; mixed {mixed}")
            print("     " + " ".join(f"{r_['a0']:g}:{r_['n_survive']}" for r_ in rows))
    res["complete"] = all(len(res["runs"][w]) == 1 + len(CFG[w][4]) for w in CFG)
    json.dump(res, open(f"{PROJ}/results/dr4_night3_planets_phases.json", "w"), indent=1, default=float); print("complete:", res["complete"], "| written results/dr4_night3_planets_phases.json")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if ARGS and ARGS[0] == "run":
        run(ARGS[1], int(ARGS[2]), float(ARGS[3]) if len(ARGS) > 3 else None)
    else:
        collect()
