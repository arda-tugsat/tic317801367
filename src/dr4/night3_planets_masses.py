"""EXPLORATORY (2026-12-05, 00:36, own finding while preparing the sixth referee round; NOT pre-registered).

The integrations of one fixed configuration take their masses from night2_precession.system_elements(): m1 = 1.25,
m2 = 0.1065 (first DR4 solution), m3 = 0.2714 (frozen report). The adopted masses (results/dr4_night3_masses.json, Table 1 of
the paper) are 0.102 and 0.263 Msun. This script repeats those integrations with system_elements() patched to the adopted
medians and changes nothing else (same seeds, grids, durations and loss rule), so that the paper can say what the difference
does. The reviewed result files are not written: every output goes to a new file.

DESIGN AND RULE FOR THE TEXT: working log, section of the same time ("own finding while preparing the sixth round"), written
before the first run. Expected: secular rates lower by 2.3 %, the same test planets survive except possibly the one next to
an edge.

RESULT (log, 01:32): rates lower by 2.26 %; one inner test planet (0.052 au) is lost instead of surviving, one around the pair
(0.64 au) survives instead of being lost, which joins the unbroken run to 0.70 au. By the rule written before the runs the
integrations with the adopted masses became the ones in the paper, and system_elements() was changed (see its docstring). The
outputs of this script from before the change are dr4_night3_masscheck_rates.json (rewritten since by the mode rates),
dr4_night3_masscheck_macros_adoptedmass.json, dr4_night3_planets_adoptedmass.json and dr4_night3_planets_inner_adoptedmass.json.

Usage: night3_planets_masses.py rates | inner [T_END_yr] | outer [T_END_yr] | derived [final]
Output: results/dr4_night3_masscheck_rates.json, results/dr4_night3_planets_inner_adoptedmass.json,
        results/dr4_night3_planets_adoptedmass.json, results/dr4_night3_masscheck_macros.json (mode derived: the other scripts
        that call system_elements(), and then paper/make_tables_v4.py, run on a shadow copy; no reviewed file is written)
"""
import hashlib, json, os, shutil, sys, time

import numpy as np

MODE = sys.argv[1] if len(sys.argv) > 1 else "rates"; FINAL = len(sys.argv) > 2 and sys.argv[2] == "final"
ARG = float(sys.argv[2]) if len(sys.argv) > 2 and not FINAL else None
sys.argv = sys.argv[:1]                                  # the imported scripts read T_END from argv at import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N

PROJ, YEAR = N.PROJ, 365.25
MAS = json.load(open(f"{PROJ}/results/dr4_night3_masses.json"))
M_AB, M_B, M_F = float(MAS["M_Ab"][2]), float(MAS["branches"]["corr"]["M_B_dark"][2]), 1.25
assert abs(MAS["inputs"]["M_star"][0] - M_F) < 1e-3
# the masses of the first solution, from the two files that system_elements() read until 2026-12-05 01:3x
M_AB1 = float(json.load(open(f"{PROJ}/results/dr4_night2_rv.json"))["mass_b_Msun"]["adopted_1.25"]["q"][2])
M_B1 = float(json.load(open(f"{N.LIVE}/report/report.json"))["B"]["companion_mass"]["Mc_q"][2])
_orig = N.system_elements
_cur = _orig(); IS_ADOPTED = abs(_cur["m2"] - M_AB) < 1e-9 and abs(_cur["m3"] - M_B) < 1e-9
assert IS_ADOPTED or (abs(_cur["m2"] - M_AB1) < 1e-9 and abs(_cur["m3"] - M_B1) < 1e-9), "system_elements() returns neither set of masses"
# The modes inner, outer and derived patch in the set that system_elements() does NOT return and compare with the standard files.
# Run on 2026-12-05 00:37-01:29, before the change, they patched in the adopted masses (outputs *_adoptedmass.json, which then became
# the standard files). Run now, they patch in the masses of the first solution (outputs *_firstmass.json) and should give back the
# kept files <name>_v1_first_solution_masses.json.
LAB = "firstmass" if IS_ADOPTED else "adoptedmass"


def with_masses(m_ab, m_b):
    el = dict(_orig()); el["m1"], el["m2"], el["m3"] = M_F, m_ab, m_b
    return el


OLD = with_masses(M_AB1, M_B1)


def adopted():
    return with_masses(M_AB, M_B)


def other():
    return with_masses(M_AB1, M_B1) if IS_ADOPTED else adopted()


def sha(fn):
    return hashlib.sha256(open(fn, "rb").read()).hexdigest()


def rates():
    import rebound
    new = adopted(); out = dict(masses_old=[OLD["m1"], OLD["m2"], OLD["m3"]], masses_adopted=[new["m1"], new["m2"], new["m3"]], secular=[], nbody=[], kozai={})
    for i_in in (87.65, 92.35):
        for d in (5.0, 9.8, 20.0, 60.0, 170.0, 350.2):
            a, ra = N.secular_dcosi(d, i_in, OLD); b, rb = N.secular_dcosi(d, i_in, new)
            out["secular"].append(dict(i_in=i_in, dOmega=d, dcosi_old=float(a), dcosi_adopted=float(b), ratio=float(b / a), rate_ratio=float(rb / ra)))
    for d in (9.8, 20.0, 350.2):
        a = N.nbody_dcosi(d, 87.65, OLD)[0]; b = N.nbody_dcosi(d, 87.65, new)[0]
        out["nbody"].append(dict(i_in=87.65, dOmega=d, dcosi_old=a, dcosi_adopted=b, ratio=b / a))
    # block D of night2_advisor_checks.py, for both sets of masses
    e_contact = 1 - (1.35 + 0.145) * 0.00465047 / 0.1112
    for lab, base in (("old", OLD), ("adopted", new)):
        ci, co, si, so = np.cos(np.radians(87.65)), np.cos(np.radians(base["i_out"])), np.sin(np.radians(87.65)), np.sin(np.radians(base["i_out"]))
        out["kozai"][lab] = {}
        for imut in (45.0, 85.0, 100.0):
            dOm = float(np.degrees(np.arccos(np.clip((np.cos(np.radians(imut)) - ci * co) / (si * so), -1, 1))))
            sim = rebound.Simulation(); sim.G = 4 * np.pi ** 2; sim.integrator = "ias15"
            sim.add(m=base["m1"]); sim.add(m=base["m2"], P=N.P_B / YEAR, e=0.0, inc=np.radians(87.65), Omega=np.radians(dOm), omega=0.0, M=0.3)
            sim.add(m=base["m3"], P=base["P_out"] / YEAR, e=base["e_out"], inc=np.radians(base["i_out"]), Omega=0.0, omega=np.radians(base["w_out"]), M=base["M0"])
            sim.move_to_com(); emax, t_hit, tt, t_max = 0.0, None, 0.0, 0.0
            while tt < 1200.0:
                tt += 1.0; sim.integrate(tt); p = sim.particles
                r = np.array([p[1].x - p[0].x, p[1].y - p[0].y, p[1].z - p[0].z]); v = np.array([p[1].vx - p[0].vx, p[1].vy - p[0].vy, p[1].vz - p[0].vz])
                mu = sim.G * (p[0].m + p[1].m); h = np.cross(r, v); ee = float(np.linalg.norm(np.cross(v, h) / mu - r / np.linalg.norm(r)))
                if ee > emax:
                    emax, t_max = ee, tt
                if ee > e_contact and t_hit is None:
                    t_hit = tt
            out["kozai"][lab][f"{imut:.0f}"] = dict(e_max_1200yr=emax, t_of_e_max_yr=t_max, t_contact_yr=t_hit)
            print(f"large tilt, masses {lab}, i_mut {imut:.0f}: e_max {emax:.4f} at {t_max:.0f} yr, contact after {t_hit} yr", flush=True)
    stored = json.load(open(f"{PROJ}/results/dr4_night2_advisor_checks.json"))["D_kozai"]["runs"]
    lab_ = "adopted" if IS_ADOPTED else "old"; out["stored_file_made_with"] = lab_      # the stored file belongs to the masses that system_elements() returns
    out["kozai_reproduces_stored"] = {k: (abs(out["kozai"][lab_][k]["e_max_1200yr"] - stored[k]["e_max_1200yr"]) < 1e-6 and out["kozai"][lab_][k]["t_contact_yr"] == stored[k]["t_contact_yr"]) for k in ("45", "85", "100")}
    for r in out["secular"][:3] + out["nbody"]:
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"block D with the {lab_} masses reproduces the stored file:", out["kozai_reproduces_stored"])
    json.dump(out, open(f"{PROJ}/results/dr4_night3_masscheck_rates.json", "w"), indent=1, default=float)
    print("written results/dr4_night3_masscheck_rates.json")


def rerun(which, t_end):
    name, ref_fn, out_name = {"inner": ("night3_planets_inner", "dr4_night3_planets_inner.json", f"dr4_night3_planets_inner_{LAB}.json"),
                              "outer": ("night2_planets", "dr4_night2_planets.json", f"dr4_night3_planets_{LAB}.json")}[which]
    ref = f"{PROJ}/results/{ref_fn}"; h0 = sha(ref); work = f"{PROJ}/results/_masscheck_{which}"
    os.makedirs(f"{work}/results", exist_ok=True); os.makedirs(f"{work}/figures/dr4", exist_ok=True)
    N.system_elements = other
    mod = __import__(name); mod.PROJ = work; mod.T_END = float(t_end); assert mod.PROJ != N.PROJ
    t0 = time.time(); mod.main()
    new = json.load(open(f"{work}/results/{ref_fn}")); old = json.load(open(ref)); assert sha(ref) == h0, "the reviewed file changed"
    key = "hash"; o = {d[key]: d for d in old["particles"]}; n = {d[key]: d for d in new["particles"]}; assert set(o) == set(n)
    T = min(float(t_end), old.get("T_END_yr", t_end))      # compare outcomes up to the shorter of the two runs
    lost = lambda d: d["t_lost"] is not None and d["t_lost"] <= T
    diff = [dict(hash=k, zone=o[k].get("zone", "inner"), a0=o[k]["a0"], old_t_lost=o[k]["t_lost"], new_t_lost=n[k]["t_lost"], old_e_max=o[k]["e_max"], new_e_max=n[k]["e_max"]) for k in o if lost(o[k]) != lost(n[k])]
    _o = other(); new["masscheck"] = dict(masses_of_this_run=[_o["m1"], _o["m2"], _o["m3"]], masses_of_the_file_compared=[_cur["m1"], _cur["m2"], _cur["m3"]], compared_up_to_yr=T, n_particles=len(o),
                            n_outcome_differs=len(diff), outcome_differs=diff, reviewed_file=ref_fn, reviewed_sha256=h0, seconds=time.time() - t0)
    json.dump(new, open(f"{PROJ}/results/{out_name}", "w"), indent=1, default=float); shutil.rmtree(work, ignore_errors=True)
    print(f"{which}: {len(o)} test planets compared up to {T:.0f} yr; outcome differs for {len(diff)}: " + json.dumps(diff))
    if "summary" in new and which == "outer":
        for z in "ABC":
            print(f"  zone {z}: widest run old {old['summary'][z]['widest_stable_run']} new {new['summary'][z]['widest_stable_run']}; survivors old {old['summary'][z]['n_survive']} new {new['summary'][z]['n_survive']}")
    if which == "inner":
        print(f"  survivors old {old['summary']['survivors_a']} new {new['summary']['survivors_a']}; e_max old {np.round(old['summary']['e_max_survivors'], 3).tolist()} new {np.round(new['summary']['e_max_survivors'], 3).tolist()}")
    print(f"written results/{out_name}, {time.time() - t0:.0f} s")


def derived(final):
    """The other scripts that call system_elements(), then the tables script, on a shadow copy (see the module text)."""
    import builtins, io, runpy, contextlib
    root = os.path.normcase(os.path.abspath(PROJ)); SH = f"{PROJ}/results/_masscheck_derived"; shn = os.path.normcase(os.path.abspath(SH)); real_open = builtins.open
    written, read_shadow = set(), set()

    def smap(p):
        ap = os.path.normcase(os.path.abspath(p))
        return os.path.join(SH, os.path.relpath(ap, root)) if ap.startswith(root + os.sep) and not ap.startswith(shn) else None

    def sopen(file, mode="r", *a, **k):
        if isinstance(file, (str, os.PathLike)):
            m = smap(os.fspath(file))
            if m is not None:
                if any(c in mode for c in "wax+"):
                    os.makedirs(os.path.dirname(m), exist_ok=True); written.add(os.path.relpath(m, SH).replace(os.sep, "/")); return real_open(m, mode, *a, **k)
                if os.path.exists(m):
                    read_shadow.add(os.path.relpath(m, SH).replace(os.sep, "/")); return real_open(m, mode, *a, **k)
        return real_open(file, mode, *a, **k)

    def tree():      # size and time of every file of the project outside the shadow, to show that nothing was written
        o = {}
        for d, _, fs in os.walk(PROJ):
            if os.path.normcase(os.path.abspath(d)).startswith(shn) or "_masscheck_" in d:
                continue
            for f in fs:
                if f.endswith((".json", ".tex", ".txt", ".py", ".npz", ".png", ".pdf", ".md")):
                    p = os.path.join(d, f); st = os.stat(p); o[p] = (st.st_size, st.st_mtime_ns)
        return o
    before = tree(); N.system_elements = other; builtins.open = sopen; io.open = sopen; t0 = time.time(); ran = {}
    src = os.path.dirname(os.path.abspath(__file__))
    try:
        if not final:
            for name in ("night2_advisor_checks", "night2_mimics", "night2_ecc_mimic", "night3_ecc", "night2_drift_probability", "night3_duration"):
                t1 = time.time(); buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    runpy.run_path(f"{src}/{name}.py", run_name="__main__")
                ran[name] = time.time() - t1; print(f"{name}: {ran[name]:.0f} s", flush=True)
        else:
            for a, b in ((f"dr4_night3_planets_{LAB}.json", "dr4_night2_planets.json"), (f"dr4_night3_planets_inner_{LAB}.json", "dr4_night3_planets_inner.json")):
                d = json.load(real_open(f"{PROJ}/results/{a}")); assert d.get("complete", True) and d["masscheck"]["compared_up_to_yr"] in (3000.0, 20000.0), a
                json.dump(d, real_open(f"{SH}/results/{b}", "w"), indent=1, default=float)
        buf = io.StringIO(); err = None
        try:
            with contextlib.redirect_stdout(buf):
                runpy.run_path(f"{PROJ}/paper/make_tables_v4.py", run_name="__main__")
        except BaseException as e:      # an assert of the tables script that fails with the other masses is a result, not a crash
            err = repr(e)[:600]
    finally:
        builtins.open = real_open; io.open = real_open; N.system_elements = _orig
    after = tree(); touched = sorted(p for p in after if before.get(p) != after[p] and "night3_masscheck" not in p)
    assert not touched, ("files of the project were written", touched[:5])
    rd_ = lambda fn: dict(l.split(" = ", 1) for l in open(fn, encoding="utf-8").read().split("\n") if " = " in l)
    _o = other(); old = rd_(f"{PROJ}/paper/v4/numbers_listing.txt"); out = dict(final=bool(final), masses_patched_in=[_o["m1"], _o["m2"], _o["m3"]], masses_of_the_standard_files=[_cur["m1"], _cur["m2"], _cur["m3"]], scripts_seconds=ran,
                                                                files_written_to_shadow=sorted(written), shadow_files_read=sorted(read_shadow), tables_script_error=err)
    if err is None:
        new = rd_(f"{SH}/paper/v4/numbers_listing.txt"); ch = {k: [old[k], new[k]] for k in old if k in new and old[k] != new[k]}
        out.update(n_macros=len(old), n_changed=len(ch), changed=ch, only_old=sorted(set(old) - set(new)), only_new=sorted(set(new) - set(old)))
        print(f"macros {len(old)}; changed with the other set of masses ({LAB}): {len(ch)}")
        for k, (a, b) in sorted(ch.items()):
            print(f"   {k}: {a} -> {b}")
    else:
        print("the tables script stopped:", err)
    fn = f"{PROJ}/results/dr4_night3_masscheck_macros_{LAB}" + ("_final" if final else "") + ".json"
    json.dump(out, open(fn, "w"), indent=1, default=float); print(f"shadow files read by later steps: {sorted(read_shadow)}"); print(f"written {fn}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    print(f"masses of the first solution: {M_F}, {M_AB1:.5f}, {M_B1:.5f}; adopted: {M_F}, {M_AB:.5f}, {M_B:.5f}; system_elements() returns the {'adopted' if IS_ADOPTED else 'first'} ones", flush=True)
    if MODE == "rates":
        rates()
    elif MODE == "derived":
        derived(FINAL)
    else:
        rerun(MODE, ARG if ARG is not None else (3000.0 if MODE == "inner" else 20000.0))
