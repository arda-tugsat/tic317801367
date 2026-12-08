"""EXPLORATORY (2026-12-05, after the seventh referee round; NOT pre-registered): do the printed class probabilities of Ab
depend on how the model radii are interpolated in mass?

night2_synthesis.py interpolates the BHAC15 radii linearly in the mass between the tabulated masses (lines 75, 159, 191).
Science referee 7 used his own implementation, linear in log mass, and got 95.782 % where the converged runs of
night3_class_mc.py give 95.804 +- 0.004 %. Neither choice is the right one. This script repeats the converged runs with
the interpolation linear in log mass and sets the two side by side.

Like night3_class_mc.py it does not reimplement the model: it reads the text of night2_synthesis.py, applies replacements
that must each match exactly once, and executes the result. night2_synthesis.py is not changed.

usage (design and rules for print: research/08_DR4_NIGHT2_LOG.md, entry of 2026-12-05 06:12, written before the first run):
  night3_class_mc_interp.py control               (a) interpolation replacements OFF, seed 5, original sizes: must equal the
                                                  stored results/dr4_night2_synthesis_prior_corr.json in every leaf;
                                                  (b) the two interpolations agree at tabulated masses and differ between them
  night3_class_mc_interp.py one <seed> <N> <log|lin> [flags ...]
  night3_class_mc_interp.py batch <workers>       N = 2 000 000, seeds 21-24, the three flag sets with prior_corr, log interpolation
  night3_class_mc_interp.py collect               -> results/dr4_night3_class_mc_loginterp.json
"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import night3_class_mc as C  # noqa: E402  (tag_of, leaves, resummarise, setp; the converged runs with the adopted interpolation)

SRC = C.SRC
OUTD = os.path.join(PROJ, "results", "class_mc_loginterp")
FLAGSETS = [("prior_corr",), ("radius_sys", "prior_corr"), ("radius_shift", "prior_corr")]
NBIG = 2_000_000
SEEDS = (21, 22, 23, 24)
ADOPTED_ROW = "K=outer_fixed/gaia_pipeline | R=corr (741 pc) | gauss"
# the three places where night2_synthesis.py interpolates a BHAC15 radius in mass (linear in mass -> linear in log mass)
INTERP = [("    Rg = np.array([np.interp(mgrid, t[:, 0], t[:, 4]) for t in (S.bhac15(\"BHAC15_iso.2mass\", a) for a in ages)])\n",
           "    Rg = np.array([np.interp(np.log(mgrid), np.log(t[:, 0]), t[:, 4]) for t in (S.bhac15(\"BHAC15_iso.2mass\", a) for a in ages)])\n"),
          ("                            Rm[k] = np.interp(m[k], iso[a][:, 0], iso[a][:, 4])\n",
           "                            Rm[k] = np.interp(np.log(m[k]), np.log(iso[a][:, 0]), iso[a][:, 4])\n"),
          ("            Rm = 1.03 * np.interp(mg, iso[a][:, 0], iso[a][:, 4]); sig = np.hypot(sR, 0.05 * Rm)\n",
           "            Rm = 1.03 * np.interp(np.log(mg), np.log(iso[a][:, 0]), iso[a][:, 4]); sig = np.hypot(sR, 0.05 * Rm)\n")]


def out_path(flags, seed, N, interp):
    return os.path.join(OUTD, f"dr4_night3_synthesis{C.tag_of(flags)}_{interp}_seed{seed}_N{N if N else 'orig'}.json")


def run_one(seed, N, interp, flags):
    assert interp in ("log", "lin")
    os.makedirs(OUTD, exist_ok=True)
    s = open(SRC, encoding="utf-8").read(); op = out_path(flags, seed, N, interp).replace("\\", "/")
    rep = [("    rng = np.random.default_rng(5)\n", f"    rng = np.random.default_rng({seed})\n"),
           ('    json.dump(out, open(f"{PROJ}/results/dr4_night2_synthesis{OUT_TAG}.json", "w"), indent=1, default=float)\n',
            f'    out["mc"] = dict(seed={seed}, N_main=N, N_age={N if N else 120000}, interpolation="{interp}"); json.dump(out, open(r"{op}", "w"), indent=1, default=float)\n')]
    if N:
        rep += [("def age_sensitivity(Ks, Rs, rng, N=120000):\n", f"def age_sensitivity(Ks, Rs, rng, N={N}):\n"), ("    N = 60000\n", f"    N = {N}\n")]
    if interp == "log":
        rep += INTERP
    for old, new in rep:
        assert s.count(old) == 1, (s.count(old), old)
        s = s.replace(old, new)
    sys.argv = [SRC, *flags]
    exec(compile(s, SRC, "exec"), {"__name__": "__main__", "__file__": SRC})
    print("written", op)


def control():
    bad = 0
    # (a) the wrapper of this script with the interpolation replacements off reproduces the stored file
    flags = ("prior_corr",)
    run_one(5, 0, "lin", flags)
    a = json.load(open(os.path.join(PROJ, "results", "dr4_night2_synthesis_prior_corr.json"))); b = json.load(open(out_path(flags, 5, 0, "lin")))
    b.pop("mc"); la, lb = dict(C.leaves(a)), dict(C.leaves(b))
    diff = [p for p in la if la[p] != lb.get(p)] + [p for p in lb if p not in la]
    print(f"control (a): {len(la)} leaves of the stored file, {len(lb)} of the rerun, {len(diff)} differ")
    bad += len(diff)
    # (b) the two interpolations of one isochrone: equal at the tabulated masses, different between them
    import night2_system as S  # the module that night2_synthesis.py imports as S
    t = S.bhac15("BHAC15_iso.2mass", 0.3); mt = t[:, 0]; ok = (mt >= 0.02) & (mt <= 0.2); mt = mt[ok]
    lin = lambda m: np.interp(m, t[:, 0], t[:, 4]); log = lambda m: np.interp(np.log(m), np.log(t[:, 0]), t[:, 4])
    at = float(np.abs(lin(mt) - log(mt)).max()); mid = np.sqrt(mt[:-1] * mt[1:]); between = np.abs(lin(mid) - log(mid)) / lin(mid)
    print(f"control (b): 0.3 Gyr, {len(mt)} tabulated masses {mt.min():.3f}-{mt.max():.3f}: largest difference at a tabulated mass {at:.2e} Rsun; "
          f"between them the radii differ by up to {100 * between.max():.3f} % (median {100 * np.median(between):.3f} %)")
    bad += (at > 1e-12) + (between.max() <= 0)
    print("controls:", "PASSED" if not bad else "FAILED")
    return bad


def batch(workers):
    os.makedirs(os.path.join(OUTD, "logs"), exist_ok=True); t0 = time.time()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    js = [(s, NBIG, f) for f in FLAGSETS for s in SEEDS]

    def go(j):
        seed, N, flags = j
        if os.path.exists(out_path(flags, seed, N, "log")):
            return j, 0, 0.0
        t = time.time(); log = os.path.join(OUTD, "logs", os.path.basename(out_path(flags, seed, N, "log")).replace(".json", ".txt"))
        with open(log, "w", encoding="utf-8") as fh:
            rc = subprocess.call([sys.executable, "-I", "-B", "-W", "ignore", os.path.abspath(__file__), "one", str(seed), str(N), "log", *flags], stdout=fh, stderr=subprocess.STDOUT, env=env)
        return j, rc, time.time() - t

    nbad = 0
    with ThreadPoolExecutor(workers) as ex:
        for k, (j, rc, dt) in enumerate(ex.map(go, js)):
            nbad += rc != 0
            print(f"[{k + 1}/{len(js)}] seed {j[0]} N {j[1]} {C.tag_of(j[2])}: rc {rc}, {dt:.0f} s, total {time.time() - t0:.0f} s", flush=True)
    print("jobs:", len(js), "| failed:", nbad)
    return nbad


def stats(runs, get):
    v = np.array([get(r) for r in runs], dtype=float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def block(runs):
    """per age prior: the limits over the 36 rows (mean -+ 3 se of each row) and the adopted row"""
    st = {}
    for kind in runs[0]["age_sensitivity"]:
        keys = list(runs[0]["age_sensitivity"][kind]["rows"])
        ms = {k: {c: stats(runs, lambda r, k=k, c=c: r["age_sensitivity"][kind]["rows"][k][c]) for c in ("star", "planet", "brown dwarf")} for k in keys}
        kmin = min(keys, key=lambda k: ms[k]["star"][0])
        st[kind] = dict(n_rows=len(keys), star_min=ms[kmin]["star"][0], star_min_se=ms[kmin]["star"][1], star_min_row=kmin,
                        star_min_minus_3se=min(ms[k]["star"][0] - 3 * ms[k]["star"][1] for k in keys),
                        planet_max_plus_3se=max(ms[k]["planet"][0] + 3 * ms[k]["planet"][1] for k in keys),
                        bd_max_plus_3se=max(ms[k]["brown dwarf"][0] + 3 * ms[k]["brown dwarf"][1] for k in keys),
                        largest_se={c: max(ms[k][c][1] for k in keys) for c in ("star", "planet", "brown dwarf")},
                        adopted={c: dict(mean=ms[ADOPTED_ROW][c][0], se=ms[ADOPTED_ROW][c][1]) for c in ("star", "planet", "brown dwarf")})
    return st


def collect():
    summ = dict(note="class probabilities of Ab with the BHAC15 radii interpolated linearly in log mass (variant) and linearly in mass (adopted, "
                     "night3_class_mc.py), each as means over independent seeds with standard errors sd / sqrt(S); see night3_class_mc_interp.py",
                N=NBIG, seeds_variant=list(SEEDS), sets={})
    for flags in FLAGSETS:
        tag = C.tag_of(flags)
        runs = [json.load(open(out_path(flags, s, NBIG, "log"))) for s in SEEDS]
        for r in runs:
            assert r["mc"]["N_main"] == NBIG and r["mc"]["N_age"] == NBIG and r["mc"]["interpolation"] == "log" and sorted(r["flags"]) == sorted(flags)
        base = [json.load(open(C.out_path(flags, s, C.NBIG))) for s in C.SEEDS_BIG[True]]
        for r in base:
            assert r["mc"]["N_main"] == C.NBIG and sorted(r["flags"]) == sorted(flags) and "interpolation" not in r["mc"]
        key0 = ADOPTED_ROW
        ent = dict(log_mass=block(runs), mass=block(base), seeds_log_mass=list(SEEDS), seeds_mass=list(C.SEEDS_BIG[True]))
        for name, rr in (("log_mass", runs), ("mass", base)):
            ent[name + "_mass_K_and_radius_adopted"] = [stats(rr, lambda r, i=i: r["mass"][key0][i]) for i in range(5)]          # quantiles 2.5, 16, 50, 84, 97.5 %
            ent[name + "_mass_from_radius_alone"] = [stats(rr, lambda r, i=i: r["mass_from_radius_alone"]["corr (741 pc)"][i]) for i in range(5)]
        summ["sets"][tag] = ent
        for kind in ent["mass"]:
            a, b = ent["mass"][kind], ent["log_mass"][kind]
            print(f"{tag:26s} {kind:12s} star min - 3 se: mass {100 * a['star_min_minus_3se']:.4f} | log mass {100 * b['star_min_minus_3se']:.4f} %   "
                  f"planet max + 3 se: {100 * a['planet_max_plus_3se']:.4f} | {100 * b['planet_max_plus_3se']:.4f}   bd max + 3 se: {100 * a['bd_max_plus_3se']:.4f} | {100 * b['bd_max_plus_3se']:.4f}"
                  f"   (star min {100 * a['star_min']:.4f} +- {100 * a['star_min_se']:.4f} | {100 * b['star_min']:.4f} +- {100 * b['star_min_se']:.4f})")
        print(f"{tag:26s} mass from K and radius (median): mass {ent['mass_mass_K_and_radius_adopted'][2][0]:.4f} | log mass {ent['log_mass_mass_K_and_radius_adopted'][2][0]:.4f};  "
              f"from the radius alone: {ent['mass_mass_from_radius_alone'][2][0]:.4f} | {ent['log_mass_mass_from_radius_alone'][2][0]:.4f}")
    json.dump(summ, open(os.path.join(PROJ, "results", "dr4_night3_class_mc_loginterp.json"), "w"), indent=1)
    print("written results/dr4_night3_class_mc_loginterp.json")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "one":
        run_one(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], tuple(sys.argv[5:]))
    elif mode == "control":
        sys.exit(1 if control() else 0)
    elif mode == "batch":
        sys.exit(1 if batch(int(sys.argv[2])) else 0)
    elif mode == "collect":
        collect()
    else:
        raise SystemExit(__doc__)
