"""EXPLORATORY (2026-12-05, seventh referee round; NOT pre-registered): Monte Carlo error of the class probabilities of Ab.

The class probabilities of the 11.62-d companion (night2_synthesis.py) are Monte Carlo means from ONE seed (5) with 60 000
and 120 000 draws. Science referee 7 found that the printed "at least 95.8 %" is not reached in 4 of 7 seeds. This script
measures the Monte Carlo error and produces converged values.

It does not reimplement the model. It reads the text of night2_synthesis.py, replaces the seed, the two sample sizes and
the output path (each string must occur exactly once), and executes the result. night2_synthesis.py is not changed.

usage (design and rules for print: research/08_DR4_NIGHT2_LOG.md, entry of 2026-12-05 04:39, written before the first run):
  night3_class_mc.py one <seed> <N> [flags ...]   one run; N = 0 keeps the original sample sizes
                                                  -> results/class_mc/dr4_night3_synthesis<tag>_seed<seed>_N<N>.json
  night3_class_mc.py check                        seed 5, original sizes, every flag set: must equal the stored files
  night3_class_mc.py batch <workers>              the reproduction runs (seeds 6-9, original sizes, prior_corr) and the
                                                  converged runs (2 000 000 draws; seeds 21-26, or 21-24 without prior_corr)
  night3_class_mc.py collect                      means and standard errors over the seeds
                                                  -> results/class_mc/dr4_night3_synthesis<tag>_mean.json, ..._se.json
                                                  -> results/dr4_night3_class_mc.json (summary and the reproduction)
"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(HERE, "night2_synthesis.py")
OUTD = os.path.join(PROJ, "results", "class_mc")
FLAGSETS = [(), ("radius_sys",), ("radius_shift",), ("prior_corr",), ("radius_sys", "prior_corr"), ("radius_shift", "prior_corr")]
NBIG = 2_000_000
SEEDS_BIG = {True: (21, 22, 23, 24, 25, 26), False: (21, 22, 23, 24)}        # with / without prior_corr
SEEDS_REPRO = (6, 7, 8, 9)


def tag_of(flags):
    return "".join("_" + f for f in ("radius_sys", "radius_shift", "prior_corr") if f in flags)


def out_path(flags, seed, N):
    return os.path.join(OUTD, f"dr4_night3_synthesis{tag_of(flags)}_seed{seed}_N{N if N else 'orig'}.json")


def run_one(seed, N, flags):
    os.makedirs(OUTD, exist_ok=True)
    s = open(SRC, encoding="utf-8").read(); op = out_path(flags, seed, N).replace("\\", "/")
    rep = [("    rng = np.random.default_rng(5)\n", f"    rng = np.random.default_rng({seed})\n"),
           ('    json.dump(out, open(f"{PROJ}/results/dr4_night2_synthesis{OUT_TAG}.json", "w"), indent=1, default=float)\n',
            f'    out["mc"] = dict(seed={seed}, N_main=N, N_age={N if N else 120000}); json.dump(out, open(r"{op}", "w"), indent=1, default=float)\n')]
    if N:
        rep += [("def age_sensitivity(Ks, Rs, rng, N=120000):\n", f"def age_sensitivity(Ks, Rs, rng, N={N}):\n"), ("    N = 60000\n", f"    N = {N}\n")]
    for old, new in rep:
        assert s.count(old) == 1, (s.count(old), old)
        s = s.replace(old, new)
    sys.argv = [SRC, *flags]
    exec(compile(s, SRC, "exec"), {"__name__": "__main__", "__file__": SRC})
    print("written", op)


def leaves(o, path=()):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, path + (k,))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from leaves(v, path + (i,))
    else:
        yield path, o


def check():
    bad = 0
    for flags in FLAGSETS:
        a = json.load(open(os.path.join(PROJ, "results", f"dr4_night2_synthesis{tag_of(flags)}.json"))); b = json.load(open(out_path(flags, 5, 0)))
        b.pop("mc"); la, lb = dict(leaves(a)), dict(leaves(b))
        diff = [p for p in la if la[p] != lb.get(p)] + [p for p in lb if p not in la]
        print(f"check {tag_of(flags) or '(no flag)':28s}: {len(la)} leaves, {len(diff)} differ")
        bad += len(diff)
    print("positive control:", "PASSED (seed 5 reproduces every stored file exactly)" if not bad else "FAILED")
    return bad


def jobs():
    js = [(5, 0, f) for f in FLAGSETS] + [(s, 0, ("prior_corr",)) for s in SEEDS_REPRO]
    js += [(s, NBIG, f) for f in FLAGSETS for s in SEEDS_BIG["prior_corr" in f]]
    return js


def batch(workers):
    os.makedirs(os.path.join(OUTD, "logs"), exist_ok=True); t0 = time.time()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

    def go(j):
        seed, N, flags = j
        if os.path.exists(out_path(flags, seed, N)):
            return j, 0, 0.0
        t = time.time(); log = os.path.join(OUTD, "logs", os.path.basename(out_path(flags, seed, N)).replace(".json", ".txt"))
        with open(log, "w", encoding="utf-8") as fh:
            rc = subprocess.call([sys.executable, "-I", "-B", "-W", "ignore", os.path.abspath(__file__), "one", str(seed), str(N), *flags], stdout=fh, stderr=subprocess.STDOUT, env=env)
        return j, rc, time.time() - t

    js = jobs(); nbad = 0
    # the small runs first, so that the positive control is known early
    with ThreadPoolExecutor(workers) as ex:
        for k, (j, rc, dt) in enumerate(ex.map(go, js)):
            nbad += rc != 0
            print(f"[{k + 1}/{len(js)}] seed {j[0]} N {j[1]} {tag_of(j[2]) or '(no flag)'}: rc {rc}, {dt:.0f} s, total {time.time() - t0:.0f} s", flush=True)
    print("jobs:", len(js), "| failed:", nbad)
    return nbad


def mmm(v):
    return [float(min(v)), float(np.median(v)), float(max(v))]


def resummarise(o):
    """the minimum / median / maximum entries are functions of the rows: compute them from the mean rows, never average them"""
    c = o["classes"]
    o["summary_radius_free_prior_K_only"] = dict(P_brown_dwarf=mmm([v["K_only_radius_free_prior"]["brown dwarf"] for v in c.values()]), P_planet=mmm([v["K_only_radius_free_prior"]["planet"] for v in c.values()]))
    med = [o["mass"][k][2] for k in o["mass"]]
    o["summary"] = dict(P_brown_dwarf_K_and_R=mmm([v["K_and_radius"]["brown dwarf"] for v in c.values()]), P_planet_K_and_R=mmm([v["K_and_radius"]["planet"] for v in c.values()]),
                        P_brown_dwarf_K_only=mmm([v["K_only"]["brown dwarf"] for v in c.values()]), P_planet_K_only=mmm([v["K_only"]["planet"] for v in c.values()]),
                        mass_median_range=[float(min(med)), float(max(med))])
    for kind, a in o["age_sensitivity"].items():
        r = a["rows"]
        a["brown_dwarf"] = mmm([v["brown dwarf"] for v in r.values()]); a["planet"] = mmm([v["planet"] for v in r.values()]); a["posterior_P_age_lt_0p3"] = mmm([v["P_age_lt_0p3"] for v in r.values()])
    return o


def setp(o, path, val):
    for k in path[:-1]:
        o = o[k]
    o[path[-1]] = val


def collect():
    summ = dict(note="means and standard errors (sd / sqrt(S)) over independent seeds of night2_synthesis.py; see night3_class_mc.py", N=NBIG, sets={})
    for flags in FLAGSETS:
        seeds = SEEDS_BIG["prior_corr" in flags]; runs = [json.load(open(out_path(flags, s, NBIG))) for s in seeds]
        for r in runs:
            assert r["mc"]["N_main"] == NBIG and r["mc"]["N_age"] == NBIG and sorted(r["flags"]) == sorted(flags)
        mean = json.loads(json.dumps(runs[0])); se = json.loads(json.dumps(runs[0])); nvar = 0
        for path, v0 in leaves(runs[0]):
            if path[0] == "mc" or isinstance(v0, (str, bool)) or v0 is None:
                continue
            vals = []
            for r in runs:
                x = r
                for k in path:
                    x = x[k]
                vals.append(float(x))
            vals = np.array(vals); sd = float(vals.std(ddof=1)); nvar += sd > 0
            setp(mean, path, float(vals.mean())); setp(se, path, sd / np.sqrt(len(vals)))
        mean = resummarise(mean); mean["mc"] = dict(seeds=list(seeds), N_main=NBIG, N_age=NBIG, what="mean over the seeds; summaries recomputed from the mean rows")
        se["mc"] = dict(seeds=list(seeds), N_main=NBIG, N_age=NBIG, what="standard error of the mean (sd / sqrt(S)); the summary entries of this file are NOT errors of the recomputed summaries, use the rows")
        tag = tag_of(flags)
        json.dump(mean, open(os.path.join(OUTD, f"dr4_night3_synthesis{tag}_mean.json"), "w"), indent=1)
        json.dump(se, open(os.path.join(OUTD, f"dr4_night3_synthesis{tag}_se.json"), "w"), indent=1)
        st = {}
        for kind, a in mean["age_sensitivity"].items():
            rows = a["rows"]; ser = se["age_sensitivity"][kind]["rows"]
            kmin = min(rows, key=lambda k: rows[k]["star"])
            st[kind] = dict(star_min=rows[kmin]["star"], star_min_se=ser[kmin]["star"], star_min_row=kmin,
                            star_min_minus_3se=min(rows[k]["star"] - 3 * ser[k]["star"] for k in rows),
                            planet_max_plus_3se=max(rows[k]["planet"] + 3 * ser[k]["planet"] for k in rows), bd_max_plus_3se=max(rows[k]["brown dwarf"] + 3 * ser[k]["brown dwarf"] for k in rows),
                            largest_se_star=max(ser[k]["star"] for k in rows),
                            star_min_per_seed=[min(v["star"] for v in r["age_sensitivity"][kind]["rows"].values()) for r in runs])
        summ["sets"][tag or "(no flag)"] = dict(seeds=list(seeds), leaves_that_vary=int(nvar), age_sensitivity=st)
        print(f"{tag or '(no flag)':28s} seeds {len(seeds)}: " + "; ".join(f"{k} star min {100 * v['star_min']:.3f} +- {100 * v['star_min_se']:.3f} %" for k, v in st.items()))
    # the reproduction of the referee's finding: single seeds with the original sample sizes
    rep = {}
    for s in (5,) + SEEDS_REPRO:
        r = json.load(open(out_path(("prior_corr",), s, 0)))["age_sensitivity"]
        rep[str(s)] = {kind: dict(star_min=min(v["star"] for v in a["rows"].values()), bd_max=max(v["brown dwarf"] for v in a["rows"].values()), planet_max=max(v["planet"] for v in a["rows"].values())) for kind, a in r.items()}
    summ["single_seeds_original_sizes_prior_corr"] = rep
    x = np.array([rep[s]["log_uniform"]["star_min"] for s in rep])
    print(f"single seeds, original sizes, log-uniform: star min {', '.join(f'{100 * v:.3f}' for v in x)} %  (sd {100 * x.std(ddof=1):.3f})")
    json.dump(summ, open(os.path.join(PROJ, "results", "dr4_night3_class_mc.json"), "w"), indent=1)
    print("written results/dr4_night3_class_mc.json")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "one":
        run_one(int(sys.argv[2]), int(sys.argv[3]), tuple(sys.argv[4:]))
    elif mode == "check":
        sys.exit(1 if check() else 0)
    elif mode == "batch":
        sys.exit(1 if batch(int(sys.argv[2])) else 0)
    elif mode == "collect":
        collect()
    else:
        raise SystemExit(__doc__)
