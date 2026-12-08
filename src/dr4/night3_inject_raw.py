"""EXPLORATORY (2026-12-04, after the fourth referee round; NOT pre-registered).

The injection test for further transiting planets of the first analysis (src/inject_grid.py; Appendix B of the paper) added
its 300 artificial transits to results/system_lc_317801367.npz. That file is the END of the processing: for the 2-min
sectors the 0.75-d filter of src/two_aperture.py (only the 11.62-d transit masked), then for every sector the spot model
(rot_clean), the 1.0-d biweight and the clipping of src/system_search.py. The artificial transits therefore saw none of
these steps, and the completeness values of the paper are upper limits. This is the gap that night3_occ_flatten.py found in
the secondary-eclipse test, in a second test. Found by the science referee of the fourth round.

Here the SAME 300 transits (same seed, same job list, same ephemerides, same trapezoid) are multiplied into the RAW aperture
sums of Sectors 107-110 (live/night2_raw_lcs.npz), the whole chain is repeated for each of them, and the search and the
recovery rule of inject_grid.py are applied unchanged (same 10-min bins, same frequency grid, same durations).

  check      (1) the chain without an injection must reproduce the stored light curve; (2) the search applied to the stored
             light curve with a transit added afterwards must reproduce the stored results of inject_grid.py; timing.
  run NP     all 300 transits, NP processes. Output: results/dr4_night3_inject_raw.json

"kept" = share of the injected depth that is left in the processed light curve: least-squares amplitude of the injected
profile in (light curve with injection) - (light curve without), on the points that both have, outside the mask of the
11.62-d transit.
"""
import json, os, sys, time, warnings

warnings.filterwarnings("ignore")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
LIVE = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live"
SEED, N_INJ = 20261130, 300                                   # the run of the first analysis: inject_grid.py 300 NP 20261130
P_OLD, T0_OLD, D_OLD = 11.624551, 1475.80409, 0.149           # arguments of the run that wrote results/apA_*.npz (REPORT.md)
SEC, SEC2 = (107, 108, 109, 110), (107, 108)
RS, RHO, FA = 1.30, 0.83 / 1.41, 0.80                         # inject_grid.py
DURS = np.array([1.5, 3.0, 5.0, 7.0]) / 24
G = {}
fold = lambda t, t0, per: ((t - t0 + 0.5 * per) % per) - 0.5 * per


def bin10(T, F, S=None):
    """inject_grid.setup(): Sectors 107-110, the 11.62-d transit masked, 10-min bins"""
    blk = np.abs(fold(T, G["T0_b"], G["P_b"])) > 0.75 * G["T14_b"] + 0.02
    if S is not None:
        blk &= S >= 107
    T, F = T[blk], F[blk]
    bi = np.floor(T / (10 / 1440)).astype(np.int64); _, inv = np.unique(bi, return_inverse=True)
    return np.bincount(inv, T) / np.bincount(inv), np.bincount(inv, F) / np.bincount(inv)


def chain(mult=None):
    """two_aperture.py lines 92-94 (2-min sectors) and system_search.py lines 82-117, from the raw aperture sums"""
    Ts, Fs, Ss = [], [], []
    for s in SEC:
        t, f = G["raw"][s]
        if mult is not None:
            f = f * mult[s]
        if s in SEC2:
            fr, _ = G["search"].remove_rotation(t, f)
            fl = G["lk"].LightCurve(time=t, flux=fr).flatten(window_length=int(round(0.75 / (2 / 1440))) | 1, mask=np.abs(fold(t, T0_OLD, P_OLD)) < D_OLD).flux.value
            ok = np.isfinite(fl) & np.isfinite(t); t, f = t[ok], fl[ok] / np.nanmedian(fl[ok])
        f2, _, _ = G["rot_clean"](t, f)
        fd = G["flatten"](t, f2, method="biweight", window_length=1.0, return_trend=False)
        good = np.isfinite(fd); t, fd = t[good], np.array(fd[good], float)
        sd = 1.4826 * np.nanmedian(np.abs(fd - np.nanmedian(fd)))
        fd[fd > np.nanmedian(fd) + 3.5 * sd] = np.nan
        fd[fd < np.nanmedian(fd) - 8 * sd] = np.nan          # median taken after the first clip, as in system_search.py line 115
        good = np.isfinite(fd); Ts.append(t[good]); Fs.append(fd[good]); Ss.append(np.full(int(good.sum()), s))
    T = np.concatenate(Ts); F = np.concatenate(Fs); S = np.concatenate(Ss); o = np.argsort(T, kind="stable")
    return T[o], F[o], S[o]


def geometry(P, b):
    aR = 4.2 * P ** (2 / 3) * RHO ** (1 / 3)
    return P / np.pi / aR * np.sqrt(1 - b ** 2)


def profile(t, P, b, ph):
    D = geometry(P, b); t0 = G["T10"].min() + ph * P; x = np.abs(fold(t, t0, P))
    return np.clip((0.5 * D - x) / (0.12 * D), 0, 1)


def bls_best(t10, f10, P):
    """inject_grid.one(), from the search onwards"""
    from astropy.timeseries import BoxLeastSquares
    bls = BoxLeastSquares(t10, f10); r = bls.power(1 / G["FREQS"], DURS, objective="snr")
    sde = (r.power - np.median(r.power)) / np.std(r.power); best = None
    for j in np.argsort(-sde)[:50]:
        st = bls.compute_stats(r.period[j], r.duration[j], r.transit_time[j])
        ntr = int(np.sum([np.sum(np.abs(t10 - tt) < 0.5 * r.duration[j]) >= 3 for tt in st["transit_times"]]))
        if ntr >= 3:
            best = (float(r.period[j]), float(sde[j])); break
    hit = bool(best and best[1] >= 7 and any(abs(best[0] / (P * k) - 1) < 0.01 for k in (0.5, 1, 2)))
    return best, hit


def init(with_base=True):
    import lightkurve as lk
    from wotan import flatten
    import search
    src = open(f"{PROJ}/src/system_search.py", encoding="utf-8").read(); g = {}
    exec(src[:src.index("T, Fl, S = [], [], []")], g)        # rot_clean, unchanged
    z = np.load(f"{LIVE}/night2_raw_lcs.npz"); eph = json.load(open(f"{PROJ}/results/ephem_317801367.json"))
    G.update(lk=lk, flatten=flatten, search=search, rot_clean=g["rot_clean"], raw={s: (z[f"t{s}"], z[f"f{s}"]) for s in SEC},
             P_b=eph["P"], T0_b=eph["T0_btjd"], T14_b=3.74 / 24)
    st = np.load(f"{PROJ}/results/system_lc_317801367.npz"); G["stored"] = (st["t"], st["f"], st["s"])
    G["T10"], G["F10"] = bin10(*G["stored"]); G["BASE"] = G["T10"].max() - G["T10"].min()
    G["FREQS"] = np.arange(1 / 33.0, 1 / 0.5, 0.5 * DURS.min() / G["BASE"] ** 2)
    if with_base:
        G["base"] = chain(None)


def jobs_and_stored():
    rng = np.random.default_rng(SEED)
    jobs = list(zip(10 ** rng.uniform(0, np.log10(25), N_INJ), rng.uniform(2, 12, N_INJ), rng.uniform(0, 0.8, N_INJ), rng.uniform(0, 1, N_INJ)))
    old = json.load(open(f"{PROJ}/results/inject_grid_317801367_s{SEED}.json")); assert old["n"] == N_INJ
    by = {}
    for r in old["runs"]:
        by[(round(r["P"], 10), round(r["Rp"], 10))] = r
    stored = [by[(round(P, 10), round(R, 10))] for P, R, b, ph in jobs]          # KeyError if the job list is not the one of the first analysis
    assert all(abs(s_["b"] - j[2]) < 1e-12 for s_, j in zip(stored, jobs))
    return jobs, stored, old


def late(job):
    """the first analysis: the transit subtracted from the processed, binned light curve"""
    P, R, b, ph = job; depth = (R / (RS * 109.1)) ** 2 * FA
    return bls_best(G["T10"], G["F10"] - depth * profile(G["T10"], P, b, ph), P)


def one(args):
    i, job = args; P, R, b, ph = job; depth = (R / (RS * 109.1)) ** 2 * FA; t0 = time.time()
    T, F, S = chain({s: 1.0 - depth * profile(G["raw"][s][0], P, b, ph) for s in SEC})
    t10, f10 = bin10(T, F); best, hit = bls_best(t10, f10, P)
    Tb, Fb, _ = G["base"]; _, i1, i2 = np.intersect1d(T, Tb, return_indices=True)
    pr = profile(T[i1], P, b, ph); m = (pr > 0) & (np.abs(fold(T[i1], G["T0_b"], G["P_b"])) > 0.75 * G["T14_b"] + 0.02)
    kept = float(-np.sum(pr[m] * (F[i1][m] - Fb[i2][m])) / np.sum(pr[m] ** 2) / depth) if m.sum() > 10 else None
    return dict(i=int(i), P=float(P), Rp=float(R), b=float(b), phase=float(ph), depth_ppm=float(depth * 1e6), dur_h=float(geometry(P, b) * 24), best=best, recovered=hit,
                kept=kept, n_points=int(len(t10)), n_in_transit=int(m.sum()), seconds=float(time.time() - t0))


def one_sectors(args):
    i, job = args; P, R, b, ph = job; depth = (R / (RS * 109.1)) ** 2 * FA
    T, F, S = chain({s: 1.0 - depth * profile(G["raw"][s][0], P, b, ph) for s in SEC})
    Tb, Fb, _ = G["base"]; _, i1, i2 = np.intersect1d(T, Tb, return_indices=True); pr = profile(T[i1], P, b, ph); out = dict(i=int(i), P=float(P), Rp=float(R), dur_h=float(geometry(P, b) * 24))
    for nm, secs in (("2min", SEC2), ("200s", (109, 110))):
        m = (pr > 0) & np.isin(S[i1], secs) & (np.abs(fold(T[i1], G["T0_b"], G["P_b"])) > 0.75 * G["T14_b"] + 0.02)
        out["kept_" + nm] = float(-np.sum(pr[m] * (F[i1][m] - Fb[i2][m])) / np.sum(pr[m] ** 2) / depth) if m.sum() > 10 else None
    return out


def summary(runs, stored):
    from scipy.stats import beta
    P = np.array([r["P"] for r in runs]); R = np.array([r["Rp"] for r in runs]); new = np.array([r["recovered"] for r in runs]); old = np.array([stored[r["i"]]["recovered"] for r in runs])
    D = np.array([r["dur_h"] for r in runs]); kept = np.array([np.nan if r["kept"] is None else r["kept"] for r in runs])
    lo = lambda k, n: float(beta.ppf(0.05, k, n - k + 1)) if 0 < k < n else (float(0.05 ** (1 / n)) if k == n and n else 0.0)
    out = {}
    for nm, m in (("R_ge8", R >= 8), ("R_6_8", (R >= 6) & (R < 8)), ("R_4_6", (R >= 4) & (R < 6)), ("R_lt4", R < 4), ("P_le8_R_ge6", (P <= 8) & (R >= 6)), ("P_gt8_R_ge8", (P > 8) & (R >= 8)), ("all", R > 0)):
        n = int(m.sum()); ko, kn = int(old[m].sum()), int(new[m].sum())
        out[nm] = dict(n=n, first_analysis=ko, raw=kn, completeness_95lo_first=lo(ko, n), completeness_95lo_raw=lo(kn, n))
    out["lost"] = sorted([dict(i=r["i"], P=round(r["P"], 3), Rp=round(r["Rp"], 2), dur_h=round(r["dur_h"], 2), kept=r["kept"], best=r["best"]) for r, o_, n_ in zip(runs, old, new) if o_ and not n_], key=lambda d: -d["Rp"])
    out["gained"] = sorted([dict(i=r["i"], P=round(r["P"], 3), Rp=round(r["Rp"], 2), dur_h=round(r["dur_h"], 2), kept=r["kept"], best=r["best"]) for r, o_, n_ in zip(runs, old, new) if n_ and not o_], key=lambda d: -d["Rp"])
    ok = np.isfinite(kept); q = lambda v: [float(x) for x in np.percentile(v, [16, 50, 84])] if len(v) else None
    out["kept"] = dict(all=q(kept[ok]), n=int(ok.sum()), by_duration={f"{a}-{b}h": dict(q=q(kept[ok & (D >= a) & (D < b)]), n=int((ok & (D >= a) & (D < b)).sum())) for a, b in ((0, 2), (2, 3), (3, 4), (4, 5), (5, 8))},
                       min=float(np.nanmin(kept)), max=float(np.nanmax(kept)))
    return out


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    jobs, stored, old = jobs_and_stored()
    if mode == "check":
        t0 = time.time(); init(); print(f"init with the chain: {time.time() - t0:.0f} s", flush=True)
        T, F, S = G["base"]; Ts, Fs, Ss = G["stored"]; m = Ss >= 107
        print("points: chain", len(T), "stored", int(m.sum()))
        assert len(T) == int(m.sum()) and np.array_equal(S, Ss[m]) and np.allclose(T, Ts[m], rtol=0, atol=1e-9), "time axes differ"
        d = np.abs(F - Fs[m]); print(f"the chain without an injection reproduces the stored light curve: max abs difference {d.max():.2e}; per sector " + ", ".join(f"S{s} {d[S == s].max():.1e}" for s in SEC))
        assert d.max() < 1e-8
        assert abs(G["BASE"] - old["base_d"]) < 1e-9 and len(G["FREQS"]) == old["n_freq"] and len(G["T10"]) == old["n_points"], (G["BASE"], len(G["FREQS"]), len(G["T10"]))
        for i in (0, 1, 2):
            t1 = time.time(); best, hit = late(jobs[i]); s_ = stored[i]
            print(f"job {i}: P {jobs[i][0]:.3f} d, R {jobs[i][1]:.2f}: transit added afterwards -> {best}, {hit}; stored {s_['best']}, {s_['recovered']}; {time.time() - t1:.0f} s", flush=True)
            assert hit == s_["recovered"] and abs(best[0] - s_["best"][0]) < 1e-9 and abs(best[1] - s_["best"][1]) < 1e-6
        t1 = time.time(); r = one((0, jobs[0])); print("job 0 from the raw sums:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, f"{time.time() - t1:.0f} s")
        return
    from multiprocessing import Pool
    if mode == "sectors":
        # which sectors lose the depth? "kept" separately for the 2-min sectors (107, 108: flattened twice) and the 200-s sectors (109, 110), all jobs (no search is run, so this takes a minute)
        NP = int(sys.argv[2]); t0 = time.time()
        with Pool(NP, initializer=init) as pool:
            rows = pool.map(one_sectors, list(enumerate(jobs)))
        k2 = np.array([r["kept_2min"] for r in rows if r["kept_2min"] is not None]); k3 = np.array([r["kept_200s"] for r in rows if r["kept_200s"] is not None])
        out = dict(n=len(rows), kept_2min=[float(x) for x in np.percentile(k2, [16, 50, 84])], kept_200s=[float(x) for x in np.percentile(k3, [16, 50, 84])], n_2min=int(len(k2)), n_200s=int(len(k3)), rows=rows)
        json.dump(out, open(f"{PROJ}/results/dr4_night3_inject_raw_sectors.json", "w"), indent=1)
        print({k: v for k, v in out.items() if k != "rows"}, f"{time.time() - t0:.0f} s"); return
    NP = int(sys.argv[2]); out_fn = f"{PROJ}/results/dr4_night3_inject_raw.json"; t0 = time.time(); runs = []
    with Pool(NP, initializer=init) as pool:
        for k, r in enumerate(pool.imap_unordered(one, list(enumerate(jobs)))):
            runs.append(r)
            if (k + 1) % 20 == 0 or k + 1 == N_INJ:
                print(f"{k + 1}/{N_INJ} done, {time.time() - t0:.0f} s", flush=True)
                json.dump(dict(complete=(k + 1 == N_INJ), runs=sorted(runs, key=lambda x: x["i"])), open(out_fn + ".part", "w"))
    runs.sort(key=lambda x: x["i"]); assert len(runs) == N_INJ and [r["i"] for r in runs] == list(range(N_INJ))
    S_ = summary(runs, stored)
    json.dump(dict(note=__doc__.split("  check")[0].strip(), seed=SEED, n=N_INJ, sectors=list(SEC), summary=S_, runs=[dict(r, first_analysis=dict(best=stored[r["i"]]["best"], recovered=stored[r["i"]]["recovered"])) for r in runs]),
              open(out_fn, "w"), indent=1)
    os.remove(out_fn + ".part")
    for k, v in S_.items():
        if k not in ("lost", "gained", "kept"):
            print(f"{k:14s} n {v['n']:3d}: first analysis {v['first_analysis']:3d} (>{v['completeness_95lo_first']:.3f}), from the raw sums {v['raw']:3d} (>{v['completeness_95lo_raw']:.3f})")
    print("lost:", len(S_["lost"]), [(d["P"], d["Rp"]) for d in S_["lost"]][:30]); print("gained:", len(S_["gained"]), [(d["P"], d["Rp"]) for d in S_["gained"]][:30])
    print("kept:", S_["kept"]); print(f"written {out_fn}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
