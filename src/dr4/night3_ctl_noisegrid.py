"""EXPLORATORY (2026-12-05, seventh and eighth referee rounds; NOT pre-registered).

The fixed detection statistic for the outer orbit (astrofit.TL) does not fit its noise term freely: it takes the best of
SEVEN fixed values a factor of 5 apart (0.0003 ... 5 mas). This script recomputes the statistic with a fine noise term (31
values in the orbit search, then a continuous optimum for each model at the best orbit) for the target and for ALL 600
control stars, and with the fixed 7-value grid for the target and the 38 controls above 20 (which must reproduce the
stored values).

v2 (eighth referee round, science M2 and m4). v1 refined the orbit of the fine search from one start. An orbit search that
returns e = 0 leaves the phase of periastron arbitrary, and the refinement then stayed at e = 0: the target came out at
346.8 where the optimum is 348.6. v2 refines from several starts (see refine_multi) and covers all 600 controls.
v1 code and output: night3_ctl_noisegrid_v1_refine_from_e0.py, dr4_night3_ctl_noisegrid_v1_refine_from_e0.json.

Design and rules for the text: research/08_DR4_NIGHT2_LOG.md, entries of 2026-12-05 "reader 7 m31" and "eighth referee round
received", both written before the runs.
usage:  night3_ctl_noisegrid.py target            (timing and positive control on the target alone)
        night3_ctl_noisegrid.py run <workers>     -> results/dr4_night3_ctl_noisegrid.json (rows also in results/ctl_noisegrid_rows.jsonl)
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import astrofit as AF, run_day_one as RD
from scipy.optimize import minimize, minimize_scalar

PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"; LIVE = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live"
JG7 = AF.TL.JG.copy(); assert len(JG7) == 7 and abs(JG7[0] - 3e-4) < 1e-12 and abs(JG7[-1] - 5.0) < 1e-12
JG31 = np.exp(np.linspace(np.log(3e-4), np.log(5.0), 31))
TARGET = 2991678303464551808
ROWS = f"{PROJ}/results/ctl_noisegrid_rows.jsonl"


def scan_cols(tl):
    th = np.arctan2(tl.d["sin_t"].values, tl.d["cos_t"].values)
    return np.hstack([np.stack([np.sin(q * th), np.cos(q * th)], 1) for q in (3, 5)])


def cont(tl, D):
    """the noise term optimised continuously between the ends of the grid, started in the best cell of the 31-value grid"""
    v = np.array([tl._nll(D, j)[0] for j in JG31]); i = int(np.argmin(v)); lo, hi = np.log(JG31[max(i - 1, 0)]), np.log(JG31[min(i + 1, len(JG31) - 1)])
    r = minimize_scalar(lambda lj: tl._nll(D, np.exp(lj))[0], bounds=(lo, hi), method="bounded", options=dict(xatol=1e-5))
    return (float(r.fun), float(np.exp(r.x))) if r.fun < v[i] else (float(v[i]), float(JG31[i]))


def nm(tl, x):
    def obj(x_):
        if not (0 <= x_[1] < 0.95):
            return 1e30
        v = tl.nll_kep(np.exp(x_[0]), x_[1], x_[2])[0]
        return v if np.isfinite(v) else 1e30
    return minimize(obj, x, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-4, maxiter=600))


def refine_multi(tl, x0, extra=()):
    """v2: the lowest of several refinements. Starts: the orbit of the search; for a nearly circular orbit (e < 0.05) four
    more at e = 0.06 with the phase advanced by 0, 90, 180 and 270 degrees; any further orbits handed in."""
    starts = [list(x0)] + ([[x0[0], 0.06, x0[2] + k * np.pi / 2] for k in range(4)] if x0[1] < 0.05 else []) + [list(s) for s in extra]
    best = (tl.nll_kep(np.exp(x0[0]), x0[1], x0[2])[0], list(x0), 0); nst = len(starts)
    for i, s in enumerate(starts):
        r = nm(tl, s)
        if r.fun < best[0]:
            best = (float(r.fun), list(r.x), i)
    return best[0], best[1], best[2], nst


def one(d, grid, multi, extra=()):
    """the statistic with one noise grid: orbit search as in the stored run, then a refinement
    (multi = False: one start, as in night3_control_gates.py and in v1; multi = True: refine_multi)"""
    AF.TL.JG = grid
    st = RD.astro_stats(d, kep=True, nP=160, jitter_fit=False); kk = st["kep"]
    tl = AF.TL(d); tl.phys_cap = None
    n5, j5 = tl.nll("5p"); nj, jj = tl.nll("jerk"); ns, js = tl.nll("5p", extra=scan_cols(tl))
    nk, jk = tl.nll_kep(kk["P_d"], kk["e"], kk["M0"])[:2]; x = [np.log(kk["P_d"]), kk["e"], kk["M0"]]; which, nst = 0, 1
    if multi:
        f, xb, which, nst = refine_multi(tl, x, extra)
        if f < nk:
            nk = f; x = xb; jk = tl.nll_kep(np.exp(x[0]), x[1], x[2])[1]
    else:
        r = nm(tl, x)
        if r.fun < nk:
            nk = float(r.fun); x = list(r.x); jk = tl.nll_kep(np.exp(x[0]), x[1], x[2])[1]
    out = dict(dbic_kep=float(tl.dbic(n5, nk, 7)), kep_vs_cubic=float(tl.dbic(nj, nk, 3)), kep_vs_scan=float(tl.dbic(ns, nk, 3)), P_d=float(np.exp(x[0])), e=float(x[1]),
               n=int(len(tl.d)), noise_5p=float(j5), noise_kep=float(jk), nll_5p=float(n5), nll_kep=float(nk), e_search=float(kk["e"]), start_used=int(which), n_starts=int(nst))
    return out, tl, x


def star(args):
    sid, d, with7 = args; t0 = time.time(); a = None; extra = ()
    if with7:
        a, _, x7 = one(d, JG7, False); extra = (x7,)
    b, tl, x = one(d, JG31, True, extra)
    # continuous noise term at the best orbit of the fine search
    D5, _ = AF.base_columns(tl.d, "5p"); Dj, _ = AF.base_columns(tl.d, "jerk"); Ds = np.hstack([D5, scan_cols(tl)]); Dk = np.hstack([D5, AF.orbit_columns(tl.d, np.exp(x[0]), x[1], x[2])])
    (n5, j5), (nj, jj), (ns, js), (nk, jk) = cont(tl, D5), cont(tl, Dj), cont(tl, Ds), cont(tl, Dk)
    c = dict(dbic_kep=float(tl.dbic(n5, nk, 7)), kep_vs_cubic=float(tl.dbic(nj, nk, 3)), kep_vs_scan=float(tl.dbic(ns, nk, 3)), noise_5p=j5, noise_kep=jk, nll_5p=n5, nll_kep=nk)
    AF.TL.JG = JG7
    return dict(source_id=str(sid), n=b["n"], grid7=a, grid31=b, continuous=c, seconds=time.time() - t0)


if __name__ == "__main__":
    mode = sys.argv[1]; t0 = time.time()
    gates = json.load(open(f"{PROJ}/results/dr4_night3_control_gates.json"))
    v1 = json.load(open(f"{PROJ}/results/dr4_night3_ctl_noisegrid_v1_refine_from_e0.json"))
    tg = star((TARGET, RD.load_epoch_astrometry(LIVE, "target", TARGET), True))
    print(f"target: fixed grid {tg['grid7']['dbic_kep']:.2f} (stored {gates['target']['dbic_kep']:.2f}); 31 values {tg['grid31']['dbic_kep']:.2f} (v1 {v1['target']['grid31']['dbic_kep']:.2f}); "
          f"continuous {tg['continuous']['dbic_kep']:.2f} (v1 {v1['target']['continuous']['dbic_kep']:.2f}); e of the search {tg['grid31']['e_search']:.4f} -> {tg['grid31']['e']:.4f}, start {tg['grid31']['start_used']} of {tg['grid31']['n_starts']}; "
          f"noise 5p / orbit: {tg['grid7']['noise_5p']:.4f} / {tg['grid7']['noise_kep']:.4f} -> {tg['continuous']['noise_5p']:.4f} / {tg['continuous']['noise_kep']:.4f} mas  [{tg['seconds']:.0f} s]", flush=True)
    assert abs(tg["grid7"]["dbic_kep"] - gates["target"]["dbic_kep"]) < 1e-6, "positive control failed on the target"
    if mode == "run":
        from multiprocessing import Pool
        ctl = RD.load_epoch_astrometry(LIVE, "controls")
        allrows = json.load(open(f"{LIVE}/report_run2_controls/report.json"))["B"]["controls"]["rows"]; stored = {int(r["source_id"]): float(r["dbic_kep"]) for r in allrows}
        assert len(stored) == 600 and set(stored) == set(ctl), (len(stored), len(ctl))
        above = {int(r["source_id"]) for r in gates["controls"]}; assert len(above) == 38 and all(stored[s] > 20 for s in above) and sum(v > 20 for v in stored.values()) == 38
        done = {}
        if os.path.exists(ROWS):
            for l in open(ROWS):
                r = json.loads(l); done[int(r["source_id"])] = r
        todo = sorted((s for s in ctl if s not in done), key=lambda s: (s not in above, -stored[s]))
        print(f"loaded {len(ctl)} control stars in {time.time() - t0:.0f} s; {len(done)} rows on file, {len(todo)} to do", flush=True)
        with Pool(int(sys.argv[2])) as pool, open(ROWS, "a") as fh:
            for k, r in enumerate(pool.imap_unordered(star, [(s, ctl[s], s in above) for s in todo])):
                s = int(r["source_id"]); r["stored"] = stored[s]; done[s] = r; fh.write(json.dumps(r) + "\n"); fh.flush()
                print(f"[{k + 1}/{len(todo)}] {s}: stored {r['stored']:6.1f} | fixed grid {(r['grid7'] or {}).get('dbic_kep', float('nan')):6.1f} | 31 values {r['grid31']['dbic_kep']:6.1f} | continuous {r['continuous']['dbic_kep']:6.1f} | "
                      f"P {r['grid31']['P_d']:6.0f} d, e {r['grid31']['e_search']:.2f} -> {r['grid31']['e']:.2f}, start {r['grid31']['start_used']}/{r['grid31']['n_starts']}  [{r['seconds']:.0f} s, total {time.time() - t0:.0f} s]", flush=True)
        rows = sorted(done.values(), key=lambda r: -r["stored"]); assert len(rows) == 600
        r38 = [r for r in rows if int(r["source_id"]) in above]; v1c = {r["source_id"]: r for r in v1["controls"]}
        # positive control, as in v1: the fixed-grid statistic of this script (orbit search, then one refinement) against the values that
        # night3_control_gates.py stored with the same procedure. (The first v2 run compared it with the values of the detection run in
        # report.json instead and reported a failure of 11.0: that run has no refinement, so 7 of its 38 values are lower. Both comparisons
        # are stored now.)
        gref = {str(g["source_id"]): g["dbic_kep"] for g in gates["controls"]}; gfro = {str(g["source_id"]): g["frozen_dbic"] for g in gates["controls"]}
        assert all(abs(gfro[r["source_id"]] - r["stored"]) < 1e-9 for r in r38), "the gates file and report.json must hold the same values of the detection run"
        dev = max(abs(r["grid7"]["dbic_kep"] - gref[r["source_id"]]) for r in r38)
        dfro = np.array([r["grid7"]["dbic_kep"] - r["stored"] for r in r38])
        back = min(r["continuous"]["dbic_kep"] - v1c[r["source_id"]]["continuous"]["dbic_kep"] for r in r38)
        c = np.array([r["continuous"]["dbic_kep"] for r in rows]); s7 = np.array([r["stored"] for r in rows]); c38 = np.array([r["continuous"]["dbic_kep"] for r in r38]); s38 = np.array([r["stored"] for r in r38])
        cl = [r for r in r38 if 234 < r["stored"] < 237]
        pen5 = np.array([2 * (r["grid7"]["nll_5p"] - r["continuous"]["nll_5p"]) for r in r38]); penk = np.array([2 * (r["grid7"]["nll_kep"] - r["continuous"]["nll_kep"]) for r in r38])
        summ = dict(n_controls=len(rows), n_with_fixed_grid_rerun=len(r38), positive_control_max_abs_diff=float(dev), positive_control_passed=bool(dev < 1e-6),
                    refined_against_detection_run=dict(n_equal=int((np.abs(dfro) < 1e-6).sum()), n_higher=int((dfro > 1e-6).sum()), n_lower=int((dfro < -1e-6).sum()), max_higher=float(dfro.max()),
                                                       note="the detection run (report.json) has no refinement after its orbit search; a refinement can only raise the statistic"),
                    smallest_change_of_the_38_against_v1=float(back),
                    target=dict(fixed=tg["grid7"]["dbic_kep"], grid31=tg["grid31"]["dbic_kep"], continuous=tg["continuous"]["dbic_kep"],
                                cost_of_the_grid_single_star=float(2 * (tg["grid7"]["nll_5p"] - tg["continuous"]["nll_5p"])), cost_of_the_grid_orbit=float(2 * (tg["grid7"]["nll_kep"] - tg["continuous"]["nll_kep"]))),
                    all600=dict(max_fixed=float(s7.max()), max_continuous=float(c.max()), max_grid31=float(max(r["grid31"]["dbic_kep"] for r in rows)), source_of_max_fixed=rows[int(np.argmax(s7))]["source_id"], source_of_max_continuous=rows[int(np.argmax(c))]["source_id"],
                                n_above_20_fixed=int((s7 > 20).sum()), n_above_20_continuous=int((c > 20).sum()), n_at_or_above_target_continuous=int((c >= tg["continuous"]["dbic_kep"]).sum()),
                                p997_fixed=float(np.percentile(s7, 99.7)), p997_continuous=float(np.percentile(c, 99.7)), median_fixed=float(np.median(s7)), median_continuous=float(np.median(c)),
                                below_20_fixed_that_rise_above=[[r["source_id"], r["stored"], r["continuous"]["dbic_kep"]] for r in rows if r["stored"] <= 20 < r["continuous"]["dbic_kep"]],
                                max_continuous_among_the_562=float(max(r["continuous"]["dbic_kep"] for r in rows if int(r["source_id"]) not in above))),
                    the38=dict(max_continuous=float(c38.max()), n_above_20_continuous=int((c38 > 20).sum()), n_fall=int((c38 < s38).sum()), median_fall=float(np.median(s38 - c38)),
                               cost_of_the_grid_single_star=dict(median=float(np.median(pen5)), max=float(pen5.max())), cost_of_the_grid_orbit=dict(median=float(np.median(penk)), max=float(penk.max()), n_above_10=int((penk > 10).sum())),
                               n_single_star_noise_between=int(sum(JG7[3] < r["continuous"]["noise_5p"] < JG7[4] for r in r38))),
                    cluster_fixed=[r["stored"] for r in cl], cluster_continuous=[r["continuous"]["dbic_kep"] for r in cl], cluster_noise_fixed=[[r["grid7"]["noise_5p"], r["grid7"]["noise_kep"]] for r in cl],
                    noise_grid_fixed=[float(v) for v in JG7], note="v2: all 600 controls with the fine noise term; the fixed-grid statistic was rerun for the 38 above 20 and is the stored value for the others")
        print(json.dumps(summ, indent=1))
        json.dump(dict(target=tg, controls=rows, summary=summ), open(f"{PROJ}/results/dr4_night3_ctl_noisegrid.json", "w"), indent=1)
        print(f"written results/dr4_night3_ctl_noisegrid.json, {time.time() - t0:.0f} s")
