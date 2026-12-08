"""EXPLORATORY (2026-12-05, seventh referee round, reader m31; NOT pre-registered).

The fixed detection statistic for the outer orbit (astrofit.TL) does not fit its noise term freely: it takes the best of
SEVEN fixed values a factor of 5 apart (0.0003 ... 5 mas). Four control stars have Delta BIC = 234.6-236.1, which looks
like a bound. This script recomputes the statistic for the target and for every control star with a stored Delta BIC
above 20, once with the fixed 7-value grid (must reproduce the stored values) and once with a fine noise term (31 values
in the orbit search, then a continuous optimum for each model at the best orbit).

Design and rules for the text: research/08_DR4_NIGHT2_LOG.md, entry of 2026-12-05 "reader 7 m31", written before the run.
usage:  night3_ctl_noisegrid.py target            (timing and positive control on the target alone)
        night3_ctl_noisegrid.py run <workers>     -> results/dr4_night3_ctl_noisegrid.json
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


def scan_cols(tl):
    th = np.arctan2(tl.d["sin_t"].values, tl.d["cos_t"].values)
    return np.hstack([np.stack([np.sin(q * th), np.cos(q * th)], 1) for q in (3, 5)])


def cont(tl, D):
    """the noise term optimised continuously between the ends of the grid, started in the best cell of the 31-value grid"""
    v = np.array([tl._nll(D, j)[0] for j in JG31]); i = int(np.argmin(v)); lo, hi = np.log(JG31[max(i - 1, 0)]), np.log(JG31[min(i + 1, len(JG31) - 1)])
    r = minimize_scalar(lambda lj: tl._nll(D, np.exp(lj))[0], bounds=(lo, hi), method="bounded", options=dict(xatol=1e-5))
    return (float(r.fun), float(np.exp(r.x))) if r.fun < v[i] else (float(v[i]), float(JG31[i]))


def one(d, grid):
    """the statistic with one noise grid: orbit search as in the stored run, then a refinement (as in night3_control_gates.py)"""
    AF.TL.JG = grid
    st = RD.astro_stats(d, kep=True, nP=160, jitter_fit=False); kk = st["kep"]
    tl = AF.TL(d); tl.phys_cap = None
    n5, j5 = tl.nll("5p"); nj, jj = tl.nll("jerk"); ns, js = tl.nll("5p", extra=scan_cols(tl))
    nk, jk = tl.nll_kep(kk["P_d"], kk["e"], kk["M0"])[:2]; x = [np.log(kk["P_d"]), kk["e"], kk["M0"]]

    def obj(x_):
        if not (0 <= x_[1] < 0.95):
            return 1e30
        v = tl.nll_kep(np.exp(x_[0]), x_[1], x_[2])[0]
        return v if np.isfinite(v) else 1e30
    r = minimize(obj, x, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-4, maxiter=600))
    if r.fun < nk:
        nk = float(r.fun); x = list(r.x); jk = tl.nll_kep(np.exp(x[0]), x[1], x[2])[1]
    out = dict(dbic_kep=float(tl.dbic(n5, nk, 7)), kep_vs_cubic=float(tl.dbic(nj, nk, 3)), kep_vs_scan=float(tl.dbic(ns, nk, 3)), P_d=float(np.exp(x[0])), e=float(x[1]),
               n=int(len(tl.d)), noise_5p=float(j5), noise_kep=float(jk))
    return out, tl, x


def star(args):
    sid, d = args; t0 = time.time()
    a, _, _ = one(d, JG7)
    b, tl, x = one(d, JG31)
    # continuous noise term at the best orbit of the fine search
    D5, _ = AF.base_columns(tl.d, "5p"); Dj, _ = AF.base_columns(tl.d, "jerk"); Ds = np.hstack([D5, scan_cols(tl)]); Dk = np.hstack([D5, AF.orbit_columns(tl.d, np.exp(x[0]), x[1], x[2])])
    (n5, j5), (nj, jj), (ns, js), (nk, jk) = cont(tl, D5), cont(tl, Dj), cont(tl, Ds), cont(tl, Dk)
    c = dict(dbic_kep=float(tl.dbic(n5, nk, 7)), kep_vs_cubic=float(tl.dbic(nj, nk, 3)), kep_vs_scan=float(tl.dbic(ns, nk, 3)), noise_5p=j5, noise_kep=jk)
    AF.TL.JG = JG7
    return dict(source_id=str(sid), n=a["n"], grid7=a, grid31=b, continuous=c, seconds=time.time() - t0)


if __name__ == "__main__":
    mode = sys.argv[1]; t0 = time.time()
    gates = json.load(open(f"{PROJ}/results/dr4_night3_control_gates.json"))
    tg = star((TARGET, RD.load_epoch_astrometry(LIVE, "target", TARGET)))
    print(f"target: fixed grid {tg['grid7']['dbic_kep']:.2f} (stored {gates['target']['dbic_kep']:.2f}); 31 values {tg['grid31']['dbic_kep']:.2f}; continuous {tg['continuous']['dbic_kep']:.2f}; "
          f"noise 5p / orbit: {tg['grid7']['noise_5p']:.4f} / {tg['grid7']['noise_kep']:.4f} -> {tg['continuous']['noise_5p']:.4f} / {tg['continuous']['noise_kep']:.4f} mas  [{tg['seconds']:.0f} s]", flush=True)
    assert abs(tg["grid7"]["dbic_kep"] - gates["target"]["dbic_kep"]) < 1.0, "positive control failed on the target"
    if mode == "run":
        from multiprocessing import Pool
        ctl = RD.load_epoch_astrometry(LIVE, "controls"); want = [int(r["source_id"]) for r in gates["controls"]]
        print(f"loaded {len(ctl)} control stars in {time.time() - t0:.0f} s; {len(want)} to do", flush=True)
        rows = []
        with Pool(int(sys.argv[2])) as pool:
            for r in pool.imap_unordered(star, [(s, ctl[s]) for s in want]):
                rows.append(r); st = [g for g in gates["controls"] if g["source_id"] == r["source_id"]][0]; r["stored"] = st["dbic_kep"]
                print(f"{r['source_id']}: stored {st['dbic_kep']:6.1f} | fixed grid {r['grid7']['dbic_kep']:6.1f} | 31 values {r['grid31']['dbic_kep']:6.1f} | continuous {r['continuous']['dbic_kep']:6.1f} | "
                      f"P {r['grid7']['P_d']:6.0f} -> {r['grid31']['P_d']:6.0f} d  [{r['seconds']:.0f} s, total {time.time() - t0:.0f} s]", flush=True)
        rows.sort(key=lambda r: -r["stored"])
        dev = max(abs(r["grid7"]["dbic_kep"] - r["stored"]) for r in rows); c = np.array([r["continuous"]["dbic_kep"] for r in rows]); s7 = np.array([r["stored"] for r in rows])
        summ = dict(n_controls_recomputed=len(rows), positive_control_max_abs_diff=float(dev), positive_control_passed=bool(dev < 1.0),
                    target=dict(fixed=tg["grid7"]["dbic_kep"], grid31=tg["grid31"]["dbic_kep"], continuous=tg["continuous"]["dbic_kep"]),
                    max_control=dict(fixed=float(s7.max()), continuous=float(c.max()), grid31=float(max(r["grid31"]["dbic_kep"] for r in rows))),
                    n_above_20=dict(fixed=int((s7 > 20).sum()), continuous=int((c > 20).sum())), n_above_target_continuous=int((c >= tg["continuous"]["dbic_kep"]).sum()),
                    change_of_the_eight_largest=[float(r["continuous"]["dbic_kep"] - r["stored"]) for r in rows[:8]],
                    cluster_fixed=[r["stored"] for r in rows if 234 < r["stored"] < 237], cluster_continuous=[r["continuous"]["dbic_kep"] for r in rows if 234 < r["stored"] < 237],
                    cluster_noise_fixed=[[r["grid7"]["noise_5p"], r["grid7"]["noise_kep"]] for r in rows if 234 < r["stored"] < 237],
                    noise_grid_fixed=[float(v) for v in JG7], note="the 562 controls with a stored Delta BIC below 20 were not recomputed")
        print(json.dumps(summ, indent=1))
        json.dump(dict(target=tg, controls=rows, summary=summ), open(f"{PROJ}/results/dr4_night3_ctl_noisegrid.json", "w"), indent=1)
        print(f"written results/dr4_night3_ctl_noisegrid.json, {time.time() - t0:.0f} s")
