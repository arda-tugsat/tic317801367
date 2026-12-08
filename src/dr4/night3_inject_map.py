"""EXPLORATORY (2026-12-04, after the fifth referee round; NOT pre-registered).

Why. The two referees of the fifth round showed that the closing sentence of the planet-injection test (Appendix B: "a transiting
planet larger than 10 R_E with a period below 25 d, or larger than 8 R_E with a period below 15 d, would have been found") says
more than the 300 injections of night3_inject_raw.py show:
 (1) their periods are drawn log-uniformly, so the corners of the two cells hold few injections (8 above 10 R_E beyond 15 d;
     7 of 8-9 R_E at 8-15 d);
 (2) the cell edges 10 R_E and 15 d were chosen after the result, directly above the largest losses;
 (3) the injected depths assume the stellar radius and density of the first analysis (1.30 Rsun, 0.83 g/cm3), not the adopted
     ones;
 (4) one "recovered" injection is a match to the search's own highest peak (31.53 d), which is noise;
 (5) periods below 25 d are orbits on which no planet of the inner pair survives (night2_planets.py); the orbits on which one
     survives (32-153 d) are covered only by the single-event scan of system_search.py, which never had an injection test.

DESIGN, FIXED BEFORE ANY JOB OF `map` OR `single` WAS RUN (this text was written first; see the working log, 2026-12-04 23:10).
Both tests multiply trapezoidal transits into the RAW aperture sums (live/night2_raw_lcs.npz) and repeat the whole processing,
with the ADOPTED star (radius and density read from results/dr4_night2_system.json) and a share of the F star in the aperture
of 0.80 in every sector, as in the first test (the PSF model of two_aperture.py gives 0.65-0.87 for the four 2-min sectors).
Impact parameters uniform in 0-0.8, phases uniform, as in the first test.

 map NP     the periodic search (Sectors 107-110, search and recovery rule of inject_grid.py unchanged), on a grid that is
            uniform inside each cell: radius edges 6, 8, 9, 10, 12, 16 R_E; period edges 1, 3.5, 8, 15, 25, 33 d;
            24 injections per cell, 600 in all. 3.5 d is the largest stable orbit around the F star inside that of Ab by the
            formula of Holman & Wiegert (1999); 33 d is the longest period of the search; 8, 15 and 25 d are the edges that
            the text of the fourth draft used. An injection counts as recovered by the rule of the first test AND if its
            best peak is not within 0.5 % of the best peak of the search without any injection (the plain count is kept too).
 single NP  the single-event scan (all eight sectors; system_search.py lines 204-232 repeated per sector): planets on the
            orbits around the inner pair on which the test planets of night2_planets.py survive (the unbroken run of
            results/dr4_night2_planets.json, 0.22-0.62 au), periods uniform over that range, radius edges 6, 8, 10, 12, 16 R_E,
            200 planets per radius cell. Every transit of a planet that falls into a sector is injected. A transit counts as
            flagged if the scan returns an event above 5 sigma within max(0.3 d, half the transit duration) of its mid-time
            and the scan without injection has none there. Transit shape and duration as for a planet of a single star.
 check      the adopted star; the stored shares; the best peak without injection; the chain of all eight sectors against the
            stored light curve; the scan against the 12 stored events; timing of one job of each kind.

RULES FOR THE TEXT, also fixed before the run.
 - The paper prints the counts of all 25 cells of `map` and of all cells of `single`. No edge is moved after the run.
 - Unions that the text may name (declared here): U1 R >= 8, P < 3.5 d; U2 R >= 10, P < 15 d; U3 R >= 8, P < 8 d;
   U4 R >= 10, 15 <= P < 25 d; U5 R >= 8, 25 <= P <= 33 d; U6 8 <= R < 10, 8 <= P < 15 d.
 - "All recovered" is written only for a union in which every injection was recovered, with its count and the one-sided 95 %
   lower bound; otherwise the fraction is printed. The words "would have been found" are not used.
"""
import json, os, sys, time, warnings

warnings.filterwarnings("ignore")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import night3_inject_raw as IR

PROJ, LIVE, G, fold = IR.PROJ, IR.LIVE, IR.G, IR.fold
SEED_MAP, SEED_SINGLE = 2026120401, 2026120402
R_EDGES, P_EDGES, N_CELL = (6.0, 8.0, 9.0, 10.0, 12.0, 16.0), (1.0, 3.5, 8.0, 15.0, 25.0, 33.0), 24
RS_EDGES, N_SINGLE, P_SUB = (6.0, 8.0, 10.0, 12.0, 16.0), 200, (60.0, 100.0)
FA, B_MAX = 0.80, 0.8
SEC_ALL, SEC2_ALL = (6, 33, 87, 98, 107, 108, 109, 110), (6, 33, 107, 108)
SCAN_D = np.array([2, 3.5, 5.5, 8, 10]) / 24                   # system_search.py line 207
UNIONS = {"U1": ((8, 16), (1, 3.5)), "U2": ((10, 16), (1, 15)), "U3": ((8, 16), (1, 8)), "U4": ((10, 16), (15, 25)), "U5": ((8, 16), (25, 33)), "U6": ((8, 10), (8, 15))}
STAR = {}


def star():
    h = json.load(open(f"{PROJ}/results/dr4_night2_system.json"))["host"]["corr"]
    return float(h["R_star"][2]), float(h["rho_star_gcc"][2])


def dur(P, b):
    return P / np.pi / (4.2 * P ** (2 / 3) * (STAR["rho"] / 1.41) ** (1 / 3)) * np.sqrt(1 - b ** 2)


def prof(t, P, b, tref):
    D = dur(P, b)
    return np.clip((0.5 * D - np.abs(fold(t, tref, P))) / (0.12 * D), 0, 1)


def depth_of(R):
    return (R / (STAR["R"] * 109.1)) ** 2 * FA


def lo95(k, n):
    from scipy.stats import beta
    return 0.0 if (n == 0 or k == 0) else (float(0.05 ** (1 / n)) if k == n else float(beta.ppf(0.05, k, n - k + 1)))


def hi95(k, n):
    from scipy.stats import beta
    return 1.0 if (n == 0 or k == n) else (float(1 - 0.05 ** (1 / n)) if k == 0 else float(beta.ppf(0.95, k + 1, n - k)))


# ------------------------------------------------------------------------------------------------ the periodic search
def map_jobs():
    rng = np.random.default_rng(SEED_MAP); jobs = []
    for ir in range(len(R_EDGES) - 1):
        for ip in range(len(P_EDGES) - 1):
            for _ in range(N_CELL):
                jobs.append((ir, ip, float(rng.uniform(P_EDGES[ip], P_EDGES[ip + 1])), float(rng.uniform(R_EDGES[ir], R_EDGES[ir + 1])), float(rng.uniform(0, B_MAX)), float(rng.uniform(0, 1))))
    return jobs


def init_map(peak0):
    IR.init(True); STAR["R"], STAR["rho"] = star(); G["PEAK0"] = peak0


def one_map(args):
    i, (ir, ip, P, R, b, ph) = args; depth = depth_of(R); t0 = time.time(); tref = G["T10"].min() + ph * P
    T, F, S = IR.chain({s: 1.0 - depth * prof(G["raw"][s][0], P, b, tref) for s in IR.SEC})
    t10, f10 = IR.bin10(T, F); best, hit = IR.bls_best(t10, f10, P)
    own = bool(best is not None and abs(best[0] / G["PEAK0"][0] - 1) < 0.005)
    Tb, Fb, _ = G["base"]; _, i1, i2 = np.intersect1d(T, Tb, return_indices=True)
    pr = prof(T[i1], P, b, tref); m = (pr > 0) & (np.abs(fold(T[i1], G["T0_b"], G["P_b"])) > 0.75 * G["T14_b"] + 0.02)
    kept = float(-np.sum(pr[m] * (F[i1][m] - Fb[i2][m])) / np.sum(pr[m] ** 2) / depth) if m.sum() > 10 else None
    return dict(i=int(i), cell=[int(ir), int(ip)], P=P, Rp=R, b=b, phase=ph, depth_ppm=float(depth * 1e6), dur_h=float(dur(P, b) * 24), best=best, recovered_plain=bool(hit), own_peak=own,
                recovered=bool(hit and not own), kept=kept, n_points=int(len(t10)), seconds=float(time.time() - t0))


def map_summary(runs):
    P = np.array([r["P"] for r in runs]); R = np.array([r["Rp"] for r in runs]); rec = np.array([r["recovered"] for r in runs]); pl = np.array([r["recovered_plain"] for r in runs])
    cells = []
    for ir in range(len(R_EDGES) - 1):
        row = []
        for ip in range(len(P_EDGES) - 1):
            m = np.array([r["cell"] == [ir, ip] for r in runs]); k, n = int(rec[m].sum()), int(m.sum())
            sd = [r["best"][1] for r, mm in zip(runs, m) if mm and r["recovered"]]
            row.append(dict(R=[R_EDGES[ir], R_EDGES[ir + 1]], P=[P_EDGES[ip], P_EDGES[ip + 1]], n=n, recovered=k, recovered_plain=int(pl[m].sum()), lo95=lo95(k, n), hi95=hi95(k, n),
                            sde_min_recovered=(min(sd) if sd else None), kept_median=float(np.median([r["kept"] for r, mm in zip(runs, m) if mm and r["kept"] is not None]))))
        cells.append(row)
    un = {}
    for nm, ((r0, r1), (p0, p1)) in UNIONS.items():
        m = (R >= r0) & (R <= r1) & (P >= p0) & (P <= p1); k, n = int(rec[m].sum()), int(m.sum())
        un[nm] = dict(R=[r0, r1], P=[p0, p1], n=n, recovered=k, recovered_plain=int(pl[m].sum()), lo95=lo95(k, n), hi95=hi95(k, n), all_recovered=bool(k == n))
    return dict(cells=cells, unions=un, n=len(runs), recovered=int(rec.sum()), recovered_plain=int(pl.sum()), own_peak_matches=int(sum(r["recovered_plain"] and r["own_peak"] for r in runs)))


# ------------------------------------------------------------------------------------------------ the single-event scan
def chain_one(s, t, f):
    """two_aperture.py lines 92-94 (2-min sectors) and system_search.py lines 82-117 for ONE sector, from its raw aperture sums"""
    if s in SEC2_ALL:
        fr, _ = G["search"].remove_rotation(t, f)
        fl = G["lk"].LightCurve(time=t, flux=fr).flatten(window_length=int(round(0.75 / (2 / 1440))) | 1, mask=np.abs(fold(t, IR.T0_OLD, IR.P_OLD)) < IR.D_OLD).flux.value
        ok = np.isfinite(fl) & np.isfinite(t); t, f = t[ok], fl[ok] / np.nanmedian(fl[ok])
    f2, _, _ = G["rot_clean"](t, f)
    fd = G["flatten"](t, f2, method="biweight", window_length=1.0, return_trend=False)
    good = np.isfinite(fd); t, fd = t[good], np.array(fd[good], float)
    sd = 1.4826 * np.nanmedian(np.abs(fd - np.nanmedian(fd)))
    fd[fd > np.nanmedian(fd) + 3.5 * sd] = np.nan
    fd[fd < np.nanmedian(fd) - 8 * sd] = np.nan
    good = np.isfinite(fd)
    return t[good], fd[good]


def scan(t, f):
    """system_search.py lines 164 and 207-223 for one sector: (z, depth_ppm, centre, duration_h) of every window above 5 sigma"""
    m = np.abs(fold(t, G["T0_b"], G["P_b"])) < 0.75 * G["T14_fit"] + 0.02
    t, f = t[~m], f[~m]; ev = []; cs = np.concatenate([[0.0], np.cumsum(f)]); cad = np.median(np.diff(t))
    for D in SCAN_D:
        grid = np.arange(t.min() + D, t.max() - D, D / 4)
        lo = np.searchsorted(t, grid - 0.5 * D, side="right"); hi = np.searchsorted(t, grid + 0.5 * D, side="left"); n = hi - lo
        vals = np.where(n >= 0.6 * D / cad, 1 - (cs[hi] - cs[lo]) / np.maximum(n, 1), np.nan)
        sd = 1.4826 * np.nanmedian(np.abs(vals - np.nanmedian(vals))); z = (vals - np.nanmedian(vals)) / sd
        for k in np.where(z > 5)[0]:
            ev.append((float(z[k]), float(vals[k] * 1e6), float(grid[k]), float(D * 24)))
    return ev


def init_single():
    IR.init(False); STAR["R"], STAR["rho"] = star()
    z = np.load(f"{LIVE}/night2_raw_lcs.npz"); fit = json.load(open(f"{PROJ}/results/fitF_317801367.json"))
    G["raw_all"] = {s: (z[f"t{s}"], z[f"f{s}"]) for s in SEC_ALL}; G["T14_fit"] = fit["T14_h"][1] / 24
    G["cad"] = {s: float(np.median(np.diff(G["raw_all"][s][0]))) for s in SEC_ALL}
    G["TMIN"] = min(float(G["raw_all"][s][0].min()) for s in SEC_ALL); G["TMAX"] = max(float(G["raw_all"][s][0].max()) for s in SEC_ALL)
    G["base_all"] = {s: chain_one(s, *G["raw_all"][s]) for s in SEC_ALL}; G["ev0"] = {s: scan(*G["base_all"][s]) for s in SEC_ALL}


def stable_periods():
    import night2_precession as N
    el = N.system_elements(); pl = json.load(open(f"{PROJ}/results/dr4_night2_planets.json")); a0, a1 = pl["summary"]["A"]["widest_stable_run"]; M = el["m1"] + el["m2"]
    return float(365.25 * np.sqrt(a0 ** 3 / M)), float(365.25 * np.sqrt(a1 ** 3 / M)), float(a0), float(a1), float(M)


def single_jobs():
    rng = np.random.default_rng(SEED_SINGLE); p0, p1 = stable_periods()[:2]; jobs = []
    for ir in range(len(RS_EDGES) - 1):
        for _ in range(N_SINGLE):
            jobs.append((ir, float(rng.uniform(p0, p1)), float(rng.uniform(RS_EDGES[ir], RS_EDGES[ir + 1])), float(rng.uniform(0, B_MAX)), float(rng.uniform(0, 1))))
    return jobs


def one_single(args):
    i, (ir, P, R, b, ph) = args; depth = depth_of(R); D = dur(P, b); tcs = np.arange(G["TMIN"] + ph * P, G["TMAX"] + P, P); trans = []
    for s in SEC_ALL:
        t, f = G["raw_all"][s]; tc_s = [float(tc) for tc in tcs if t.min() - 0.5 * D < tc < t.max() + 0.5 * D]
        if not tc_s:
            continue
        pr = np.zeros_like(t)
        for tc in tc_s:
            pr = np.maximum(pr, np.clip((0.5 * D - np.abs(t - tc)) / (0.12 * D), 0, 1))
        ev = scan(*chain_one(s, t, f * (1.0 - depth * pr))) if pr.max() > 0 else G["ev0"][s]
        for tc in tc_s:
            cov = float(np.sum(np.abs(t - tc) < 0.5 * D) * G["cad"][s] / D); rad = max(0.3, 0.5 * D)
            z = max([e[0] for e in ev if abs(e[2] - tc) < rad], default=0.0); z0 = max([e[0] for e in G["ev0"][s] if abs(e[2] - tc) < rad], default=0.0)
            trans.append(dict(sector=int(s), tc=tc, coverage=cov, z=float(z), z_without=float(z0), flagged=bool(z > 5 and z0 == 0.0)))
    return dict(i=int(i), cell=int(ir), P=P, Rp=R, b=b, phase=ph, depth_ppm=float(depth * 1e6), dur_h=float(D * 24), transits=trans, n_in_data=int(sum(tr["coverage"] >= 0.6 for tr in trans)),
                flagged=bool(any(tr["flagged"] for tr in trans)))


def single_summary(runs, p0, p1):
    edges = (p0,) + P_SUB + (p1 + 1e-9,); out = dict(cells=[], by_radius=[])
    P = np.array([r["P"] for r in runs]); c = np.array([r["cell"] for r in runs]); fl = np.array([r["flagged"] for r in runs]); ind = np.array([r["n_in_data"] > 0 for r in runs])
    tr_all = [(r["cell"], tr) for r in runs for tr in r["transits"] if tr["coverage"] >= 0.6]
    for ir in range(len(RS_EDGES) - 1):
        m = c == ir; k, n = int(fl[m].sum()), int(m.sum()); tr = [t_ for cc, t_ in tr_all if cc == ir]; kt = int(sum(t_["flagged"] for t_ in tr))
        out["by_radius"].append(dict(R=[RS_EDGES[ir], RS_EDGES[ir + 1]], n=n, with_transit_in_data=int(ind[m].sum()), flagged=k, lo95=lo95(k, n), hi95=hi95(k, n),
                                     transits_in_data=len(tr), transits_flagged=kt, lo95_per_transit=lo95(kt, len(tr)), hi95_per_transit=hi95(kt, len(tr))))
        row = []
        for j in range(len(edges) - 1):
            mm = m & (P >= edges[j]) & (P < edges[j + 1]); k2, n2 = int(fl[mm].sum()), int(mm.sum())
            row.append(dict(R=[RS_EDGES[ir], RS_EDGES[ir + 1]], P=[float(edges[j]), float(min(edges[j + 1], p1))], n=n2, with_transit_in_data=int(ind[mm].sum()), flagged=k2, lo95=lo95(k2, n2), hi95=hi95(k2, n2)))
        out["cells"].append(row)
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    STAR["R"], STAR["rho"] = star()
    if mode == "check":
        print(f"adopted star: R = {STAR['R']:.4f} Rsun, density = {STAR['rho']:.4f} g/cm3 (first test: {IR.RS}, {IR.RHO * 1.41:.2f}); radii of the first test x {STAR['R'] / IR.RS:.4f} for the same depth")
        fr = {s: float(np.load(f"{PROJ}/results/apA_317801367_s{s}.npz")["fracA"]) for s in SEC2_ALL}
        print("share of the F star in the 2-min apertures (PSF model of two_aperture.py):", {s: round(v, 3) for s, v in fr.items()}, f"; the test uses {FA}; radius factor sqrt({FA}/share): {np.sqrt(FA / max(fr.values())):.3f} to {np.sqrt(FA / min(fr.values())):.3f}")
        print("periods of the surviving orbits around the inner pair:", stable_periods())
        t0 = time.time(); init_single(); print(f"init of the single-event test: {time.time() - t0:.0f} s"); Ts, Fs, Ss = G["stored"]
        for s in SEC_ALL:
            t, f = G["base_all"][s]; m = Ss == s; same = len(t) == int(m.sum()) and np.allclose(t, Ts[m], rtol=0, atol=1e-9)
            print(f"  S{s}: chain {len(t)} points, stored {int(m.sum())}; " + (f"max abs difference {np.abs(f - Fs[m]).max():.2e}" if same else "TIME AXES DIFFER"), flush=True)
        ev = sorted([e + (s,) for s in SEC_ALL for e in scan(Ts[Ss == s], Fs[Ss == s])], reverse=True); keep = []
        for e in ev:
            if all(abs(e[2] - k[2]) > 0.3 for k in keep):
                keep.append(e)
        old = json.load(open(f"{PROJ}/results/system_317801367.json"))["single_events"]
        print(f"scan of the stored light curve: {len(keep)} events above 5 sigma; stored: {len(old)}")
        for e, o in zip(keep[:12], old):
            print(f"   z {e[0]:.3f} / {o['z']:.3f}   t {e[2]:.3f} / {o['t']:.3f}   S{e[4]} / S{o['sector']}   {e[3]:.1f} h / {o['dur_h']:.1f} h   {'ok' if abs(e[0] - o['z']) < 1e-3 and abs(e[2] - o['t']) < 1e-6 and e[4] == o['sector'] else 'DIFFERENT'}")
        t0 = time.time(); r = one_single((0, single_jobs()[450])); print("one job of the single-event test:", {k: v for k, v in r.items() if k != "transits"}, [(tr["sector"], round(tr["coverage"], 2), round(tr["z"], 1), tr["flagged"]) for tr in r["transits"]], f"{time.time() - t0:.1f} s")
        t0 = time.time(); IR.init(True); bestp, _ = IR.bls_best(*IR.bin10(*G["base"]), 1.0); G["PEAK0"] = bestp
        print(f"best peak of the injection-test search WITHOUT injection: {bestp} ({time.time() - t0:.0f} s)")
        t0 = time.time(); j = map_jobs(); r = one_map((300, j[300])); print("one job of the map:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, f"{time.time() - t0:.0f} s")
        print("map jobs:", len(j), "; single jobs:", len(single_jobs()))
        return
    from multiprocessing import Pool
    NP = int(sys.argv[2]); t0 = time.time()
    if mode == "single":
        jobs = single_jobs(); p0, p1, a0, a1, M = stable_periods(); out_fn = f"{PROJ}/results/dr4_night3_inject_single.json"
        with Pool(NP, initializer=init_single) as pool:
            runs = pool.map(one_single, list(enumerate(jobs)), chunksize=4)
        assert [r["i"] for r in runs] == list(range(len(jobs)))
        S_ = single_summary(runs, p0, p1)
        json.dump(dict(note=__doc__.split("RULES FOR THE TEXT")[0].strip(), seed=SEED_SINGLE, star=dict(STAR), share=FA, periods_d=[p0, p1], a_au=[a0, a1], M_inner=M, radius_edges=list(RS_EDGES), n_per_cell=N_SINGLE, n=len(runs),
                       scan_durations_h=[float(x * 24) for x in SCAN_D], summary=S_, runs=runs), open(out_fn, "w"), indent=1)
        for d in S_["by_radius"]:
            print(f"R {d['R'][0]:.0f}-{d['R'][1]:.0f}: {d['flagged']}/{d['n']} planets flagged ({d['lo95']:.3f}-{d['hi95']:.3f}); {d['with_transit_in_data']} have a transit in the data; per transit in the data {d['transits_flagged']}/{d['transits_in_data']}")
        for row in S_["cells"]:
            print("   " + "; ".join(f"P {c_['P'][0]:.0f}-{c_['P'][1]:.0f} d: {c_['flagged']}/{c_['n']} ({c_['with_transit_in_data']} in data)" for c_ in row))
        print(f"written {out_fn}, {time.time() - t0:.0f} s"); return
    if mode == "map":
        jobs = map_jobs(); out_fn = f"{PROJ}/results/dr4_night3_inject_map.json"; runs = []
        IR.init(True); peak0, _ = IR.bls_best(*IR.bin10(*G["base"]), 1.0); print(f"best peak without injection: {peak0} ({time.time() - t0:.0f} s)", flush=True)
        with Pool(NP, initializer=init_map, initargs=(peak0,)) as pool:
            for k, r in enumerate(pool.imap_unordered(one_map, list(enumerate(jobs)))):
                runs.append(r)
                if (k + 1) % 24 == 0 or k + 1 == len(jobs):
                    print(f"{k + 1}/{len(jobs)} done, {time.time() - t0:.0f} s", flush=True)
                    json.dump(dict(complete=(k + 1 == len(jobs)), runs=sorted(runs, key=lambda x: x["i"])), open(out_fn + ".part", "w"))
        runs.sort(key=lambda x: x["i"]); assert [r["i"] for r in runs] == list(range(len(jobs)))
        S_ = map_summary(runs)
        json.dump(dict(note=__doc__.split("RULES FOR THE TEXT")[0].strip(), seed=SEED_MAP, star=dict(STAR), share=FA, radius_edges=list(R_EDGES), period_edges=list(P_EDGES), n_per_cell=N_CELL, n=len(runs),
                       best_peak_without_injection=peak0, unions_declared=UNIONS, summary=S_, runs=runs), open(out_fn, "w"), indent=1)
        os.remove(out_fn + ".part")
        print("rows: radius; columns: period. recovered/n (plain rule in brackets where different)")
        for row in S_["cells"]:
            print(f"R {row[0]['R'][0]:4.0f}-{row[0]['R'][1]:<4.0f} " + "  ".join(f"{c_['recovered']:2d}/{c_['n']}" + (f"[{c_['recovered_plain']}]" if c_["recovered_plain"] != c_["recovered"] else "    ") for c_ in row))
        for nm, u in S_["unions"].items():
            print(f"{nm}: R {u['R']}, P {u['P']}: {u['recovered']}/{u['n']} (one-sided 95 % bounds {u['lo95']:.3f}, {u['hi95']:.3f}); all recovered: {u['all_recovered']}")
        print(f"matches to the search's own peak that the plain rule counts: {S_['own_peak_matches']}; written {out_fn}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
