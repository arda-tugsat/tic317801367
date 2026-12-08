"""EXPLORATORY (2026-12-05, 02:39, after the sixth referee round; NOT pre-registered): does the periodic search find planets
inside the orbit of Ab when their transits come at the times of a three-body integration?

The map of night3_inject_map.py injects strictly periodic transits. A planet around the F star inside the 11.62-d orbit of a
0.10 Msun star is pushed about by that star: the science referee of the sixth round found timing residuals of rms 16-34 min at
0.044-0.048 au over the 100 d searched, and recovered 5 of 6 planets of 8-9 R_E at 0.048 au against 6 of 6 periodic controls.

Here: the 120 injections of the first period column of the map (1-3.5 d; same period, radius, impact parameter and phase as
stored in results/dr4_night3_inject_map.json). For each, the planet is integrated with the three stars (REBOUND, IAS15, adopted
masses; coplanar with the inner orbit, circular at the start; starting positions of Ab and of the planet drawn per job, seed
below). Mid-times are the closest projected approaches to the F star with the planet in front. The trapezoids of the map
(depth and duration unchanged) are placed at these times; chain, search and rule as in the map, with the mean period of the
times. Control in the same job: the best straight line through the same times.

DESIGN AND RULE FOR THE TEXT: working log, entry of the same time, written before the first run.

Usage: night3_inject_ttv.py check | run <NP>.   Output: results/dr4_night3_inject_ttv.json
"""
import json, os, sys, time, warnings

warnings.filterwarnings("ignore")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import night3_inject_map as IM
import night2_precession as N

IR, G, PROJ, YEAR, SEED = IM.IR, IM.G, IM.PROJ, 365.25, 2026120501
P_SPLIT = 2.5


def transit_times(P, span, rng):
    """mid-times (d, from the start of the integration) of the transits of a test planet with Kepler period P around the F star"""
    import rebound
    el = N.system_elements(); i_in, dOm = 87.65, 9.8                                         # as in night3_planets_inner.py
    sim = rebound.Simulation(); sim.G = 4 * np.pi ** 2; sim.integrator = "ias15"
    sim.add(m=el["m1"]); sim.add(m=el["m2"], P=N.P_B / YEAR, e=0.0, inc=np.radians(i_in), Omega=np.radians(dOm), omega=0.0, M=float(rng.uniform(0, 2 * np.pi)))
    sim.add(m=el["m3"], P=el["P_out"] / YEAR, e=el["e_out"], inc=np.radians(el["i_out"]), Omega=0.0, omega=np.radians(el["w_out"]), M=el["M0"])
    a0 = float((el["m1"] * (P / YEAR) ** 2) ** (1 / 3))
    sim.add(m=0.0, a=a0, e=0.0, M=float(rng.uniform(0, 2 * np.pi)), omega=0.0, primary=sim.particles[0], inc=np.radians(i_in), Omega=np.radians(dOm))
    sim.N_active = 3; sim.move_to_com(); p = sim.particles
    dt = min(P / 100.0, 0.02) / YEAR; n = int((span + 3 * P) / YEAR / dt) + 2; ts = np.arange(n) * dt; s = np.empty(n); z = np.empty(n); amax, emax = 0.0, 0.0
    for j, t in enumerate(ts):
        sim.integrate(t); x, y = p[3].x - p[0].x, p[3].y - p[0].y; s[j] = x * (p[3].vx - p[0].vx) + y * (p[3].vy - p[0].vy); z[j] = p[3].z - p[0].z
        if j % 200 == 0:
            o = p[3].orbit(primary=p[0]); amax = max(amax, abs(o.a / a0 - 1)); emax = max(emax, o.e)
    k = np.where((s[:-1] < 0) & (s[1:] >= 0) & (z[:-1] > 0))[0]
    return (ts[k] + dt * (-s[k]) / (s[k + 1] - s[k])) * YEAR, a0, float(amax), float(emax)


def one(args):
    i, r = args; t0 = time.time(); rng = np.random.default_rng([SEED, int(r["i"])])
    P, R, b, ph = r["P"], r["Rp"], r["b"], r["phase"]; depth = IM.depth_of(R); D = IM.dur(P, b); tmin = float(G["T10"].min()); span = float(G["T10"].max() - tmin)
    tk, a0, da, emax = transit_times(P, span, rng); kk = np.arange(len(tk)); c = np.polyfit(kk, tk, 1); Pm = float(c[0]); lin = np.polyval(c, kk)
    shift = tmin + ph * P - lin[0]; inside = lin + shift < tmin + span; res = (tk - lin)[inside] * 1440.0
    out = dict(i=int(r["i"]), cell=r["cell"], P=P, Rp=R, b=b, phase=ph, a_au=a0, P_mean=Pm, n_transits=int(inside.sum()), ttv_rms_min=float(np.sqrt(np.mean(res ** 2))), ttv_max_min=float(np.abs(res).max()),
               da_over_a_max=da, e_max=emax, dur_h=float(D * 24), depth_ppm=float(depth * 1e6), map_recovered=bool(r["recovered"]), map_best=r["best"])
    for lab, times in (("ttv", tk + shift), ("periodic", lin + shift)):
        fac = {}
        for s in IR.SEC:
            t = G["raw"][s][0]; j = np.clip(np.searchsorted(times, t), 1, len(times) - 1); d = np.minimum(np.abs(t - times[j - 1]), np.abs(t - times[j]))
            fac[s] = 1.0 - depth * np.clip((0.5 * D - d) / (0.12 * D), 0, 1)
        T, F, S = IR.chain(fac); t10, f10 = IR.bin10(T, F); best, hit = IR.bls_best(t10, f10, Pm)
        own = bool(best is not None and abs(best[0] / G["PEAK0"][0] - 1) < 0.005)
        out[lab] = dict(best=best, recovered_plain=bool(hit), own_peak=own, recovered=bool(hit and not own))
    out["seconds"] = float(time.time() - t0); return out


def summary(runs):
    R = np.array([r["Rp"] for r in runs]); P = np.array([r["P"] for r in runs]); S = dict(rows=[], big={})
    cnt = lambda m, lab: [int(sum(r[lab]["recovered"] for r, mm in zip(runs, m) if mm)), int(m.sum())]
    for ir in range(len(IM.R_EDGES) - 1):
        m = np.array([r["cell"][0] == ir for r in runs]); S["rows"].append(dict(R=[IM.R_EDGES[ir], IM.R_EDGES[ir + 1]], ttv=cnt(m, "ttv"), periodic=cnt(m, "periodic"), map=[int(sum(r["map_recovered"] for r, mm in zip(runs, m) if mm)), int(m.sum())]))
    for lab, m in (("all", R >= 8), ("below", (R >= 8) & (P < P_SPLIT)), ("above", (R >= 8) & (P >= P_SPLIT))):
        k, n = cnt(m, "ttv"); kp, _ = cnt(m, "periodic")
        S["big"][lab] = dict(ttv=[k, n], periodic=[kp, n], lo95=IM.lo95(k, n), ttv_rms_min_median=float(np.median([r["ttv_rms_min"] for r, mm in zip(runs, m) if mm])), ttv_rms_min_max=float(max(r["ttv_rms_min"] for r, mm in zip(runs, m) if mm)),
                           ttv_max_min=float(max(r["ttv_max_min"] for r, mm in zip(runs, m) if mm)))
    both = [(r["ttv"]["best"][1], r["periodic"]["best"][1]) for r in runs if r["Rp"] >= 8 and r["ttv"]["best"] is not None and r["periodic"]["best"] is not None]
    S["sde_pairs"] = dict(n=len(both), n_lower_with_ttv=int(sum(a < b_ for a, b_ in both)), median_ttv=float(np.median([a for a, _ in both])), median_periodic=float(np.median([b_ for _, b_ in both])))
    S["split_period_d"] = P_SPLIT; S["missed"] = [dict(i=r["i"], P=r["P"], Rp=r["Rp"], ttv_rms_min=r["ttv_rms_min"], sde_ttv=(r["ttv"]["best"][1] if r["ttv"]["best"] else None), sde_periodic=(r["periodic"]["best"][1] if r["periodic"]["best"] else None), periodic_recovered=r["periodic"]["recovered"]) for r in runs if r["Rp"] >= 8 and not r["ttv"]["recovered"]]
    return S


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"; M = json.load(open(f"{PROJ}/results/dr4_night3_inject_map.json")); peak0 = M["best_peak_without_injection"]
    jobs = [r for r in M["runs"] if r["cell"][1] == 0]; mj = IM.map_jobs(); assert len(jobs) == 120 and all(abs(mj[r["i"]][2] - r["P"]) < 1e-12 and abs(mj[r["i"]][3] - r["Rp"]) < 1e-12 for r in jobs)
    if mode == "check":
        IM.init_map(peak0)
        for r in (jobs[100], jobs[30]):
            o = one((0, r)); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}, flush=True)
        return
    from multiprocessing import Pool
    NP = int(sys.argv[2]); t0 = time.time(); runs = []
    with Pool(NP, initializer=IM.init_map, initargs=(peak0,)) as pool:
        for k, r in enumerate(pool.imap_unordered(one, list(enumerate(jobs)))):
            runs.append(r)
            if (k + 1) % 12 == 0 or k + 1 == len(jobs):
                print(f"{k + 1}/{len(jobs)} done, {time.time() - t0:.0f} s", flush=True)
    runs.sort(key=lambda x: x["i"]); S = summary(runs); el = N.system_elements()
    IM.STAR["R"], IM.STAR["rho"] = IM.star()        # set in the workers by init_map(); here only for the record written below (the first run stored an empty block)
    json.dump(dict(note=__doc__.split("DESIGN AND RULE")[0].strip(), seed=SEED, masses=[el["m1"], el["m2"], el["m3"]], star=dict(IM.STAR), share=IM.FA, n=len(runs), best_peak_without_injection=peak0, summary=S, runs=runs),
              open(f"{PROJ}/results/dr4_night3_inject_ttv.json", "w"), indent=1)
    for row in S["rows"]:
        print(f"R {row['R'][0]:.0f}-{row['R'][1]:.0f}: integrated times {row['ttv'][0]}/{row['ttv'][1]}, straight line {row['periodic'][0]}/{row['periodic'][1]}, map {row['map'][0]}/{row['map'][1]}")
    for lab, b in S["big"].items():
        print(f"R >= 8, {lab}: integrated {b['ttv'][0]}/{b['ttv'][1]} (lower bound {b['lo95']:.3f}), straight line {b['periodic'][0]}/{b['periodic'][1]}; residuals rms median {b['ttv_rms_min_median']:.1f} min, largest rms {b['ttv_rms_min_max']:.1f}, largest single {b['ttv_max_min']:.0f} min")
    print("SDE pairs:", S["sde_pairs"]); print("missed:", S["missed"]); print(f"written results/dr4_night3_inject_ttv.json, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
