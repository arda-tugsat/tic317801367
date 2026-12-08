"""EXPLORATORY (2026-12-04, after the referees' reports on paper v4; NOT pre-registered).

How many control stars pass the COMPLETE pre-registered rule for an orbit, not only the first threshold?
The frozen report stores, per control star, the improvement of the BIC by an orbit and by a cubic trend, but not the comparison
with a signal locked to the scan angle. This script re-runs the frozen statistic (frozen modules imported read-only, frozen
7-point noise grid) for every control star whose orbit improves the BIC by more than 20, and evaluates the three rules:
  (1) Delta BIC (orbit against the five-parameter fit) > 20
  (2) orbit against a cubic trend > 20
  (3) orbit against a scan-angle signal > 20
Method after the science referee's script s01c_jitter_grid.py (which did this for 14 stars); recomputed here for all of them.
Output: results/dr4_night3_control_gates.json
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import astrofit as AF, run_day_one as RD
from scipy.optimize import minimize
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"; LIVE = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live"
rep = json.load(open(f"{LIVE}/report_run2_controls/report.json")); B = rep["B"]; k = B["kep"]


def gates(d, P, e, M0):
    tl = AF.TL(d)
    n5, j5 = tl.nll("5p"); nj, jj = tl.nll("jerk")
    th = np.arctan2(tl.d["sin_t"].values, tl.d["cos_t"].values); S = np.hstack([np.stack([np.sin(q * th), np.cos(q * th)], 1) for q in (3, 5)])
    ns, js = tl.nll("5p", extra=S)
    tl.phys_cap = None
    nk = tl.nll_kep(P, e, M0)[0]

    def obj(x):
        if not (0 <= x[1] < 0.95):
            return 1e30
        v = tl.nll_kep(np.exp(x[0]), x[1], x[2])[0]
        return v if np.isfinite(v) else 1e30
    r = minimize(obj, [np.log(P), e, M0], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-4, maxiter=600))
    Pb = P
    if r.fun < nk:
        nk = r.fun; Pb = float(np.exp(r.x[0]))
    return dict(dbic_kep=float(tl.dbic(n5, nk, 7)), kep_vs_cubic=float(tl.dbic(nj, nk, 3)), kep_vs_scan=float(tl.dbic(ns, nk, 3)), P_d=Pb, n=int(len(tl.d)))


t0 = time.time()
tg = gates(RD.load_epoch_astrometry(LIVE, "target", 2991678303464551808), k["P_d"], k["e"], k["M0"])
print(f"target: orbit {tg['dbic_kep']:.1f}, against cubic {tg['kep_vs_cubic']:.1f}, against scan angle {tg['kep_vs_scan']:.1f} (frozen report: {B['transit_level']['dbic_kep']:.1f}, {B['transit_level']['dbic_kep_vs_jerk']:.1f}, {B['scan_angle']['dbic_kep_vs_scan']:.1f})", flush=True)
assert abs(tg["dbic_kep"] - B["transit_level"]["dbic_kep"]) < 1.0 and abs(tg["kep_vs_scan"] - B["scan_angle"]["dbic_kep_vs_scan"]) < 1.0, "the re-run does not reproduce the frozen values of the target"
rows = B["controls"]["rows"]; big = [r for r in rows if r["dbic_kep"] > 20]
ctl = RD.load_epoch_astrometry(LIVE, "controls"); print(f"loaded {len(ctl)} control stars in {time.time() - t0:.0f} s; {len(big)} have Delta BIC > 20", flush=True)
out = dict(target=tg, controls=[])
for r in sorted(big, key=lambda r: -r["dbic_kep"]):
    sid = r["source_id"]
    st = RD.astro_stats(ctl[sid], kep=True, nP=160, jitter_fit=False); kk = st.get("kep")
    g = gates(ctl[sid], kk["P_d"], kk["e"], kk["M0"])
    g.update(source_id=str(sid), frozen_dbic=r["dbic_kep"], uwe=r["uwe_5p"], pass1=bool(g["dbic_kep"] > 20), pass2=bool(g["kep_vs_cubic"] > 20), pass3=bool(g["kep_vs_scan"] > 20))
    g["pass_all"] = bool(g["pass1"] and g["pass2"] and g["pass3"])
    out["controls"].append(g)
    print(f"{sid}: frozen {r['dbic_kep']:6.1f}, re-run {g['dbic_kep']:6.1f}; against cubic {g['kep_vs_cubic']:7.1f}; against scan angle {g['kep_vs_scan']:7.1f}; P = {g['P_d']:6.0f} d; passes all three: {g['pass_all']}  [{time.time() - t0:.0f} s]", flush=True)
    json.dump(out, open(f"{PROJ}/results/dr4_night3_control_gates.json", "w"), indent=1)
c = out["controls"]
out["summary"] = dict(n_controls=len(rows), n_above_20=len(c), n_pass_cubic=int(sum(x["pass1"] and x["pass2"] for x in c)), n_fail_scan=int(sum(x["pass1"] and not x["pass3"] for x in c)), n_pass_all=int(sum(x["pass_all"] for x in c)),
                      periods_pass_all=[x["P_d"] for x in c if x["pass_all"]], max_dbic_pass_all=max([x["dbic_kep"] for x in c if x["pass_all"]] or [0]),
                      max_abs_diff_rerun_vs_frozen=float(max(abs(x["dbic_kep"] - x["frozen_dbic"]) for x in c)))
print(out["summary"])
json.dump(out, open(f"{PROJ}/results/dr4_night3_control_gates.json", "w"), indent=1)
