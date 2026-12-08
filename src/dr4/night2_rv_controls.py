"""EXPLORATORY (2026-12-04; NOT pre-registered): why do the control stars fail the pre-registered RV setup check?

The pre-registration says: "The control stars' RVs give K/sigma_K with a standard deviation != 1 +- 0.2 at the target's
ephemeris. Then the RV error model is wrong". The frozen run with controls returned sd = 1.58 (120 stars). This script
repeats the frozen control fit star by star (same functions, same ephemeris) and asks whether the width comes from
(a) a few RV-variable control stars whose own scatter is far above the median jitter the frozen code gives everyone, or
(b) an error model that is too optimistic for ordinary stars, the target included.
Output: results/dr4_night2_rv_controls.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_day_one as R
LIVE = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live"; PROJ = R.PROJ
ctl = R.load_epoch_rv(LIVE, "controls_rv"); rows = []
for sid, c in ctl[ctl.good].groupby("source_id"):
    if len(c) < 8:
        continue
    t, v, e = c.bjd_tdb.values, c.v.values, c.ev.values
    rows.append(dict(sid=int(sid), n=int(len(c)), med_err=float(np.median(e)), jit=float(R.rvfit.ml_jitter(t, v, e, trend=1)), t=t, v=v, e=e))
jit = np.array([r["jit"] for r in rows]); jmed = float(np.median(jit))
for r in rows:
    f = R.rvfit.fit(r["t"], r["v"], r["e"], jitter=jmed, trend=2); r["z_frozen"] = f["K"] / f["sigma_K"]; r["K"] = f["K"]; r["sK"] = f["sigma_K"]
    jo = R.rvfit.ml_jitter(r["t"], r["v"], r["e"], trend=2); g = R.rvfit.fit(r["t"], r["v"], r["e"], jitter=jo, trend=2); r["z_own"] = g["K"] / g["sigma_K"]; r["jit2"] = float(jo)
zf = np.array([r["z_frozen"] for r in rows]); zo = np.array([r["z_own"] for r in rows]); n = np.array([r["n"] for r in rows]); me = np.array([r["med_err"] for r in rows])
rsd = lambda x: float(1.4826 * np.median(np.abs(x - np.median(x))))
tgt = R.load_epoch_rv(LIVE, "target"); g = tgt[tgt.good]; tt, tv, te = g.bjd_tdb.values, g.v.values, g.ev.values
ft = R.rvfit.fit(tt, tv, te, jitter=jmed, trend=2); zt = ft["K"] / ft["sigma_K"]; jt = float(R.rvfit.ml_jitter(tt, tv, te, trend=2))
print(f"controls: {len(rows)} stars; epochs per star median {np.median(n):.0f} (range {n.min()}-{n.max()}); median epoch error {np.median(me):.1f} km/s (target 7.1); median ML jitter {jmed:.2f} km/s (frozen run: 2.85)")
print(f"jitter of the controls: 16/50/84/95 % = {np.percentile(jit, 16):.2f}/{np.percentile(jit, 50):.2f}/{np.percentile(jit, 84):.2f}/{np.percentile(jit, 95):.2f}, max {jit.max():.1f} km/s; target {jt:.2f}")
print(f"K/sigma, frozen procedure (everyone gets the median jitter): sd {zf.std():.2f} (frozen run: 1.58), robust sd {rsd(zf):.2f}, |z| > 3 in {np.sum(np.abs(zf) > 3)} of {len(zf)}, max |z| {np.abs(zf).max():.1f}; target z = {zt:.2f} -> controls with |z| >= target: {np.sum(np.abs(zf) >= abs(zt))}")
print(f"K/sigma, each control with its OWN jitter: sd {zo.std():.2f}, robust sd {rsd(zo):.2f}, |z| > 3 in {np.sum(np.abs(zo) > 3)} of {len(zo)}, max |z| {np.abs(zo).max():.1f}")
hi = jit > 2 * jmed
print(f"controls with jitter above twice the median: {hi.sum()} of {len(rows)}; sd of the frozen K/sigma without them: {zf[~hi].std():.2f} (robust {rsd(zf[~hi]):.2f}); with only them: {zf[hi].std():.2f}")
like = (np.abs(jit - jt) < 1.5)
print(f"controls whose own jitter is within 1.5 km/s of the target's ({jt:.2f}): {like.sum()}; sd of their frozen K/sigma {zf[like].std():.2f} (robust {rsd(zf[like]):.2f})")
# K in km/s rather than in sigma: how large a K do ordinary controls produce at this ephemeris?
K = np.array([r["K"] for r in rows])
print(f"|K| of the controls at the target's ephemeris: median {np.median(np.abs(K)):.2f}, 95 % {np.percentile(np.abs(K), 95):.2f}, max {np.abs(K).max():.2f} km/s; target K {ft['K']:.2f}; controls with |K| >= target: {np.sum(np.abs(K) >= abs(ft['K']))}")
worst = sorted(rows, key=lambda r: -abs(r["z_frozen"]))[:6]
print("largest |z|:", [(r["sid"], round(r["z_frozen"], 1), round(r["K"], 1), round(r["jit"], 1), r["n"]) for r in worst])
out = dict(n=len(rows), jitter_median=jmed, jitter_q=[float(np.percentile(jit, q)) for q in (16, 50, 84, 95)], jitter_max=float(jit.max()), target_jitter=jt, target_z=float(zt),
           frozen=dict(sd=float(zf.std()), robust_sd=rsd(zf), n_gt3=int(np.sum(np.abs(zf) > 3)), max_abs=float(np.abs(zf).max()), n_ge_target=int(np.sum(np.abs(zf) >= abs(zt)))),
           own_jitter=dict(sd=float(zo.std()), robust_sd=rsd(zo), n_gt3=int(np.sum(np.abs(zo) > 3)), max_abs=float(np.abs(zo).max())),
           without_high_jitter=dict(n_removed=int(hi.sum()), sd=float(zf[~hi].std()), robust_sd=rsd(zf[~hi])), similar_jitter=dict(n=int(like.sum()), sd=float(zf[like].std()), robust_sd=rsd(zf[like])),
           K_abs=dict(median=float(np.median(np.abs(K))), p95=float(np.percentile(np.abs(K), 95)), max=float(np.abs(K).max()), n_ge_target=int(np.sum(np.abs(K) >= abs(ft["K"])))),
           stars=[dict(sid=r["sid"], n=r["n"], jit=r["jit"], z_frozen=float(r["z_frozen"]), z_own=float(r["z_own"]), K=float(r["K"])) for r in rows])
json.dump(out, open(f"{PROJ}/results/dr4_night2_rv_controls.json", "w"), indent=1)
