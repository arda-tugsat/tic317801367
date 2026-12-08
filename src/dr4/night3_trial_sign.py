"""EXPLORATORY (2026-12-04, NOT pre-registered). The frozen trial-ephemeris diagnostic (rvfit.null_test) returns the largest
K/sigma_K with the sign of the test. This repeats its loop with the same seed and also keeps the most negative value,
before and after the frozen sinusoid is removed. Output: results/dr4_night3_trial_sign.json"""
import sys, json, numpy as np
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
sys.path.insert(0, f"{PROJ}/src/dr4")
import rvfit, run_day_one as R
LIVE = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live"


def trial(t, v, sig, jitter, trend=2, nP=200, seed=0, Pmin=2.0, Pmax=400.0):          # the loop of rvfit.null_test, unchanged
    rng = np.random.default_rng(seed); out, per, tries = [], [], 0
    while len(out) < nP and tries < 20 * nP:
        tries += 1
        P = float(np.exp(rng.uniform(np.log(Pmin), np.log(Pmax))))
        if min(abs(P - rvfit.P_B), abs(P - rvfit.P_B / 2), abs(P - 2 * rvfit.P_B), abs(P - rvfit.P_B / 3)) < 0.02 * rvfit.P_B:
            continue
        r = rvfit.fit(t, v, sig, jitter=jitter, trend=trend, P=P, T0=rvfit.T0_B); out.append(r["K"] / r["sigma_K"]); per.append(P)
    return np.array(out), np.array(per)


df = R.load_epoch_rv(LIVE, "target"); g = df[df.good].sort_values("bjd_tdb"); t, v, e = (g[c].values.astype(float) for c in ("bjd_tdb", "v", "ev"))
rep = json.load(open(f"{LIVE}/report_run2_controls/report.json"))["C"]; jc = rep["control_jitter_kms"]; st = rep["null_trial_ephemerides"]
z, per = trial(t, v, e, jc)
assert abs(z.std() - st["sd"]) < 1e-9 and abs(z.max() - st["zmax"]) < 1e-9, "the loop does not reproduce the frozen diagnostic"
vr = v + rep["control_jitter"]["K"] * np.sin(2 * np.pi * (t - rvfit.T0_B) / rvfit.P_B)
z2, _ = trial(t, vr, e, jc)
out = dict(n=int(len(z)), sd=float(z.std()), zmax=float(z.max()), zmin=float(z.min()), P_of_zmin_d=float(per[np.argmin(z)]), P_of_zmax_d=float(per[np.argmax(z)]), max_abs=float(np.abs(z).max()),
           n_abs_ge_target=int(np.sum(np.abs(z) >= rep["control_jitter"]["K"] / rep["control_jitter"]["sigma_K"])), target_z=rep["control_jitter"]["K"] / rep["control_jitter"]["sigma_K"],
           signal_removed=dict(sd=float(z2.std()), zmax=float(z2.max()), zmin=float(z2.min()), max_abs=float(np.abs(z2).max())))
json.dump(out, open(f"{PROJ}/results/dr4_night3_trial_sign.json", "w"), indent=1); print(json.dumps(out))
