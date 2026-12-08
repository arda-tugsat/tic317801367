"""EXPLORATORY (2026-12-05, eighth referee round; NOT pre-registered): the target's K/sigma_K when it is fitted with its OWN
noise term, as the control stars are in the refit of night2_rv_controls.py (which fitted the target with the common term only).
Output: results/dr4_night3_rv_target_own.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_day_one as R
LIVE = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live"; PROJ = R.PROJ
old = json.load(open(f"{PROJ}/results/dr4_night2_rv_controls.json"))
tgt = R.load_epoch_rv(LIVE, "target"); g = tgt[tgt.good]; tt, tv, te = g.bjd_tdb.values, g.v.values, g.ev.values
fc = R.rvfit.fit(tt, tv, te, jitter=old["jitter_median"], trend=2); zc = fc["K"] / fc["sigma_K"]
jo = float(R.rvfit.ml_jitter(tt, tv, te, trend=2)); fo = R.rvfit.fit(tt, tv, te, jitter=jo, trend=2); zo = fo["K"] / fo["sigma_K"]
ok = abs(zc - old["target_z"]) < 1e-9 and abs(jo - old["target_jitter"]) < 1e-9
zs = np.array([s["z_own"] for s in old["stars"]])
out = dict(n_epochs=int(len(tt)), common=dict(jitter=old["jitter_median"], K=float(fc["K"]), sigma_K=float(fc["sigma_K"]), z=float(zc)),
           own=dict(jitter=jo, K=float(fo["K"]), sigma_K=float(fo["sigma_K"]), z=float(zo)), control_reproduces_stored=bool(ok),
           controls_own=dict(n=int(len(zs)), sd=float(zs.std()), max_abs=float(np.abs(zs).max()), n_ge_target=int((np.abs(zs) >= abs(zo)).sum())))
print(json.dumps(out, indent=1)); assert ok, "the script does not reproduce the stored target values"
json.dump(out, open(f"{PROJ}/results/dr4_night3_rv_target_own.json", "w"), indent=1)
