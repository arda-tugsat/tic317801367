"""EXPLORATORY (2026-12-04, second referee round; NOT pre-registered).

A third way of shuffling the velocities, which the referees used and the paper did not name: the velocities are permuted
among the epochs while the errors stay at their epochs. For unequal errors this is not an exchangeable scheme (a noisy
velocity can land on an epoch with a small error bar), so it overstates the chance amplitude; the two schemes of
night3_rv_adopted.py (velocity and error moved together; standardised residuals) are the appropriate ones. The count is
recorded so that the paper can state it.
Third referee round: "overstates the chance amplitude" means that the scheme errs on the cautious side. The last block tests
this: data sets without a signal are drawn with the errors of the real epochs, and each is given a p-value by each scheme
(999 shuffles). A scheme of the right size rejects 5 % of them at p < 0.05. Also recorded: the flag rv_used of the catalogue orbit that the adopted fit holds fixed.
Output: results/dr4_night3_rv_perm3.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_day_one as R
import night2_rv as V
from astropy.table import Table
PROJ, LIVE = V.PROJ, V.LIVE
rva = json.load(open(f"{PROJ}/results/dr4_night3_rv_adopted.json"))
nss = Table.read(LIVE + "/tab_nss_two_body_orbit.ecsv"); orb = nss[[str(x) == "Orbital" for x in nss["solution_type"]]][0]
el = dict(P_d=float(orb["period"]), e=float(orb["eccentricity"]), tperi_d=float(orb["t_periastron"]), omega_deg=float(orb["arg_periastron"]), i_deg=float(orb["inclination"]), a0_mas=float(orb["semi_major_axis"]), plx_mas=float(orb["parallax"]))
df = R.load_epoch_rv(LIVE, "target"); g = df[df.good].sort_values("bjd_tdb")
t, v, e = g["bjd_tdb"].values.astype(float), g["v"].values.astype(float), g["ev"].values.astype(float)
y = v + V.v_outer(t, el, plx=el["plx_mas"] + 0.0651)[0]; jit = rva["jitter"]
w = 1.0 / (e ** 2 + jit ** 2); X = np.column_stack([np.ones_like(t), -np.sin(2 * np.pi * (t - V.T0_B) / V.P_B)])
A = np.linalg.inv(X.T @ (X * w[:, None])) @ (X * w[:, None]).T; K0 = float(A[1] @ y); assert abs(K0 - rva["K"]) < 0.02, (K0, rva["K"])
rng = np.random.default_rng(20261204); N = 1200000; n_ge = 0; kmax = 0.0
for _ in range(N // 20000):
    idx = np.argsort(rng.random((20000, len(y))), axis=1); Kp = y[idx] @ A[1]; n_ge += int(np.sum(np.abs(Kp) >= abs(K0))); kmax = max(kmax, float(np.abs(Kp).max()))
flags = {c: (str(orb[c]) if c in orb.colnames else None) for c in ("rv_used", "astrometric_n_obs_al", "rv_n_obs_primary", "flags", "solution_type", "nss_solution_type")}
out = dict(scheme="velocities permuted, errors left at their epochs", n=N, n_ge=n_ge, p=n_ge / N, p_upper95=float((n_ge + 1.645 * np.sqrt(max(n_ge, 1)) + 1) / N), max_abs_K=kmax, K=K0, catalogue_orbit_flags=flags,
           columns_with_rv=[c for c in orb.colnames if "rv" in c.lower()])
print(f"third scheme: {n_ge} of {N} shuffles reach |K| = {abs(K0):.2f} km/s (p = {n_ge / N:.1e}); largest {kmax:.2f} km/s"); print("catalogue orbit:", flags, out["columns_with_rv"])
# ---- size of the schemes when there is no signal
sd = np.sqrt(e ** 2 + jit ** 2); NS, NP = 3000, 999; rng2 = np.random.default_rng(20261205); pv = {"errors stay": [], "velocity and error together": [], "standardised residuals": []}
ksd = {"errors stay": [], "error model": []}
for i in range(NS):
    ys = rng2.normal(0.0, sd); Ks = abs(float(A[1] @ ys)); idx = np.argsort(rng2.random((NP, len(ys))), axis=1)
    Kp = np.abs(ys[idx] @ A[1]); pv["errors stay"].append((1 + np.sum(Kp >= Ks)) / (NP + 1)); ksd["errors stay"].append(float(np.std(ys[idx] @ A[1])))
    # velocity and error move together: the weights are permuted with the values, so the fit is redone for every shuffle
    yp, wp = ys[idx], w[idx]; S0 = wp.sum(1); S1 = (wp * X[:, 1]).sum(1); S2 = (wp * X[:, 1] ** 2).sum(1); T0_ = (wp * yp).sum(1); T1_ = (wp * yp * X[:, 1]).sum(1)
    Kp2 = np.abs((S0 * T1_ - S1 * T0_) / (S0 * S2 - S1 ** 2)); pv["velocity and error together"].append((1 + np.sum(Kp2 >= Ks)) / (NP + 1))
    # standardised residuals: shuffle y/sd, scale back with the error of the new epoch
    zp = (ys / sd)[idx] * sd; Kp3 = np.abs(zp @ A[1]); pv["standardised residuals"].append((1 + np.sum(Kp3 >= Ks)) / (NP + 1))
    ksd["error model"].append(Ks)
size = {nm: dict(frac_p_below_0p05=float(np.mean(np.array(v) < 0.05)), frac_p_below_0p01=float(np.mean(np.array(v) < 0.01))) for nm, v in pv.items()}
out["size_under_null"] = dict(n_data_sets=NS, n_shuffles=NP, schemes=size, sd_K_shuffled_errors_stay=float(np.mean(ksd["errors stay"])), sd_K_error_model=float(np.sqrt(np.mean(np.square(ksd["error model"])))),
                              binomial_se_at_0p05=float(np.sqrt(0.05 * 0.95 / NS)))
for nm, v in size.items():
    print(f"size under the null, {nm}: p < 0.05 in {100 * v['frac_p_below_0p05']:.1f} % of {NS} data sets, p < 0.01 in {100 * v['frac_p_below_0p01']:.2f} %")
print(f"scatter of K: {out['size_under_null']['sd_K_shuffled_errors_stay']:.2f} km/s under the third scheme, {out['size_under_null']['sd_K_error_model']:.2f} km/s under the error model")
json.dump(out, open(f"{PROJ}/results/dr4_night3_rv_perm3.json", "w"), indent=1)
