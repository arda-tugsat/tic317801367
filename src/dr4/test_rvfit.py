"""Power of the DR4 epoch-RV test for TIC 317801367 b, on the real RVS visit times (GOST forecast, CCD rows 4-7,
DR4 window), thinned to the expected number of valid RV transits.

Assumptions (labelled estimates): per-epoch error sigma_ep = 12.6 km/s (DR3 radial_velocity_error 2.126 x sqrt(35));
variants 6, 9, 16 km/s. Number of valid epochs: DR3 used 35 of 39 forecast RVS-row transits (90 %); DR4 has 82
forecast -> ~74. Outer companion: sinusoid with K_c 0-5 km/s, P_c 4-11 yr, random phase (absorbed by the quadratic).

Checks: (1) K is unbiased and sigma_K matches the scatter of K over simulations; (2) detection power and the
star-vs-zero likelihood ratio for each class of b.
"""
import csv, json, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("\\", 1)[0] if "\\" in __file__ else ".")
from rvfit import fit, K_of_mass, mass_of_K

PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
L_B, TDB0 = 1.550519768e-8, 2443144.5003725
rows = list(csv.reader(open(f"{PROJ}/data/gost/gost_target.csv", encoding="utf-8")))
hdr = [h.strip() for h in rows[0]]
iT, iR = hdr.index("ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]"), hdr.index("CcdRow[1-7]")
tt = np.array([float(r[iT]) for r in rows[1:]]); rr = np.array([int(r[iR]) for r in rows[1:]])
tt = tt - L_B * (tt - TDB0)
T_RVS = tt[rr >= 4]
print("RVS-row FoV transits in DR4 window:", len(T_RVS))

rng = np.random.default_rng(20261201)
classes = {"planet 1 MJ": K_of_mass(1 * 1.898e27 / 1.989e30), "planet 5 MJ": K_of_mass(5 * 1.898e27 / 1.989e30),
           "BD 13 MJ": K_of_mass(13 * 1.898e27 / 1.989e30), "BD 30 MJ": K_of_mass(30 * 1.898e27 / 1.989e30),
           "BD 75 MJ": K_of_mass(75 * 1.898e27 / 1.989e30), "star 0.112 Msun": K_of_mass(0.112)}
print({k: round(float(v), 3) for k, v in classes.items()})
NSIM = 3000
res = {}
for sig_ep in (6.0, 9.0, 12.6, 16.0):
    for name, Ktrue in classes.items():
        Ks, sKs, dch, lnl = [], [], [], []
        for _ in range(NSIM):
            keep = rng.random(len(T_RVS)) < 0.90
            t = T_RVS[keep]
            Kc = rng.uniform(0, 5); Pc = rng.uniform(4, 11) * 365.25; phc = rng.uniform(0, 2 * np.pi)
            v = 55.6 - Ktrue * np.sin(2 * np.pi * (t - 2458475.81296) / 11.6245058) + Kc * np.sin(2 * np.pi * t / Pc + phc)
            v = v + rng.normal(0, sig_ep, len(t))
            f = fit(t, v, np.full(len(t), sig_ep))
            Ks.append(f["K"]); sKs.append(f["sigma_K"]); dch.append(f["dchi2"]); lnl.append(f["lnLR_star_vs_zero"])
        Ks, sKs, dch, lnl = map(np.array, (Ks, sKs, dch, lnl))
        res[f"{sig_ep}|{name}"] = dict(K_true=float(Ktrue), K_mean=float(Ks.mean()), K_sd=float(Ks.std()), sigK_med=float(np.median(sKs)),
                                       n_med=int(np.round(0.9 * len(T_RVS))), P_detect_3sig=float(np.mean((Ks / sKs) > 3)),
                                       lnLR_med=float(np.median(lnl)), P_lnLR_gt_3=float(np.mean(lnl > 3)), P_lnLR_lt_m3=float(np.mean(lnl < -3)))
for k, v in res.items():
    print(k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})
# acceptance: unbiased K, sigma_K consistent with scatter (12.6 km/s, star)
r = res["12.6|star 0.112 Msun"]
assert abs(r["K_mean"] - r["K_true"]) < 4 * r["K_sd"] / np.sqrt(NSIM), r
assert 0.85 < r["sigK_med"] / r["K_sd"] < 1.15, r
print("ACCEPTANCE: K unbiased and sigma_K matches simulation scatter: PASS")
json.dump(dict(n_rvs_forecast=int(len(T_RVS)), sims=res), open(f"{PROJ}/results/dr4_rv_power.json", "w"), indent=1)
