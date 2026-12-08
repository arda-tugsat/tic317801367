"""EXPLORATORY (2026-12-04; NOT pre-registered): is the whole triple being pulled by something further out?

A fourth body at 5-100 au would not complete an orbit in Gaia's 5.5 years; it would show up as a constant acceleration of
the system (a curved path on the sky). Here the transit-level astrometric model (5 parameters + the 790-d orbit, same
code as night2_astro_wobble.py) gets two more linear terms, 0.5*a_ra*t^2 and 0.5*a_dec*t^2.
Output: acceleration with errors, the change in BIC, and the companion masses excluded as a function of separation:
    a [mas/yr^2] = 4 pi^2 * parallax[mas] * m4[Msun] / r[au]^2 * (projection factor)
Injection check: a known acceleration added to the data must come back.
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_day_one as R
import night2_astro_wobble as A
from astrofit import TL, base_columns, orbit_columns, wls

LIVE, PROJ = A.LIVE, A.PROJ
PLX = 1.3495


def main():
    ccd = R.load_epoch_astrometry(LIVE, "target")
    t = TL(ccd); t.d["t_yr"] = t.d["t_yr"].astype(float)
    kep = json.load(open(f"{LIVE}/report/report.json"))["B"]["kep"]
    kp = (kep["P_d"], kep["e"], kep["M0"])
    ty = t.d["t_yr"].values
    X = np.column_stack([0.5 * t.d["sin_t"].values * ty ** 2, 0.5 * t.d["cos_t"].values * ty ** 2])
    m1 = A.fit(t, kep=kp); m2 = A.fit(t, extra=X, kep=kp)
    acc = m2["beta"][-2:]; cov = m2["cov"][-2:, -2:]; err = np.sqrt(np.diag(cov))
    chi2 = float(acc @ np.linalg.solve(cov, acc))
    amp = float(np.hypot(*acc))
    # 95 % upper limit on |a|: Monte Carlo from the fitted Gaussian
    rng = np.random.default_rng(1)
    draws = rng.multivariate_normal(acc, cov, 200000); up95 = float(np.percentile(np.hypot(draws[:, 0], draws[:, 1]), 95))
    out = dict(n_transits=int(len(t.d)), t_span_yr=[float(ty.min()), float(ty.max())], acc_ra_mas_yr2=[float(acc[0]), float(err[0])], acc_dec_mas_yr2=[float(acc[1]), float(err[1])],
               amp_mas_yr2=amp, chi2_2dof=chi2, dbic=float(m2["bic"] - m1["bic"]), jitter_without=float(m1["jitter"]), jitter_with=float(m2["jitter"]), upper95_mas_yr2=up95)
    # injection check: add a known acceleration to the measurements
    w0 = t.w.copy()
    inj = np.array([0.03, -0.02])
    t.w = w0 + X @ inj
    m3 = A.fit(t, extra=X, kep=kp); t.w = w0
    out["injection"] = dict(injected=inj.tolist(), recovered_minus_original=(m3["beta"][-2:] - acc).tolist())
    # what that excludes: m4 > up95 * r^2 / (4 pi^2 plx f), f = mean sky-projection factor pi/4 (isotropic direction)
    rr = np.array([5, 8, 10, 15, 20, 30, 40, 60, 80, 100.0])
    f = np.pi / 4
    m_lim = up95 * rr ** 2 / (4 * np.pi ** 2 * PLX * f)
    out["mass_limit_95"] = dict(r_au=rr.tolist(), m4_Msun=m_lim.tolist(), period_yr=(rr ** 1.5 / np.sqrt(1.62)).tolist(),
                                note="valid where the period is much longer than the 5.5-yr baseline (r > ~10 au); projection factor pi/4")
    json.dump(out, open(f"{PROJ}/results/dr4_night2_accel.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "mass_limit_95"}, indent=1))
    for r_, m_, p_ in zip(rr, m_lim, out["mass_limit_95"]["period_yr"]):
        print(f"  r = {r_:5.0f} au (P ~ {p_:6.0f} yr): companions above {m_:6.3f} Msun excluded (95 %)")


if __name__ == "__main__":
    main()
