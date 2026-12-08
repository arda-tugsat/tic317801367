"""EXPLORATORY (2026-12-04, after the DR4 release; NOT pre-registered): what do Gaia's two in-transit visits of
2017-11-11 say about the transit DURATION in 2017.86?

The pre-registration (P4) expected +12.6 mmag at the flat-bottom visit (dt = -0.12 h) and "+4 to +9 mmag" at the
egress visit (dt = +1.65 h), i.e. a transit as long as in TESS (T14 = 3.74 h). The DR4 epoch photometry shows
+13.3 mmag at the first visit and -0.8 +- 1.4 mmag (G), +1.3 +- 3.2 (BP), +1.4 +- 2.3 (RP) at the second: the
transit was already OVER at +1.66 h. Here: likelihood of the two visits as a function of the impact parameter b (at
fixed a/R* = 18.85, k = 0.1074), with the mid-time free inside its prior (linear ephemeris +- 3.4 min, plus the light
travel time across the DR4 outer orbit, computed, plus the 5.4-min O-C scatter of TESS as an extra allowance).
Then: b(2017.86) compared with the TESS trend b(t) from night2_tdv.py.
"""
import glob, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N
import run_day_one as R

LIVE = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live"
PROJ = N.PROJ
AR, K = 18.85, 0.10736
LD = {"G": (0.33, 0.27), "BP": (0.45, 0.24), "RP": (0.24, 0.30)}      # quadratic LD, F6V, rough band values
J2017_5 = 2451545.0 + 17.5 * 365.25
NODE_SIGN = -1.0


def ltte_days(bjd):
    rep = json.load(open(f"{LIVE}/report/report.json"))["B"]["kep"]
    P_o, e, M0, w = rep["P_d"], rep["e"], rep["M0"], np.radians(rep["omega_deg"])
    M3, Mtot = 0.2714, 1.25 + 0.1065 + 0.2714
    M = M0 + 2 * np.pi * (np.atleast_1d(bjd) - J2017_5) / P_o
    E = M.copy()
    for _ in range(60):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    a1 = M3 / Mtot * (Mtot * (P_o / 365.25) ** 2) ** (1 / 3)
    # NODE_SIGN = -1: the radial velocities reject the catalogue node (S = +1) against its mirror (S = -1) with
    # delta chi2 = 22.5 (night2_rv.py; pointed out by the referee). Version 1 of this script used +1.
    return NODE_SIGN * a1 * (1 - e * np.cos(E)) * np.sin(nu + w) * np.sin(np.radians(rep["i_deg"])) * 499.004784 / 86400.0


def model_mmag(dt_d, b, band):
    import batman
    pm = batman.TransitParams()
    pm.t0, pm.per, pm.rp, pm.a, pm.ecc, pm.w = 0.0, N.P_B, K, AR, 0.0, 90.0
    pm.inc = np.degrees(np.arccos(b / AR)); pm.u, pm.limb_dark = list(LD[band]), "quadratic"
    f = batman.TransitModel(pm, np.atleast_1d(dt_d).astype(float)).light_curve(pm)
    return -2.5e3 * np.log10(f)


def main():
    rep = json.load(open(f"{LIVE}/report/report.json"))
    D = rep["D"]
    pts = []
    for band in ("G", "BP", "RP"):
        for p in D[band]["in_transit"]:
            pts.append(dict(band=band, bjd=p["bjd_tdb"], dt_h=p["dt_h"], dmag=p["dmag_mmag"], sig=D[band]["oot_robust_sd_mmag"]))
    lt = float(ltte_days(np.array([pts[0]["bjd"]]))[0])
    # LTTE relative to the mean over the TESS epochs that fixed the ephemeris (the ephemeris absorbs the mean)
    import csv
    tc = np.array([float(r["tc_bjd_tdb"]) for r in csv.DictReader(open(f"{PROJ}/paper/data/transit_times.csv"))])
    lt_rel = lt - float(np.mean(ltte_days(tc)))
    sig_t = np.sqrt(3.4 ** 2 + 5.4 ** 2) / 1440           # ephemeris + an allowance equal to the whole TESS O-C scatter
    bgrid = np.arange(0.40, 1.12, 0.005)
    sgrid = np.linspace(-4 * sig_t, 4 * sig_t, 161)
    lnL = np.zeros((len(bgrid), len(sgrid)))
    for i, b in enumerate(bgrid):
        for j, s in enumerate(sgrid):
            l = -0.5 * (s / sig_t) ** 2
            for p in pts:
                m = model_mmag(p["dt_h"] / 24 - lt_rel - s, b, p["band"])[0]
                l += -0.5 * ((p["dmag"] - m) / p["sig"]) ** 2
            lnL[i, j] = l
    Lb = np.log(np.sum(np.exp(lnL - lnL.max()), axis=1)); Lb -= Lb.max()
    post = np.exp(Lb); post /= post.sum()
    cdf = np.cumsum(post)
    q = [float(np.interp(x, cdf, bgrid)) for x in (0.025, 0.16, 0.5, 0.84, 0.975)]
    # TESS trend (night2_tdv): T14(t) -> b(t) at fixed a/R*
    tdv = json.load(open(f"{PROJ}/results/dr4_night2_tdv.json"))
    tr = tdv["trend_all"]; dTdb = tdv["dT14_db_min"]
    yr_g = 2000.0 + (pts[0]["bjd"] - 2451545.0) / 365.25
    T_pred = tr["T14_at_x0_h"] + tr["slope_min_per_yr"] / 60 * (yr_g - tr["x0"])
    sT_pred = abs(tr["sigma_min_per_yr"] / 60 * (yr_g - tr["x0"]))
    # b for that T14
    bb = np.linspace(0.3, 1.1, 801); TT = N.t14_of(bb, AR)
    b_pred = float(np.interp(T_pred, TT[::-1], bb[::-1])); b_pred_hi = float(np.interp(T_pred - sT_pred, TT[::-1], bb[::-1])); b_pred_lo = float(np.interp(T_pred + sT_pred, TT[::-1], bb[::-1]))
    # b of the mean TESS transit (2024.9) and the likelihood ratio Gaia(b_2017 = b_TESS_mean) vs best
    b_tess = float(np.interp(tr["T14_at_x0_h"], TT[::-1], bb[::-1]))
    out = dict(points=pts, ltte_rel_min=lt_rel * 1440, sigma_t_min=sig_t * 1440, b_2017_q=q, year=yr_g,
               T14_2017_from_b_q_h=[float(N.t14_of(x, AR)) for x in q],
               tess_trend_extrapolation=dict(T14_h=float(T_pred), sigma_h=float(sT_pred), b=b_pred, b_range=[b_pred_lo, b_pred_hi]),
               b_tess_mean=b_tess, dlnL_if_no_change=float(np.interp(b_tess, bgrid, Lb)),
               dlnL_at_trend_prediction=float(np.interp(b_pred, bgrid, Lb)),
               pred_egress_mmag_if_no_change=float(model_mmag(1.66 / 24 - lt_rel, b_tess, "G")[0]),
               pred_egress_mmag_at_trend=float(model_mmag(1.66 / 24 - lt_rel, b_pred, "G")[0]))
    json.dump(out, open(f"{PROJ}/results/dr4_night2_gaia_transit.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "points"}, indent=1, default=float))
    for p in pts:
        print(f"  {p['band']:2s} dt {p['dt_h']:+.2f} h: {p['dmag']:+.1f} +- {p['sig']:.1f} mmag;  model(b_TESS mean {b_tess:.2f}) "
              f"{model_mmag(p['dt_h'] / 24 - lt_rel, b_tess, p['band'])[0]:+.1f};  model(b_2017 median {q[2]:.2f}) {model_mmag(p['dt_h'] / 24 - lt_rel, q[2], p['band'])[0]:+.1f}")


if __name__ == "__main__":
    main()
