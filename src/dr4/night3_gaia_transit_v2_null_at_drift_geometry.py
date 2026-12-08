"""EXPLORATORY (2026-12-04, NOT pre-registered). What do Gaia's two visits during the transit of 2017-11-11 say about
the impact parameter at that date, and how does that compare with the drift measured in the TESS data?

Version 2 of night2_gaia_transit.py (kept, with its output dr4_night2_gaia_transit.json). Changes, after the referees' reports:
  - the TESS trend is the calibrated joint fit of the uniform reduction (dr4_night2_tdv_uniform.json, both treatments of the
    red dwarf's modulation), not the single-transit trend of the superseded reduction (dr4_night2_tdv.json);
  - "no change" means the impact parameter of that joint fit at its reference epoch;
  - the frozen report is the pre-registered run with controls; the masses are the adopted ones;
  - the likelihood ratio is also averaged over the uncertainty of the predicted impact parameter.
Likelihood: the six points (G, BP, RP at two visits) against a batman model at fixed a/R* and k, with the mid-time free
inside its prior (ephemeris 3.4 min, plus the 5.4-min scatter of the TESS transit times as an allowance) and the
light-travel time on the outer orbit included (node chosen by the velocities).
Output: results/dr4_night3_gaia_transit.json
"""
import csv, json, os, sys
import numpy as np
import batman

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N

LIVE = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live"
PROJ = N.PROJ
K = 0.10736
LD = {"G": (0.33, 0.27), "BP": (0.45, 0.24), "RP": (0.24, 0.30)}      # quadratic limb darkening, F6V, rough band values (as in version 1)
J2017_5 = 2451545.0 + 17.5 * 365.25
NODE_SIGN = -1.0                                                       # the velocities reject the other node (delta chi2 = 21.9)
REP = json.load(open(f"{LIVE}/report_run2_controls/report.json"))
ALT = json.load(open(f"{PROJ}/results/dr4_night3_alternatives.json"))


def ltte_days(bjd, M3, Min):
    kp = REP["B"]["kep"]; P_o, e, M0, w = kp["P_d"], kp["e"], kp["M0"], np.radians(kp["omega_deg"])
    Mtot = Min + M3; M = M0 + 2 * np.pi * (np.atleast_1d(bjd) - J2017_5) / P_o; E = M.copy()
    for _ in range(60):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    a1 = M3 / Mtot * (Mtot * (P_o / 365.25) ** 2) ** (1 / 3)
    return NODE_SIGN * a1 * (1 - e * np.cos(E)) * np.sin(nu + w) * np.sin(np.radians(kp["i_deg"])) * 499.004784 / 86400.0


TG = np.linspace(-0.30, 0.30, 4001)


def curve(b, band, AR):
    pm = batman.TransitParams(); pm.t0, pm.per, pm.rp, pm.a, pm.ecc, pm.w = 0.0, N.P_B, K, AR, 0.0, 90.0
    pm.inc = np.degrees(np.arccos(b / AR)); pm.u, pm.limb_dark = list(LD[band]), "quadratic"
    return -2.5e3 * np.log10(batman.TransitModel(pm, TG).light_curve(pm))


def main():
    D = REP["D"]; pts = []
    for band in ("G", "BP", "RP"):
        for p in D[band]["in_transit"]:
            pts.append(dict(band=band, bjd=p["bjd_tdb"], dt_h=p["dt_h"], dmag=p["dmag_mmag"], sig=D[band]["oot_robust_sd_mmag"]))
    M3 = float(ALT["dark_solution_Msun"]); Min = 1.25 + 0.102; assert 0.25 < M3 < 0.28
    tc = np.array([float(r["tc_bjd_tdb"]) for r in csv.DictReader(open(f"{PROJ}/paper/data/transit_times.csv"))])
    lt_rel = float(ltte_days(np.array([pts[0]["bjd"]]), M3, Min)[0]) - float(np.mean(ltte_days(tc, M3, Min)))
    sig_t = np.sqrt(3.4 ** 2 + 5.4 ** 2) / 1440
    yr_g = 2000.0 + (pts[0]["bjd"] - 2451545.0) / 365.25
    uni = json.load(open(f"{PROJ}/results/dr4_night2_tdv_uniform.json"))["modes"]
    bgrid = np.arange(0.40, 1.12, 0.005); sgrid = np.linspace(-4 * sig_t, 4 * sig_t, 161)
    out = dict(points=pts, ltte_rel_min=lt_rel * 1440, sigma_t_min=sig_t * 1440, year=yr_g, M3=M3, modes={})
    for mode in ("harm", "pre"):
        U = uni[mode]; AR, b0, tref = U["real"]["aR"], U["real"]["b0"], U["real"]["t_ref"]; bd, sbd = U["bdot_calibrated"]
        lnL = np.zeros((len(bgrid), len(sgrid)))
        for i, b in enumerate(bgrid):
            cv = {band: curve(b, band, AR) for band in LD}
            for j, s in enumerate(sgrid):
                l = -0.5 * (s / sig_t) ** 2
                for p in pts:
                    l += -0.5 * ((p["dmag"] - np.interp(p["dt_h"] / 24 - lt_rel - s, TG, cv[p["band"]])) / p["sig"]) ** 2
                lnL[i, j] = l
        Lb = np.log(np.sum(np.exp(lnL - lnL.max()), axis=1)); Lb -= Lb.max()
        post = np.exp(Lb); post /= post.sum(); cdf = np.cumsum(post)
        q = [float(np.interp(x, cdf, bgrid)) for x in (0.025, 0.16, 0.5, 0.84, 0.975)]
        b_pred = b0 + bd * (yr_g - tref); sb = abs(sbd * (yr_g - tref))
        w = np.exp(-0.5 * ((bgrid - b_pred) / sb) ** 2); w /= w.sum()
        L_pred_avg = float(np.sum(w * np.exp(Lb))); L_nochange = float(np.exp(np.interp(b0, bgrid, Lb))); L_pred = float(np.exp(np.interp(b_pred, bgrid, Lb)))
        eg = lambda b: float(np.interp(1.66 / 24 - lt_rel, TG, curve(b, "G", AR)))
        out["modes"][mode] = dict(aR=AR, b_tess=b0, t_ref=tref, bdot=[bd, sbd], b_2017_q=q, b_pred_2017=[float(b_pred), float(sb)],
                                  LR_trend_vs_nochange=L_pred / L_nochange, LR_trend_vs_nochange_averaged=L_pred_avg / L_nochange,
                                  dlnL_if_no_change=float(np.log(L_nochange)), dlnL_at_trend_prediction=float(np.log(L_pred)),
                                  pred_egress_mmag_if_no_change=eg(b0), pred_egress_mmag_at_trend=eg(b_pred),
                                  pred_flat_mmag_if_no_change=float(np.interp(pts[0]["dt_h"] / 24 - lt_rel, TG, curve(b0, "G", AR))))
        m_ = out["modes"][mode]
        print(f"{mode}: b(TESS, {tref:.1f}) = {b0:.3f}; b(2017.86) from Gaia = {q[2]:.2f} ({q[1]:.2f}-{q[3]:.2f}); predicted by the drift {b_pred:.3f} +- {sb:.3f}; "
              f"LR drift/no change = {m_['LR_trend_vs_nochange']:.2f} (averaged over the drift error {m_['LR_trend_vs_nochange_averaged']:.2f}); "
              f"egress model {m_['pred_egress_mmag_if_no_change']:+.2f} mmag without change, {m_['pred_egress_mmag_at_trend']:+.2f} with the drift; observed {pts[1]['dmag']:+.2f} +- {pts[1]['sig']:.2f}")
    json.dump(out, open(f"{PROJ}/results/dr4_night3_gaia_transit.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
