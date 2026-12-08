"""EXPLORATORY (2026-12-04, third referee round; NOT pre-registered). Version 4.

Version 3 (kept as night3_gaia_transit_v3_typical_error_for_all_epochs.py, with its output) gave every epoch the robust scatter
of its band (1.37 mmag in G), as the frozen script does. The third science referee found that the catalogue error of the
egress epoch is 2.33 mmag and that one of its eight CCD fluxes is 16 mmag brighter than the other seven; I reproduced both
(night3_gaia_egress_point.py). Version 4:
  - each point has its own error: the catalogue error and, in quadrature, the additional scatter of its band (the "floor"
    that gives the out-of-transit epochs unit scatter);
  - variants: the errors of version 3; the egress G point replaced by the mean of the seven CCDs that agree; no egress G point;
  - the range of the likelihood ratio is taken over the ratios averaged over the fits only (version 3 mixed in two
    un-averaged ones).
Text of version 3 follows.
What do Gaia's two visits during the transit of 2017-11-11 say about the transit at that date, and how does that compare
with the drift of the impact parameter measured in the TESS data?

Version 2 (kept as night3_gaia_transit_v2_null_at_drift_geometry.py, with its output) had three faults that the second science
referee found; I reproduced each from his description before changing the code:
  1. "No change" was the geometry of the DRIFT fit at its reference epoch. It must be the fit with a constant geometry.
     Here: the constant-geometry fit of the same reduction (results/dr4_night3_joint_cov.json).
  2. The light-travel time on the outer orbit was taken relative to its MEAN at the 18 TESS epochs. The linear ephemeris
     also absorbed its slope. Here: relative to the straight line fitted to the light-travel term at the TESS epochs
     (weights from the timing errors), extrapolated to the Gaia epoch. The old convention is kept as a variant.
  3. a/R* was held fixed. Here both hypotheses are averaged over the covariance of their fit (a/R*, b and, for the drift, db/dt
     together; covariance inflated by the factor from the artificial transit trains).
Also new: the posterior of the transit DURATION in 2017 (what two visits can measure; flat in b, a/R* from Kepler's third
law, 17.7 +- 1.0), and three sets of limb-darkening coefficients (the nominal ones are rough band values).
Likelihood: six points (G, BP, RP at two visits) against a batman model, mid-time free inside its prior (ephemeris 3.4 min
plus the 5.4-min scatter of the TESS transit times).
Output: results/dr4_night3_gaia_transit.json
"""
import csv, json, os, sys
import numpy as np
import batman

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N

LIVE = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live"
PROJ = N.PROJ
K = float(json.load(open(f"{PROJ}/paper/data/fitF_317801367.json"))["k"][1])
LD0 = {"G": (0.33, 0.27), "BP": (0.45, 0.24), "RP": (0.24, 0.30)}     # quadratic limb darkening, F6V, rough band values
J2017_5 = 2451545.0 + 17.5 * 365.25
NODE_SIGN = -1.0                                                       # the velocities reject the other node
REP = json.load(open(f"{LIVE}/report_run2_controls/report.json"))
MAS = json.load(open(f"{PROJ}/results/dr4_night3_masses.json"))
TG = np.linspace(-0.30, 0.30, 2401)
BG = np.round(np.arange(0.30, 1.105, 0.01), 3); AG_ = np.arange(12.0, 28.01, 0.5)


def ltte_days(bjd, M3, Min):
    kp = REP["B"]["kep"]; P_o, e, M0, w = kp["P_d"], kp["e"], kp["M0"], np.radians(kp["omega_deg"])
    Mtot = Min + M3; M = M0 + 2 * np.pi * (np.atleast_1d(bjd) - J2017_5) / P_o; E = M.copy()
    for _ in range(60):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    a1 = M3 / Mtot * (Mtot * (P_o / 365.25) ** 2) ** (1 / 3)
    return NODE_SIGN * a1 * (1 - e * np.cos(E)) * np.sin(nu + w) * np.sin(np.radians(kp["i_deg"])) * 499.004784 / 86400.0


def curve(b, band, AR, LD):
    pm = batman.TransitParams(); pm.t0, pm.per, pm.rp, pm.a, pm.ecc, pm.w = 0.0, N.P_B, K, AR, 0.0, 90.0
    pm.inc = np.degrees(np.arccos(min(b / AR, 1.0))); pm.u, pm.limb_dark = list(LD[band]), "quadratic"
    return -2.5e3 * np.log10(batman.TransitModel(pm, TG).light_curve(pm))


def like_grid(pts, lt_rel, sig_t, LD, dt_eg_h):
    """ln of the likelihood of the six points on the grid (b, a/R*), mid-time marginalised; and the G model at the second visit"""
    sgrid = np.linspace(-4 * sig_t, 4 * sig_t, 121); ws = np.exp(-0.5 * (sgrid / sig_t) ** 2); ws /= ws.sum()
    lnL = np.zeros((len(BG), len(AG_))); eg = np.zeros_like(lnL); t14 = np.zeros_like(lnL)
    for i, b in enumerate(BG):
        for j, a in enumerate(AG_):
            cv = {band: curve(b, band, a, LD) for band in LD}; l = np.zeros(len(sgrid))
            for p in pts:
                l += -0.5 * ((p["dmag"] - np.interp(p["dt_h"] / 24 - lt_rel - sgrid, TG, cv[p["band"]])) / p["sig"]) ** 2
            lnL[i, j] = np.log(np.sum(ws * np.exp(l - l.max()))) + l.max()
            eg[i, j] = np.interp(dt_eg_h / 24 - lt_rel, TG, cv["G"]); t14[i, j] = N.t14_of(b, a) if b < 1 + K else 0.0
    return lnL, eg, t14


def interp2(F, b, a):
    """bilinear interpolation of a grid quantity at arrays (b, a); points outside the grid are clipped to its edge"""
    b = np.clip(b, BG[0], BG[-1] - 1e-9); a = np.clip(a, AG_[0], AG_[-1] - 1e-9)
    i = np.clip(np.searchsorted(BG, b) - 1, 0, len(BG) - 2); j = np.clip(np.searchsorted(AG_, a) - 1, 0, len(AG_) - 2)
    u = (b - BG[i]) / (BG[i + 1] - BG[i]); v = (a - AG_[j]) / (AG_[j + 1] - AG_[j])
    return (1 - u) * (1 - v) * F[i, j] + u * (1 - v) * F[i + 1, j] + (1 - u) * v * F[i, j + 1] + u * v * F[i + 1, j + 1]


def main():
    D = REP["D"]; pts = []; EGP = json.load(open(f"{PROJ}/results/dr4_night3_gaia_egress_point.json"))
    for band in ("G", "BP", "RP"):
        for p, q_ in zip(D[band]["in_transit"], EGP["bands"][band]["in_transit"]):
            assert abs(p["bjd_tdb"] - q_["bjd_tdb"]) < 1e-6 and abs(p["dmag_mmag"] - q_["dmag_mmag"]) < 1e-6
            pts.append(dict(band=band, bjd=p["bjd_tdb"], dt_h=p["dt_h"], dmag=p["dmag_mmag"], sig=q_["error_with_floor_mmag"], sig_catalogue=q_["catalogue_error_mmag"], sig_typical=D[band]["oot_robust_sd_mmag"]))
    assert pts[1]["band"] == "G" and pts[1]["dt_h"] > 1.0; DT_EG = pts[1]["dt_h"]; EG_OBS, EG_SIG = pts[1]["dmag"], pts[1]["sig"]
    M3 = float(MAS["branches"]["corr"]["M_B_dark"][2]); Min = float(MAS["branches"]["corr"]["M_in"][2])
    rows = list(csv.DictReader(open(f"{PROJ}/paper/data/transit_times.csv")))
    tc = np.array([float(r["tc_bjd_tdb"]) for r in rows]); E = np.array([float(r["epoch"]) for r in rows]); sg = np.array([float(r["sigma_min_formal"]) for r in rows])
    lt = ltte_days(tc, M3, Min); EG = float(np.round((pts[0]["bjd"] - tc[0]) / N.P_B + E[0])); ltG = float(ltte_days(np.array([pts[0]["bjd"]]), M3, Min)[0])
    cf = np.polyfit(E, lt, 1, w=1 / sg)
    lt_line = ltG - float(np.polyval(cf, EG)); lt_mean = ltG - float(np.mean(lt))
    sig_t = np.sqrt(3.4 ** 2 + 5.4 ** 2) / 1440; yr_g = 2000.0 + (pts[0]["bjd"] - 2451545.0) / 365.25
    jc = json.load(open(f"{PROJ}/results/dr4_night3_joint_cov.json"))["modes"]; ecc = json.load(open(f"{PROJ}/results/dr4_night3_ecc.json"))
    ARK, ARKE = ecc["branches"]["R* = 1.352 (741 pc)"]["aR_kepler"]; fitF = json.load(open(f"{PROJ}/paper/data/fitF_317801367.json"))
    out = dict(version=4, points=pts, epoch_of_gaia_transit=EG, ltte_rel_line_min=lt_line * 1440, ltte_rel_mean_min=lt_mean * 1440, sigma_t_min=sig_t * 1440, year=yr_g, M3=M3, M_in=Min, k=K, modes={}, variants={})
    print(f"Gaia transit: epoch {EG:.0f}, {yr_g:.2f}; light-time term relative to the fitted line {lt_line * 1440:+.2f} min (relative to the mean {lt_mean * 1440:+.2f} min)")
    rng = np.random.default_rng(8); ND = 20000

    def analyse(lnL, eg, t14, tag):
        res = {}
        for mode in ("harm", "pre"):
            m = jc[mode]; dt = yr_g - m["t_ref"]; f2 = m["inflation"] ** 2
            dc = m["constant"]; xc = rng.multivariate_normal([dc["aR"], dc["b0"]], np.array(dc["cov_formal"]) * f2, ND)
            dd = m["drift"]; xd = rng.multivariate_normal([dd["aR"], dd["b0"], m["bdot_calibrated"][0]], np.array(dd["cov_formal"]) * f2, ND)
            okc = (xc[:, 0] > AG_[0]) & (xc[:, 0] < AG_[-1]) & (xc[:, 1] > 0.3) & (xc[:, 1] < 1.1); bd_ = xd[:, 1] + xd[:, 2] * dt
            okd = (xd[:, 0] > AG_[0]) & (xd[:, 0] < AG_[-1]) & (xd[:, 1] > 0.3) & (xd[:, 1] < 1.1) & (bd_ > 0.3) & (bd_ < 1.1)
            ref = lnL.max(); Lc = np.exp(interp2(lnL, xc[okc, 1], xc[okc, 0]) - ref); Ld = np.exp(interp2(lnL, bd_[okd], xd[okd, 0]) - ref)
            b_pred = dd["b0"] + m["bdot_calibrated"][0] * dt
            Lc0 = float(np.exp(interp2(lnL, np.array([dc["b0"]]), np.array([dc["aR"]]))[0] - ref)); Ld0 = float(np.exp(interp2(lnL, np.array([b_pred]), np.array([dd["aR"]]))[0] - ref))
            LT3 = float(np.exp(interp2(lnL, np.array([fitF["b"][1]]), np.array([fitF["aR"][1]]))[0] - ref))
            egc = interp2(eg, xc[okc, 1], xc[okc, 0]); egd = interp2(eg, bd_[okd], xd[okd, 0]); tc_ = interp2(t14, xc[okc, 1], xc[okc, 0]); td_ = interp2(t14, bd_[okd], xd[okd, 0])
            q = lambda x: [float(v) for v in np.percentile(x, [16, 50, 84])]
            res[mode] = dict(LR_averaged=float(Ld.mean() / Lc.mean()), LR_central=Ld0 / Lc0, LR_central_vs_table3_geometry=Ld0 / LT3, frac_draws_used=[float(okc.mean()), float(okd.mean())],
                             b_pred_2017=[float(b_pred), float(np.std(bd_[okd]))], egress_const_mmag=q(egc), egress_drift_mmag=q(egd), egress_const_central=float(interp2(eg, np.array([dc["b0"]]), np.array([dc["aR"]]))[0]),
                             egress_drift_central=float(interp2(eg, np.array([b_pred]), np.array([dd["aR"]]))[0]), T14_const_h=q(tc_), T14_drift_2017_h=q(td_),
                             z_egress_const=float((EG_OBS - interp2(eg, np.array([dc["b0"]]), np.array([dc["aR"]]))[0]) / EG_SIG),
                             z_egress_const_typical_error=float((EG_OBS - interp2(eg, np.array([dc["b0"]]), np.array([dc["aR"]]))[0]) / pts[1]["sig_typical"]))
            r_ = res[mode]
            print(f"  [{tag}] {mode}: LR drift/constant = {r_['LR_averaged']:.2f} averaged over both fits ({r_['LR_central']:.2f} at the central values; {r_['LR_central_vs_table3_geometry']:.2f} against the geometry of the transit table); "
                  f"egress model {r_['egress_const_central']:+.2f} mmag constant ({r_['egress_const_mmag'][0]:+.2f} to {r_['egress_const_mmag'][2]:+.2f}), {r_['egress_drift_central']:+.2f} with the drift ({r_['egress_drift_mmag'][0]:+.2f} to {r_['egress_drift_mmag'][2]:+.2f}); "
                  f"T14 {r_['T14_const_h'][1]:.2f} h constant, {r_['T14_drift_2017_h'][1]:.2f} h ({r_['T14_drift_2017_h'][0]:.2f}-{r_['T14_drift_2017_h'][2]:.2f}) predicted for 2017")
        # what the two visits measure by themselves: duration in 2017 (flat in b, a/R* from Kepler's third law)
        W = np.exp(lnL - lnL.max()) * np.exp(-0.5 * ((AG_[None, :] - ARK) / ARKE) ** 2) * (BG[:, None] < 1 + K)
        o = np.argsort(t14.ravel()); cdf = np.cumsum(W.ravel()[o]); cdf /= cdf[-1]; tq = [float(np.interp(x, cdf, t14.ravel()[o])) for x in (0.025, 0.16, 0.5, 0.84, 0.975)]
        wb = W.sum(axis=1); cb = np.cumsum(wb) / wb.sum(); bq = [float(np.interp(x, cb, BG)) for x in (0.025, 0.16, 0.5, 0.84, 0.975)]
        res["T14_2017_h_q"] = tq; res["b_2017_q"] = bq
        print(f"  [{tag}] duration in 2017 from the two visits: {tq[2]:.2f} h ({tq[1]:.2f}-{tq[3]:.2f}; 95 %: {tq[0]:.2f}-{tq[4]:.2f}); impact parameter {bq[2]:.2f} ({bq[1]:.2f}-{bq[3]:.2f})")
        return res

    g0 = like_grid(pts, lt_line, sig_t, LD0, DT_EG); out["modes"] = analyse(*g0, "adopted")
    out["variants"]["light time relative to the mean (version 2)"] = analyse(*like_grid(pts, lt_mean, sig_t, LD0, DT_EG), "light time vs mean")
    for nm, du in (("limb darkening u1 + 0.1", 0.1), ("limb darkening u1 - 0.1", -0.1)):
        LD = {b_: (u[0] + du, u[1]) for b_, u in LD0.items()}; out["variants"][nm] = analyse(*like_grid(pts, lt_line, sig_t, LD, DT_EG), nm)
    out["variants"]["mid-time prior twice as wide"] = analyse(*like_grid(pts, lt_line, 2 * sig_t, LD0, DT_EG), "sigma_t x2")
    # the error and the value of the egress point (third referee round)
    p_typ = [dict(p, sig=p["sig_typical"]) for p in pts]; out["variants"]["every epoch with the scatter of its band (version 3)"] = analyse(*like_grid(p_typ, lt_line, sig_t, LD0, DT_EG), "typical errors")
    p_cat = [dict(p, sig=(p["sig_catalogue"] if (i_ == 1) else p["sig"])) for i_, p in enumerate(pts)]; out["variants"]["egress G point with its catalogue error alone"] = analyse(*like_grid(p_cat, lt_line, sig_t, LD0, DT_EG), "catalogue error")
    cq = EGP["ccd"]["egress"]; fl = EGP["bands"]["G"]["floor_mmag"]
    p_ccd = [dict(p) for p in pts]; p_ccd[1].update(dmag=cq["mean_without_most_deviant_mmag"], sig=float(np.hypot(cq["sem_without_most_deviant_mmag"], fl)))
    out["variants"]["egress G point from the seven CCDs that agree"] = analyse(*like_grid(p_ccd, lt_line, sig_t, LD0, DT_EG), "seven CCDs"); out["egress_seven_ccd"] = dict(dmag=p_ccd[1]["dmag"], sig=p_ccd[1]["sig"])
    p_med = [dict(p) for p in pts]; p_med[1].update(dmag=cq["median_mmag"]); out["variants"]["egress G point: median of the eight CCDs"] = analyse(*like_grid(p_med, lt_line, sig_t, LD0, DT_EG), "CCD median")
    p_no = [p for i_, p in enumerate(pts) if i_ != 1]; out["variants"]["without the egress G point"] = analyse(*like_grid(p_no, lt_line, sig_t, LD0, DT_EG), "no egress G point")
    allr = [out["modes"][m_]["LR_averaged"] for m_ in ("harm", "pre")] + [v[m_]["LR_averaged"] for v in out["variants"].values() for m_ in ("harm", "pre")]
    out["LR_range"] = [float(min(allr)), float(max(allr))]; out["LR_range_averaged_adopted"] = sorted(out["modes"][m_]["LR_averaged"] for m_ in ("harm", "pre"))
    own = [nm for nm in out["variants"] if "version 3" not in nm]
    allo = [out["modes"][m_]["LR_averaged"] for m_ in ("harm", "pre")] + [out["variants"][nm][m_]["LR_averaged"] for nm in own for m_ in ("harm", "pre")]
    out["LR_range_own_errors"] = [float(min(allo)), float(max(allo))]
    out["egress"] = dict(dmag=EG_OBS, sig=EG_SIG, sig_catalogue=pts[1]["sig_catalogue"], sig_typical=pts[1]["sig_typical"])
    print(f"range of the likelihood ratio (averaged over the fits) over all variants: {min(allr):.2f} to {max(allr):.2f}; without the variant that uses the errors of version 3: {min(allo):.2f} to {max(allo):.2f}")
    json.dump(out, open(f"{PROJ}/results/dr4_night3_gaia_transit.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
