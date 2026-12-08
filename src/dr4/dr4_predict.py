"""Pre-registered predictions for Gaia DR4 epoch astrometry of TIC 317801367, written before the data exist.

Inputs
  * companion posterior of paper v3.2 (scenario_v31.py, 4 seeds), dumped with scenario_v31_dump.py:
    exo-hunt/dr4/posterior_s{11,22,33,20261130}.npz  (photocentre orbit: alpha [mas], P, e, omega, Omega, i, phase)
  * Gaia scanning law for the target (GOST), DR4 window 2014-07-25 .. 2020-01-20 (140 FoV transits)
  * empirical DR4 noise model from the pre-release (noise_calib.py): per-CCD formal errors are right (k = 1.015),
    per-transit correlated term s_tr = 0.015 mas; per-CCD sigma at G = 13.07 interpolated between the pre-release
    stars at G = 11.9 (0.088 mas) and G = 14.0 (0.143 mas)  ->  0.113 mas.
Outputs (results/dr4_predictions.json)
  H1 (companion real, posterior-weighted): distributions of the DR4 single-star UWE ('RUWE' proxy), Delta-chi2 and
     Delta-BIC of acceleration / jerk / Keplerian models against 5p, fraction detected, fraction preferring an orbit.
  H0 (no companion): the same statistics under noise only -> false-alarm thresholds.
  b-wobble: significance of the 11.6-d photocentre wobble (phase fixed by TESS, orientation free) for b = 0.112 Msun
     on top of the outer model, and for b = planet (null).
Pessimistic variant: per-transit noise inflated to the DR3-like 0.092 mas used in the paper's scenario model.
"""
import csv, json, sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit("\\", 1)[0] if "\\" in __file__ else ".")
from astrofit import Fitter, base_columns, orbit_columns, wls, bic, campbell
import pandas as pd

PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
DR4 = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4"
SEEDS = [11, 22, 33, 20261130]
J2016, J2017_5 = 2457389.0, 2451545.0 + 17.5 * 365.25
T_DR4 = (2456863.9375, 2458869.4167)          # 2014-07-25 10:30 UTC .. 2020-01-20 22:00 UTC (JD)
P_B, T0_B = 11.6245058, 2458475.81296
SIG_CCD = float(np.exp(np.interp(13.07, [11.91, 14.01], np.log([0.088, 0.143]))))
K_WHITE, S_TR = 1.015, 0.015
N_CCD = 9
KEEP = 0.92                                    # DR3 matched 59 of 64 forecast transits
rng = np.random.default_rng(20261201)


def kepler(Mn, e):
    E = Mn + e * np.sin(Mn)
    for _ in range(30):
        E = E - (E - e * np.sin(E) - Mn) / (1 - e * np.cos(E))
    return E


def orbit_xy(t, P_yr, e, w, Om, inc, ph0, a):
    """Photocentre offset (dra*, ddec) in mas: identical convention to scenario_v31.orbit_xyz."""
    Mn = 2 * np.pi * (((t - J2016) / 365.25) / P_yr + ph0)
    E = kepler(np.mod(Mn, 2 * np.pi), e)
    X = np.cos(E) - e; Y = np.sqrt(1 - e ** 2) * np.sin(E)
    cw, sw, cO, sO, ci = np.cos(w), np.sin(w), np.cos(Om), np.sin(Om), np.cos(inc)
    A = a * (cw * cO - sw * sO * ci); B = a * (cw * sO + sw * cO * ci)
    F = a * (-sw * cO - cw * sO * ci); G = a * (-sw * sO + cw * cO * ci)
    return B * X + G * Y, A * X + F * Y


def read_gost():
    rows = list(csv.reader(open(f"{PROJ}/data/gost/gost_target.csv", encoding="utf-8")))
    h = [x.strip() for x in rows[0]]
    it, ip, iff = (h.index(k) for k in ("ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]", "scanAngle[rad]", "parallaxFactorAlongScan"))
    t = np.array([float(r[it]) for r in rows[1:]]); psi = np.array([float(r[ip]) for r in rows[1:]]); pf = np.array([float(r[iff]) for r in rows[1:]])
    m = (t >= T_DR4[0]) & (t <= T_DR4[1])
    return t[m], psi[m], pf[m]


T_ALL, PSI_ALL, PF_ALL = read_gost()


def epochs(rng, sig_ccd=SIG_CCD, s_tr=S_TR):
    keep = rng.random(len(T_ALL)) < KEEP
    t, psi, pf = T_ALL[keep], PSI_ALL[keep], PF_ALL[keep]
    nt = len(t)
    tt = np.repeat(t, N_CCD); ss = np.repeat(np.sin(psi), N_CCD); cc = np.repeat(np.cos(psi), N_CCD); pp = np.repeat(pf, N_CCD)
    tid = np.repeat(np.arange(nt), N_CCD)
    sig = np.full(len(tt), sig_ccd)
    noise = rng.normal(0, K_WHITE * sig_ccd, len(tt)) + np.repeat(rng.normal(0, s_tr, nt), N_CCD)
    d = pd.DataFrame(dict(transit_id=tid, t_yr=(tt - J2017_5) / 365.25, sin_t=ss, cos_t=cc, pf=pp, sig=sig))
    return d, tt, noise


def bwobble_cols(d, tt):
    s = np.sin(2 * np.pi * (tt - T0_B) / P_B)
    return np.vstack([s * d["sin_t"].values, s * d["cos_t"].values]).T


def load_posterior():
    rows = []
    for s in SEEDS:
        z = np.load(f"{DR4}/posterior_s{s}.npz", allow_pickle=True)
        u, first, cnt = np.unique(z["idx"], return_index=True, return_counts=True)
        for j, c in zip(first, cnt):
            rows.append(dict(seed=s, w=c / len(z["idx"]), Pyr=float(z["Pyr"][j]), e=float(z["e"][j]), om=float(z["w"][j]),
                             Om=float(z["Om"][j]), inc=float(z["inc"][j]), ph0=float(z["ph0"][j]), alpha=float(z["alpha"][j]),
                             Mc=float(z["Mc"][j]), cls=str(z["cls"][j])))
    df = pd.DataFrame(rows)
    df["w"] /= df["w"].sum()
    return df


def stats_one(d, w_obs, tt, kep_truth=None, do_kep=False):
    f = Fitter(d.assign(w=w_obs), jitter=0.0, clip=1e9)
    n = len(d)
    l5 = f.fit_linear("5p"); la = f.fit_linear("accel"); lj = f.fit_linear("jerk")
    out = dict(uwe5=float(np.sqrt(l5["chi2"] / (n - 5))), dchi_acc=l5["chi2"] - la["chi2"], dchi_jerk=l5["chi2"] - lj["chi2"],
               dbic_acc=bic(l5["chi2"], 5, n) - bic(la["chi2"], 7, n), dbic_jerk=bic(l5["chi2"], 5, n) - bic(lj["chi2"], 9, n))
    # b wobble on top of the jerk model (outer orbit absorbed by a cubic if P is long) and on top of a Keplerian
    Bw = bwobble_cols(d, tt)
    lb = f.fit_linear("jerk", extra=Bw)
    out["dchi_bwob_on_jerk"] = lj["chi2"] - lb["chi2"]
    if do_kep:
        if kep_truth is not None:
            P0, e0, M00 = kep_truth
            starts = [(P0, e0, M00)]
        else:
            starts = []
        best = None
        for P in np.exp(np.linspace(np.log(150), np.log(15000), 36)):
            for e in (0.0, 0.4, 0.8):
                for M0 in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                    c, _ = f.chi2_orbit(P, e, M0)
                    if best is None or c < best[0]:
                        best = (c, (P, e, M0))
        starts.append(best[1])
        rbest = None
        for st in starts:
            r = f.refine(*st)
            if rbest is None or r["chi2"] < rbest["chi2"]:
                rbest = r
        out.update(dchi_kep=l5["chi2"] - rbest["chi2"], dbic_kep=bic(l5["chi2"], 5, n) - bic(rbest["chi2"], 12, n),
                   kep_P_d=rbest["P"], kep_e=rbest["e"])
        A, B, F_, G = rbest["fit"]["beta"][5:9]
        out["kep_a0"] = campbell(A, B, F_, G)[0]
        out["kep_vs_jerk_dbic"] = bic(lj["chi2"], 9, n) - bic(rbest["chi2"], 12, n)
        # b wobble on top of the Keplerian
        Do = orbit_columns(d, rbest["P"], rbest["e"], rbest["M0"])
        lk2 = f.fit_linear("5p", extra=np.hstack([Do, Bw]))
        out["dchi_bwob_on_kep"] = rbest["chi2"] - lk2["chi2"]
    return out


def run(variant, sig_ccd, s_tr, n_h1=1500, n_kep=220, n_h0=400):
    post = load_posterior()
    pick = rng.choice(len(post), size=n_h1, p=post["w"].values)
    a_b_star = 0.1093 * 0.112 / (1.29 + 0.112) / 0.725       # mas (12.0 uas)
    res_h1, res_h0 = [], []
    t0 = time.time()
    for k, j in enumerate(pick):
        p = post.iloc[j]
        d, tt, noise = epochs(rng, sig_ccd, s_tr)
        dra, ddec = orbit_xy(tt, p.Pyr, p.e, p.om, p.Om, p.inc, p.ph0, p.alpha)
        sig_orb = dra * d["sin_t"].values + ddec * d["cos_t"].values
        # b as a star: edge-on circular, random node orientation
        Ob = rng.uniform(0, 2 * np.pi)
        sb = a_b_star * np.sin(2 * np.pi * (tt - T0_B) / P_B)
        sig_b = sb * (np.sin(Ob) * d["sin_t"].values + np.cos(Ob) * d["cos_t"].values)
        do_kep = k < n_kep
        # truth for the Keplerian start: P [d], e, M0 at t = J2017.5
        M0 = np.mod(2 * np.pi * (((J2017_5 - J2016) / 365.25) / p.Pyr + p.ph0), 2 * np.pi)
        o = stats_one(d, sig_orb + sig_b + noise, tt, kep_truth=(p.Pyr * 365.25, p.e, M0), do_kep=do_kep)
        # same draw with b = planet (no 11.6-d wobble) -> null distribution of the b-wobble statistic
        o0 = stats_one(d, sig_orb + noise, tt, kep_truth=(p.Pyr * 365.25, p.e, M0), do_kep=do_kep)
        o.update(dchi_bwob_on_jerk_planet=o0["dchi_bwob_on_jerk"], dchi_bwob_on_kep_planet=o0.get("dchi_bwob_on_kep", np.nan),
                 alpha=p.alpha, Pyr=p.Pyr, e=p.e, Mc=p.Mc, cls=p.cls, seed=int(p.seed))
        res_h1.append(o)
        if k % 100 == 0:
            print(f"{variant} H1 {k}/{n_h1}  {time.time() - t0:.0f}s", flush=True)
    for k in range(n_h0):
        d, tt, noise = epochs(rng, sig_ccd, s_tr)
        res_h0.append(stats_one(d, noise, tt, do_kep=k < 150))
    h1 = pd.DataFrame(res_h1); h0 = pd.DataFrame(res_h0)
    q = lambda x: [float(v) for v in np.percentile(x, [2.5, 16, 50, 84, 97.5])]
    thr_jerk = float(np.percentile(h0["dbic_jerk"], 99.9)); thr_kep = float(np.percentile(h0["dbic_kep"].dropna(), 99.5))
    summ = dict(
        variant=variant, sig_ccd=sig_ccd, s_tr=s_tr, n_transits_median=int(np.median([KEEP * len(T_ALL)])),
        H1=dict(uwe5=q(h1.uwe5), dbic_jerk=q(h1.dbic_jerk), dbic_kep=q(h1.dbic_kep.dropna()),
                P_det_jerk=float(np.mean(h1.dbic_jerk > max(thr_jerk, 10))),
                P_det_kep=float(np.mean(h1.dbic_kep.dropna() > max(thr_kep, 10))),
                P_kep_preferred_over_jerk=float(np.mean(h1.kep_vs_jerk_dbic.dropna() > 10)),
                kep_P_rel_err=q(np.abs(h1.kep_P_d.dropna() / (h1.Pyr[h1.kep_P_d.notna()] * 365.25) - 1)),
                kep_a0_rel_err=q(np.abs(h1.kep_a0.dropna() / h1.alpha[h1.kep_a0.notna()] - 1)),
                P_uwe_gt_1p4=float(np.mean(h1.uwe5 > 1.4)), P_uwe_gt_2=float(np.mean(h1.uwe5 > 2.0)),
                bwob_star_on_jerk=q(h1.dchi_bwob_on_jerk), bwob_planet_on_jerk=q(h1.dchi_bwob_on_jerk_planet),
                bwob_star_on_kep=q(h1.dchi_bwob_on_kep.dropna())),
        H0=dict(uwe5=q(h0.uwe5), dbic_jerk=q(h0.dbic_jerk), dbic_kep=q(h0.dbic_kep.dropna()), thr_jerk_999=thr_jerk, thr_kep_995=thr_kep,
                bwob_on_jerk=q(h0.dchi_bwob_on_jerk)))
    # b-wobble power: fraction of star draws exceeding the 95th / 99th percentile of the planet null
    kk = h1.dchi_bwob_on_kep.notna() & h1.dchi_bwob_on_kep_planet.notna()
    summ["H1"]["bwob_planet_on_kep"] = q(h1.dchi_bwob_on_kep_planet[kk])
    for lev in (95, 99):
        thr = np.percentile(h1.dchi_bwob_on_kep_planet[kk], lev)
        summ["H1"][f"P_bwob_star_gt_planet_p{lev}"] = float(np.mean(h1.dchi_bwob_on_kep[kk] > thr))
    # likelihood-ratio view: median ln(L_star/L_planet) of the wobble statistic via kernel densities
    from scipy.stats import gaussian_kde
    ks, kp = gaussian_kde(np.log1p(h1.dchi_bwob_on_kep[kk])), gaussian_kde(np.log1p(h1.dchi_bwob_on_kep_planet[kk]))
    x_s, x_p = np.log1p(h1.dchi_bwob_on_kep[kk].values), np.log1p(h1.dchi_bwob_on_kep_planet[kk].values)
    summ["H1"]["bwob_lnLR_if_star"] = q(np.log(ks(x_s) / kp(x_s)))
    summ["H1"]["bwob_lnLR_if_planet"] = q(np.log(ks(x_p) / kp(x_p)))
    h1.to_csv(f"{DR4}/pred_h1_{variant}.csv", index=False); h0.to_csv(f"{DR4}/pred_h0_{variant}.csv", index=False)
    return summ


if __name__ == "__main__":
    variant = sys.argv[1] if len(sys.argv) > 1 else "nominal"
    if variant == "nominal":
        s = run("nominal", SIG_CCD, S_TR)
    elif variant == "pessimistic":   # per-transit sigma = 0.092 mas (DR3-like), i.e. s_tr = sqrt(0.092^2 - sig^2/9)
        s = run("pessimistic", SIG_CCD, float(np.sqrt(0.092 ** 2 - SIG_CCD ** 2 / 9)))
    else:  # quick smoke
        s = run("smoke", SIG_CCD, S_TR, n_h1=20, n_kep=5, n_h0=20)
    print(json.dumps(s, indent=1))
    path = f"{PROJ}/results/dr4_predictions_{variant}.json"
    json.dump(s, open(path, "w"), indent=1)
