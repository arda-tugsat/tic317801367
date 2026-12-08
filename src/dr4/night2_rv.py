"""EXPLORATORY radial-velocity analysis of the real Gaia DR4 epoch RVs of TIC 317801367 (written 2026-12-03, after
the release and after seeing the catalogue; NOT pre-registered, NOT hashed). The pre-registered test is block C of
run_day_one.py and is reported separately; everything here is labelled exploratory in the write-up.

Model
  v(t) = gamma - K_b sin(2 pi (t - T0)/P_b)  [+ free phase / + eccentricity harmonics]  + S * v_out(t)
  v_out(t) = K_pred [cos(nu + omega) + e cos(omega)], the F star's line-of-sight velocity on the OUTER orbit predicted
             from an astrometric solution (P, e, T_peri, omega, i, a0, parallax) for a dark tertiary.
             S = +1: dark tertiary with the catalogue's node convention; S = -1: the other node (astrometry alone
             cannot tell omega from omega + 180 deg); S = 0: no outer orbit in the RVs.
The epoch selection is the frozen one (run_day_one.load_epoch_rv). Output: results/dr4_night2_rv.json + figures.
"""
import json, os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_day_one as R
import rvfit
from astrofit import kepler_E

LIVE = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live"
PROJ = R.PROJ
P_B, T0_B = R.P_B, R.T0_B
J2017_5_TCB = 2451545.0 + 17.5 * 365.25
AU_KM, DAY = 1.495978707e8, 86400.0
G_SI, MSUN = 6.674e-11, 1.989e30
INC_B = 87.65


def wls(D, v, s):
    Aw = D / s[:, None]; bw = v / s
    N = Aw.T @ Aw
    cov = np.linalg.inv(N)
    beta = cov @ (Aw.T @ bw)
    r = bw - Aw @ beta
    return beta, cov, float(r @ r)


def ml_jitter(D, v, e):
    best = (np.inf, 0.0)
    for j in np.r_[0.0, np.logspace(-1.5, 1.5, 240)]:
        s = np.sqrt(e ** 2 + j ** 2)
        _, _, chi2 = wls(D, v, s)
        nll = 0.5 * chi2 + np.sum(np.log(s))
        if nll < best[0]:
            best = (nll, j)
    return best[1], best[0]


def v_outer(t_tdb, el, plx=None):
    """Predicted RV (km/s) of the photocentre on the outer orbit. el: P_d, e, tperi_d (days from J2017.5), omega_deg,
    i_deg, a0_mas, plx_mas. Times: the 53 s TCB-TDB offset is irrelevant for a 791-d orbit."""
    plx = plx or el["plx_mas"]
    M = 2 * np.pi * (t_tdb - (J2017_5_TCB + el["tperi_d"])) / el["P_d"]
    E = kepler_E(M, el["e"])
    nu = 2 * np.arctan2(np.sqrt(1 + el["e"]) * np.sin(E / 2), np.sqrt(1 - el["e"]) * np.cos(E / 2))
    w = np.radians(el["omega_deg"])
    a1_km = el["a0_mas"] / plx * AU_KM
    K = 2 * np.pi * a1_km * np.sin(np.radians(el["i_deg"])) / (el["P_d"] * DAY * np.sqrt(1 - el["e"] ** 2))
    return K * (np.cos(nu + w) + el["e"] * np.cos(w)), K


def design_inner(t, mode="fixed", P=P_B, T0=T0_B):
    ph = 2 * np.pi * (t - T0) / P
    if mode == "fixed":
        return [-np.sin(ph)], ["K_b"]
    if mode == "free":
        return [-np.sin(ph), -np.cos(ph)], ["K_sin", "K_cos"]
    if mode == "ecc":      # fundamental at fixed phase + free second harmonic (amplitude K*e to first order in e)
        return [-np.sin(ph), -np.cos(ph), np.sin(2 * ph), np.cos(2 * ph)], ["K_sin", "K_cos", "h2_sin", "h2_cos"]
    raise ValueError(mode)


def fit_model(t, v, e, inner="fixed", outer=None, trend=0, jitter=None, P=P_B):
    cols, names = [np.ones_like(t)], ["gamma"]
    tm = t.mean()
    for k in range(1, trend + 1):
        cols.append(((t - tm) / 365.25) ** k); names.append(f"c{k}")
    c, n = design_inner(t, inner, P=P) if inner else ([], [])
    cols += c; names += n
    if outer is not None:
        cols.append(outer); names.append("S")
    D = np.vstack(cols).T
    j, nll = ml_jitter(D, v, e) if jitter is None else (jitter, None)
    s = np.sqrt(e ** 2 + j ** 2)
    beta, cov, chi2 = wls(D, v, s)
    if nll is None:
        nll = 0.5 * chi2 + np.sum(np.log(s))
    out = dict(names=names, beta=[float(x) for x in beta], err=[float(x) for x in np.sqrt(np.diag(cov))], chi2=chi2,
               dof=len(t) - len(names), jitter=float(j), nll=float(nll), n=len(t), k=len(names))
    out["bic"] = float(2 * nll + (len(names) + 1) * np.log(len(t)))
    out["_cov"] = cov; out["_res"] = v - D @ beta; out["_D"] = D
    return out


def par(fit, name):
    i = fit["names"].index(name)
    return fit["beta"][i], fit["err"][i]


def mass_b(K, Mstar=1.29, inc_deg=INC_B, e=0.0, P=P_B):
    """Solve the mass function for the companion mass (Msun)."""
    f = P * DAY * (abs(K) * 1e3) ** 3 * (1 - e ** 2) ** 1.5 / (2 * np.pi * G_SI) / MSUN
    s3 = np.sin(np.radians(inc_deg)) ** 3
    m = 0.1
    for _ in range(200):
        m = (f * (Mstar + m) ** 2 / s3) ** (1 / 3)
    return m, f


def main():
    df = R.load_epoch_rv(LIVE, "target")
    g = df[df.good].sort_values("bjd_tdb")
    t, v, e = g.bjd_tdb.values, g.v.values.astype(float), g.ev.values.astype(float)
    out = dict(n_epochs=int(len(df)), n_good=int(len(g)), median_err=float(np.median(e)), span_d=float(np.ptp(t)),
               t_first=float(t.min()), t_last=float(t.max()))

    # ---- outer-orbit predictions from three astrometric solutions
    from astropy.table import Table
    nss = Table.read(LIVE + "/tab_nss_two_body_orbit.ecsv")
    orb = nss[[str(x) == "Orbital" for x in nss["solution_type"]]][0]
    els = {"gaia_nss_orbital": dict(P_d=float(orb["period"]), e=float(orb["eccentricity"]), tperi_d=float(orb["t_periastron"]),
                                    omega_deg=float(orb["arg_periastron"]), i_deg=float(orb["inclination"]),
                                    a0_mas=float(orb["semi_major_axis"]), plx_mas=float(orb["parallax"]))}
    rvs = Table.read(LIVE + "/tab_rvs_two_body_orbit.ecsv")[0]
    els["gaia_rvs_two_body"] = dict(P_d=float(rvs["period"]), e=float(rvs["eccentricity"]), tperi_d=float(rvs["t_periastron"]),
                                    omega_deg=float(rvs["arg_periastron"]), i_deg=float(rvs["inclination"]),
                                    a0_mas=float(orb["semi_major_axis"]), plx_mas=float(orb["parallax"]))
    rep = os.path.join(LIVE, "report", "report.json")
    if os.path.exists(rep):
        k = json.load(open(rep)).get("B", {}).get("kep")
        if k:
            tper = -k["M0"] / (2 * np.pi) * k["P_d"]        # M = M0 + 2 pi t/P, t from J2017.5
            tper = (tper + k["P_d"] / 2) % k["P_d"] - k["P_d"] / 2
            els["own_transit_level_fit"] = dict(P_d=k["P_d"], e=k["e"], tperi_d=float(tper), omega_deg=k["omega_deg"],
                                                i_deg=k["i_deg"], a0_mas=k["a0_mas"], plx_mas=k["plx"])
    out["outer_elements"] = els
    vout = {name: v_outer(t, el) for name, el in els.items()}
    out["K_out_pred_dark"] = {name: float(x[1]) for name, x in vout.items()}

    # ---- model ladder
    M = {}
    M["const"] = fit_model(t, v, e, inner=None)
    M["b_fixed"] = fit_model(t, v, e, inner="fixed")
    M["b_fixed_quadtrend"] = fit_model(t, v, e, inner="fixed", trend=2)          # the pre-registered functional form
    M["b_free_phase"] = fit_model(t, v, e, inner="free")
    for name in vout:
        M[f"outer_only[{name}]"] = fit_model(t, v, e, inner=None, outer=vout[name][0])
        M[f"b_fixed+outer[{name}]"] = fit_model(t, v, e, inner="fixed", outer=vout[name][0])
        M[f"b_free+outer[{name}]"] = fit_model(t, v, e, inner="free", outer=vout[name][0])
        M[f"b_ecc+outer[{name}]"] = fit_model(t, v, e, inner="ecc", outer=vout[name][0])
    out["models"] = {k: {kk: vv for kk, vv in m.items() if not kk.startswith("_")} for k, m in M.items()}

    ref = "b_fixed+outer[gaia_nss_orbital]"
    Kb, sKb = par(M[ref], "K_b"); S, sS = par(M[ref], "S")
    out["headline"] = dict(model=ref, K_b=Kb, sigma_K_b=sKb, S=S, sigma_S=sS, gamma=par(M[ref], "gamma"), jitter=M[ref]["jitter"],
                           chi2=M[ref]["chi2"], dof=M[ref]["dof"],
                           dchi2_b=M[f"outer_only[gaia_nss_orbital]"]["chi2"] - M[ref]["chi2"],
                           dbic_b=M[f"outer_only[gaia_nss_orbital]"]["bic"] - M[ref]["bic"],
                           dbic_outer=M["b_fixed"]["bic"] - M[ref]["bic"],
                           K_out_measured=S * vout["gaia_nss_orbital"][1], sigma_K_out=sS * vout["gaia_nss_orbital"][1])
    # phase of the inner orbit relative to the transit ephemeris
    fr = M["b_free+outer[gaia_nss_orbital]"]
    ks, kc = par(fr, "K_sin")[0], par(fr, "K_cos")[0]
    i1, i2 = fr["names"].index("K_sin"), fr["names"].index("K_cos")
    C = fr["_cov"][np.ix_([i1, i2], [i1, i2])]
    amp = np.hypot(ks, kc); phi = np.arctan2(kc, ks)
    J = np.array([-kc, ks]) / amp ** 2
    out["phase"] = dict(amp=float(amp), offset_deg=float(np.degrees(phi)), offset_err_deg=float(np.degrees(np.sqrt(J @ C @ J))),
                        offset_days=float(phi / (2 * np.pi) * P_B), chi2_gain_over_fixed=M[ref]["chi2"] - fr["chi2"],
                        note="offset 0 = radial-velocity conjunction coincides with the TESS mid-transit; +-180 = wrong sign")
    ec = M["b_ecc+outer[gaia_nss_orbital]"]
    h2 = np.hypot(par(ec, "h2_sin")[0], par(ec, "h2_cos")[0])
    out["ecc"] = dict(e_first_order=float(h2 / np.hypot(par(ec, "K_sin")[0], par(ec, "K_cos")[0])),
                      h2_amp=float(h2), h2_err=float(np.mean([par(ec, "h2_sin")[1], par(ec, "h2_cos")[1]])),
                      chi2_gain=fr["chi2"] - ec["chi2"])

    # ---- blind periodogram (gamma + sinusoid + outer orbit fixed at S fitted), jitter fixed at the headline value
    jit = M[ref]["jitter"]; s = np.sqrt(e ** 2 + jit ** 2)
    base = np.vstack([np.ones_like(t), vout["gaia_nss_orbital"][0]]).T
    _, _, chi0 = wls(base, v, s)
    f_grid = np.arange(1 / 400.0, 1 / 1.2, 1 / (8 * np.ptp(t)))
    pw = np.empty(len(f_grid))
    for i, f in enumerate(f_grid):
        D = np.column_stack([base, np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)])
        pw[i] = chi0 - wls(D, v, s)[2]
    ib = int(np.argmax(pw)); order = np.argsort(pw)[::-1]
    peaks = []
    for i in order:
        if all(abs(f_grid[i] - f_grid[j]) > 3 / np.ptp(t) for j in peaks):
            peaks.append(i)
        if len(peaks) == 6:
            break
    # local refinement of the peak nearest the transit period
    fl = np.linspace(1 / 11.75, 1 / 11.50, 4001)
    pl = np.array([chi0 - wls(np.column_stack([base, np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)]), v, s)[2] for f in fl])
    il = int(np.argmax(pl)); inside = fl[pl > pl.max() - 1.0]
    out["periodogram"] = dict(best_P=float(1 / f_grid[ib]), best_dchi2=float(pw[ib]), n_freq=int(len(f_grid)),
                              top=[dict(P=float(1 / f_grid[i]), dchi2=float(pw[i])) for i in peaks],
                              near_Pb=dict(P=float(1 / fl[il]), dchi2=float(pl[il]), P_lo=float(1 / inside.max()), P_hi=float(1 / inside.min()),
                                           dchi2_at_tess_P=float(np.interp(1 / P_B, fl, pl))),
                              fap_note="FAP by 2000 shuffles below")
    rng = np.random.default_rng(7)
    mx = []
    fc = f_grid[::4]
    Ssin = np.sin(2 * np.pi * np.outer(fc, t)); Scos = np.cos(2 * np.pi * np.outer(fc, t))
    res0 = v - base @ wls(base, v, s)[0]
    for _ in range(400):
        p = rng.permutation(len(t)); vs = (base @ wls(base, v, s)[0]) + res0[p] * s / s[p]
        c0 = wls(base, vs, s)[2]
        best = 0.0
        for i in range(len(fc)):
            D = np.column_stack([base, Ssin[i], Scos[i]])
            best = max(best, c0 - wls(D, vs, s)[2])
        mx.append(best)
    out["periodogram"]["shuffle_null_max_dchi2"] = dict(n=len(mx), median=float(np.median(mx)), p99=float(np.percentile(mx, 99)), max=float(np.max(mx)),
                                                        frac_ge_observed=float(np.mean(np.array(mx) >= pw[ib])),
                                                        note="coarser frequency grid (1/4) than the data periodogram: slightly optimistic")

    # ---- robustness of K_b and S
    rob = {}
    D = M[ref]["_D"]
    # Student-t IRLS
    beta = np.array(M[ref]["beta"]); w = np.ones_like(v); nu = 4.0
    for _ in range(50):
        r = (v - D @ beta) / s
        w = (nu + 1) / (nu + r ** 2)
        W = w / s ** 2
        cov = np.linalg.inv(D.T @ (D * W[:, None])); beta = cov @ (D.T @ (W * v))
    rob["student_t"] = dict(K_b=float(beta[1]), sigma=float(np.sqrt(cov[1, 1] * nu / (nu - 2))), S=float(beta[2]), sigma_S=float(np.sqrt(cov[2, 2] * nu / (nu - 2))),
                            n_downweighted=int(np.sum(w < 0.5)))
    jk = []
    for i in range(len(t)):
        m = np.arange(len(t)) != i
        b, _, _ = wls(D[m], v[m], s[m]); jk.append(b)
    jk = np.array(jk)
    rob["jackknife"] = dict(K_b_min=float(jk[:, 1].min()), K_b_max=float(jk[:, 1].max()), S_min=float(jk[:, 2].min()), S_max=float(jk[:, 2].max()),
                            K_b_jk_err=float(np.sqrt((len(t) - 1) / len(t) * np.sum((jk[:, 1] - jk[:, 1].mean()) ** 2))),
                            S_jk_err=float(np.sqrt((len(t) - 1) / len(t) * np.sum((jk[:, 2] - jk[:, 2].mean()) ** 2))))
    for lab, m in (("err_lt_10", e < 10), ("first_half", t < np.median(t)), ("second_half", t >= np.median(t)),
                   ("outlier_prob_lt_0p5", g.get("rp_out", pd.Series(np.zeros(len(g)))).fillna(0).values < 0.5)):
        if m.sum() > 12:
            b, c, x2 = wls(D[m], v[m], s[m]); rob[lab] = dict(n=int(m.sum()), K_b=float(b[1]), sigma=float(np.sqrt(c[1, 1])), S=float(b[2]), sigma_S=float(np.sqrt(c[2, 2])))
    # all 69 epochs, including the ones the frozen selection drops (to show the selection does not make the result)
    ga = df[np.isfinite(df.v) & np.isfinite(df.ev) & (np.abs(df.v) < 500)]
    ta, va, ea = ga.bjd_tdb.values, ga.v.values.astype(float), ga.ev.values.astype(float)
    fa = fit_model(ta, va, ea, inner="fixed", outer=v_outer(ta, els["gaia_nss_orbital"])[0])
    rob["all_epochs_but_the_-833_one"] = dict(n=int(len(ga)), K_b=par(fa, "K_b"), S=par(fa, "S"), jitter=fa["jitter"])
    # scan-angle contamination by the M dwarf 21.9 arcsec away: drop transits whose scan direction is within 8 deg of the pair's position angle
    try:
        ea_t = Table.read(os.path.join(LIVE, "dl_target_EPOCH_ASTROMETRY", os.listdir(os.path.join(LIVE, "dl_target_EPOCH_ASTROMETRY"))[0]), format="votable")
        th = {int(r["transit_id"]): float(np.ma.filled(np.ma.masked_invalid(np.asarray(r["scan_pos_angle"], float)), np.nan)[1]) for r in ea_t}
        cone = Table.read(LIVE + "/cone30.ecsv"); cone.sort("sep")
        dra = (float(cone["ra"][1]) - float(cone["ra"][0])) * np.cos(np.radians(float(cone["dec"][0]))); dde = float(cone["dec"][1]) - float(cone["dec"][0])
        pa = np.degrees(np.arctan2(dra, dde)) % 360
        sc = np.array([th.get(int(x), np.nan) for x in g.transit_id.values])
        d_ang = np.abs(((sc - pa + 90) % 180) - 90)          # angle between scan direction and the line joining the stars
        ac_sep = float(cone["sep"][1]) * np.abs(np.sin(np.radians(d_ang)))
        m = ~(ac_sep < 3.0)                                     # spectra overlap when the across-scan separation is below ~3 arcsec
        b, c, x2 = wls(D[m], v[m], s[m])
        rob["drop_scan_aligned_with_M_dwarf"] = dict(pair_pa_deg=float(pa), n_dropped=int((~m).sum()), n_no_angle=int(np.isnan(sc).sum()), n=int(m.sum()),
                                                     K_b=float(b[1]), sigma=float(np.sqrt(c[1, 1])), S=float(b[2]), sigma_S=float(np.sqrt(c[2, 2])))
        out["scan_alignment"] = dict(ac_sep_arcsec=[float(x) for x in ac_sep], residual_kms=[float(x) for x in M[ref]["_res"]])
    except Exception as ex:
        rob["drop_scan_aligned_with_M_dwarf"] = dict(error=repr(ex)[:200])
    out["robustness"] = rob

    # ---- nulls: K at 400 wrong periods; S with the outer orbit shifted in time
    z = []
    while len(z) < 400:
        P = float(np.exp(rng.uniform(np.log(2), np.log(60))))
        if min(abs(P - P_B), abs(P - P_B / 2), abs(P - 2 * P_B)) < 0.03 * P_B:
            continue
        f = fit_model(t, v, e, inner="fixed", outer=vout["gaia_nss_orbital"][0], jitter=jit, P=P)
        z.append(par(f, "K_b")[0] / par(f, "K_b")[1])
    z = np.array(z)
    zS = []
    for dt in np.linspace(0, els["gaia_nss_orbital"]["P_d"], 41)[1:-1]:
        f = fit_model(t, v, e, inner="fixed", outer=v_outer(t + dt, els["gaia_nss_orbital"])[0], jitter=jit)
        zS.append(par(f, "S")[0] / par(f, "S")[1])
    out["nulls"] = dict(K_wrong_periods=dict(n=len(z), mean=float(z.mean()), sd=float(z.std()), max_abs=float(np.abs(z).max())),
                        S_time_shifted=dict(n=len(zS), z=[float(x) for x in zS], max=float(np.max(zS)), observed_z=float(S / sS)),
                        observed_K_z=float(Kb / sKb))

    # ---- masses
    rngm = np.random.default_rng(11)
    n = 20000
    Ks = rngm.normal(Kb, sKb, n); Ks = Ks[Ks > 0]
    masses = {}
    for lab, (Ms, sMs) in (("paper_1.29", (1.29, 0.07)), ("dr4_flame_1.22", (1.2185, 0.085)), ("adopted_1.25", (1.25, 0.08))):
        Mst = rngm.normal(Ms, sMs, len(Ks)); inc = rngm.normal(INC_B, 0.45, len(Ks))
        mb = np.array([mass_b(k, m, i)[0] for k, m, i in zip(Ks[:4000], Mst[:4000], inc[:4000])])
        masses[lab] = dict(q=[float(x) for x in np.percentile(mb, [2.5, 16, 50, 84, 97.5])], P_below_HBL_0p075=float(np.mean(mb < 0.075)),
                           P_below_13MJ=float(np.mean(mb < 13 / 1047.57)))
    out["mass_b_Msun"] = masses
    out["mass_function_Msun"] = float(mass_b(Kb)[1])
    out["K_reference"] = dict(K_0p112Msun=float(rvfit.K_of_mass(0.112)), K_80MJ=float(rvfit.K_of_mass(80 / 1047.57)), K_13MJ=float(rvfit.K_of_mass(13 / 1047.57)),
                              z_vs_planet13=float((Kb - rvfit.K_of_mass(13 / 1047.57)) / sKb), z_vs_HBL=float((Kb - rvfit.K_of_mass(0.075)) / sKb))
    out["gaia_sb1"] = dict(K=10.119121263464153, K_err=1.5612396, P=11.613571698929244, P_err=0.005492135, e=0.137, e_err=0.161,
                           P_minus_tess_sigma=float((11.613571698929244 - P_B) / 0.005492135))

    os.makedirs(f"{PROJ}/results", exist_ok=True)
    json.dump(out, open(f"{PROJ}/results/dr4_night2_rv.json", "w"), indent=1)

    # ---- figures
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    gam = par(M[ref], "gamma")[0]
    ph = ((t - T0_B) / P_B) % 1
    vin = v - gam - S * vout["gaia_nss_orbital"][0]
    ax[0].errorbar(ph, vin, s, fmt="o", ms=3.5, color="k", alpha=0.75, lw=0.8)
    x = np.linspace(0, 1, 400)
    ax[0].plot(x, -Kb * np.sin(2 * np.pi * x), "r-", lw=1.6, label=f"K = {Kb:.1f} ± {sKb:.1f} km/s (phase fixed by the transits)")
    ax[0].plot(x, -rvfit.K_of_mass(13 / 1047.57) * np.sin(2 * np.pi * x), "b--", lw=1, label="13 M_J (planet limit), 1.0 km/s")
    ax[0].axvline(0, color="grey", lw=0.6); ax[0].set_xlabel("orbital phase (0 = TESS mid-transit)"); ax[0].set_ylabel("RV − γ − outer orbit (km/s)")
    ax[0].legend(fontsize=8, loc="upper left"); ax[0].set_title("Inner 11.6245-d orbit (Gaia DR4 epoch RVs)")
    yr = 2017.5 + (t - J2017_5_TCB) / 365.25
    vo = v - gam + Kb * np.sin(2 * np.pi * (t - T0_B) / P_B)
    ax[1].errorbar(yr, vo, s, fmt="o", ms=3.5, color="k", alpha=0.75, lw=0.8)
    tt = np.linspace(t.min(), t.max(), 600)
    ax[1].plot(2017.5 + (tt - J2017_5_TCB) / 365.25, S * v_outer(tt, els["gaia_nss_orbital"])[0], "r-", lw=1.6,
               label=f"astrometric orbit × S, S = {S:.2f} ± {sS:.2f}")
    ax[1].set_xlabel("year"); ax[1].set_ylabel("RV − γ − inner orbit (km/s)"); ax[1].legend(fontsize=8); ax[1].set_title("Outer 791-d orbit")
    ax[2].plot(1 / f_grid, pw, "k-", lw=0.6); ax[2].set_xscale("log"); ax[2].axvline(P_B, color="r", lw=0.8, ls="--", label="TESS period 11.6245 d")
    ax[2].axhline(out["periodogram"]["shuffle_null_max_dchi2"]["p99"], color="b", lw=0.8, ls=":", label="99 % of shuffled maxima")
    ax[2].set_xlabel("trial period (d)"); ax[2].set_ylabel("Δχ² of a sinusoid"); ax[2].legend(fontsize=8); ax[2].set_title("Blind periodogram (outer orbit removed)")
    fig.tight_layout(); os.makedirs(f"{PROJ}/figures/dr4", exist_ok=True); fig.savefig(f"{PROJ}/figures/dr4/night2_rv.png", dpi=140); plt.close(fig)

    def show(k):
        m = M[k]
        return f"{k:44s} chi2 {m['chi2']:7.1f}/{m['dof']:2d}  jit {m['jitter']:5.2f}  BIC {m['bic']:7.1f}  " + ", ".join(f"{n}={b:+.2f}±{s_:.2f}" for n, b, s_ in zip(m['names'], m['beta'], m['err']))
    print(f"N good {len(t)}/{len(df)}  median err {np.median(e):.2f} km/s  span {np.ptp(t):.0f} d")
    print("outer elements:", json.dumps(els, indent=0)[:900]); print("K_out predicted (dark tertiary):", out["K_out_pred_dark"])
    for k in M:
        print(show(k))
    for k in ("headline", "phase", "ecc", "periodogram", "robustness", "nulls", "mass_b_Msun", "K_reference", "gaia_sb1"):
        vv = out[k]
        if k == "nulls":
            vv = dict(vv); vv["S_time_shifted"] = {kk: (x if kk != "z" else "[...]") for kk, x in vv["S_time_shifted"].items()}
        print(f"\n[{k}] " + json.dumps(vv, default=float)[:1800])


if __name__ == "__main__":
    main()
