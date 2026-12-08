"""EXPLORATORY (2026-12-04, written while rewriting the paper; NOT pre-registered).

Three alternatives that the Gaia DR4 data must be tested against before the paper may say "a 0.11 Msun star orbits the F star
and a 0.26 Msun star orbits both":

  H0  eclipses on the F star, outer companion faint (0.26 Msun)                      [the adopted picture]
  H1  eclipses on the F star, outer companion BRIGHT (the second root of the astrometric mass equation, ~1 Msun)
  H2  eclipses on a pair of stars that IS the 790-d companion (a bright ~1.3 Msun pair diluted by the F star)
  H3  eclipses on a bound pair on a wider orbit (a fourth and fifth star), the 790-d companion being a separate faint star

Why this is needed: I had written (report 10, section 4) that the velocities exclude the bright root "at 6 sigma" because the
F star would move by 13 km/s on the outer orbit. That assumed the F star's lines are measured alone. Gaia's RVS resolves
26 km/s; the two line systems of a bright pair are never further apart than ~30 km/s, so they blend, and a blended line
follows the flux-weighted mean velocity - which is the velocity of the PHOTOCENTRE, i.e. exactly what the astrometry
already measured. Blended velocities cannot tell the two roots apart. The same holds for H2.

What can tell them apart with data on disk:
  (a) transit timing: the light-travel time of the eclipsed star across the outer orbit differs in size (H1) or in sign (H2);
  (b) the 11.6-d velocity amplitude: a blend dilutes it by the light share of the moving star;
  (c) mass-radius consistency of the transiting star (H1);
  (d) the fourth-body searches (H3).
Output: results/dr4_night3_alternatives.json

v2 (2026-12-04, found while checking the paper text against this file): v1 gave H2 the amplitude likelihood of a GENERIC
blended pair (primary 1.08 +- 0.11 Msun from the pre-DR4 light-curve match, apparent K = 5.0 +- 1.6 km/s), although under H2
the astrometry fixes the pair (primary 1.14 Msun, 38 % of the light, apparent K = 5.9 km/s). That made the amplitude count
more strongly against H2 than it should (factor 0.35). v2 uses the pair that the astrometry fixes for H2 and keeps the generic
blend for H3 only. v1 output: results/dr4_night3_alternatives_v1_generic_blend_for_H2.json; v1 code beside this file.
"""
import csv, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_system as S
from astrofit import kepler_E

PROJ = S.PROJ
LIVE = S.LIVE
PLX = 1.2844182881697660 + 0.0651093          # mas, orbit-fit parallax + the archive's tentative bias
P_IN = 11.6245058
INFL = 1.74                                    # inflation of the formal timing errors (paper, Section 3.2)
C_AU_MIN = 499.004784 / 60.0                   # light time for 1 au in minutes
K_OBS, SK_OBS = None, None                     # filled in main() from the outer-fixed fit of Gaia's pipeline velocities


def iso():
    t = S.bhac15("BHAC15_iso.GAIA", 3.0)
    o = np.argsort(t[:, 0])
    return t[o, 0], t[o, -3], t[o, -1]          # mass, M_G, M_RP


def flux(m, band="G"):
    M, G, RP = iso()
    mag = np.interp(m, M, G if band == "G" else RP)
    return 10 ** (-0.4 * mag)


def K1(m1, m2, P=P_IN, sini=0.99916):
    """velocity semi-amplitude (km/s) of m1 for a companion m2, circular orbit"""
    return 212.905 * (P ** (-1.0 / 3.0)) * m2 * sini / (m1 + m2) ** (2.0 / 3.0)


def main():
    global K_OBS, SK_OBS
    rep = json.load(open(f"{LIVE}/report_run2_controls/report.json"))
    k = rep["B"]["kep"]
    chk = json.load(open(f"{PROJ}/results/dr4_night2_advisor_checks.json"))["A_K_outer_fixed"]
    K_OBS, SK_OBS = chk["gaia_pipeline"]["corr_1.349"]["K_fixed"]
    S_free = {lab: chk[lab]["corr_1.349"]["S_free"] for lab in chk}
    out = dict(inputs=dict(parallax_mas=PLX, K_obs=[K_OBS, SK_OBS], S_free=S_free, a0_mas=k["a0_mas"], P_out_d=k["P_d"]))
    a_phot = k["a0_mas"] / PLX                                   # au; photocentre orbit
    Pyr = k["P_d"] / 365.25

    # ---------------------------------------------------------------- roots of the astrometric mass equation
    M_F, M_AB = 1.25, 0.11
    def alpha_over_plx(Mc, m_light, M_in=M_F + M_AB):
        """photocentre semi-major axis (au) for a companion of total mass Mc whose light comes from a star of mass m_light"""
        Mt = M_in + Mc; a_rel = (Mt * Pyr ** 2) ** (1 / 3)
        beta = flux(m_light) / (flux(M_F) + flux(m_light)) if m_light > 0 else 0.0
        return a_rel * (Mc / Mt - beta), a_rel, beta
    grid = np.linspace(0.08, 1.39, 2621)
    al = np.array([alpha_over_plx(m, m)[0] for m in grid])
    roots = []
    for i in range(len(grid) - 1):
        if (abs(al[i]) - a_phot) * (abs(al[i + 1]) - a_phot) < 0:
            m = np.interp(0.0, sorted([abs(al[i]) - a_phot, abs(al[i + 1]) - a_phot]), [grid[i], grid[i + 1]] if abs(al[i]) < abs(al[i + 1]) else [grid[i + 1], grid[i]])
            slope = (abs(al[i + 1]) - abs(al[i])) / (grid[i + 1] - grid[i])
            a, a_rel, beta = alpha_over_plx(m, m)
            roots.append(dict(Mc=float(m), dalpha_dM=float(slope), a_rel=float(a_rel), beta_G=float(beta), sign=float(np.sign(a)),
                              a_F_au=float(a_rel * m / (M_F + M_AB + m)), delta_G=float(-2.5 * np.log10(beta / (1 - beta))) if beta > 0 else None))
    dark = alpha_over_plx(1.0, 0.0)                                # not a root; the dark solution is solved separately below
    md = np.linspace(0.1, 0.6, 5001); ad = np.array([alpha_over_plx(m, 0.0)[0] for m in md]); m_dark = float(np.interp(a_phot, ad, md))
    out["roots_luminous_single_star"] = roots; out["dark_solution_Msun"] = m_dark
    print(f"photocentre orbit {a_phot:.4f} au; dark companion: {m_dark:.4f} Msun; luminous single-star roots (BHAC15, 3 Gyr, F star 1.25 Msun):")
    for r_ in roots:
        print(f"   Mc = {r_['Mc']:.3f} Msun, share of the G light {r_['beta_G']:.3f} (delta G {r_['delta_G']:.2f} mag), a_rel {r_['a_rel']:.3f} au, F-star orbit {r_['a_F_au']:.3f} au, d(alpha)/dM {r_['dalpha_dM']:+.3f} au/Msun")
    faint, bright = roots[0], roots[-1]
    # total brightness check: the F star alone must then be fainter than the observed system
    out["bright_root_total_light_excess_mag"] = float(-2.5 * np.log10((flux(M_F) + flux(bright["Mc"])) / flux(M_F)))
    print(f"   with the bright root the system would be {-out['bright_root_total_light_excess_mag']:.2f} mag brighter than the F star alone")

    # ---------------------------------------------------------------- (a) transit timing
    rows = list(csv.DictReader(open(f"{PROJ}/paper/data/transit_times.csv")))
    E = np.array([int(r_["epoch"]) for r_ in rows], float); tc = np.array([float(r_["tc_bjd_tdb"]) for r_ in rows])
    sig = np.array([float(r_["sigma_min_formal"]) for r_ in rows]) * INFL          # min
    J2017_5 = 2451545.0 + 17.5 * 365.25

    def z_astro(t):
        M = k["M0"] + 2 * np.pi * (t - J2017_5) / k["P_d"]; Ek = kepler_E(M, k["e"])
        X = np.cos(Ek) - k["e"]; Y = np.sqrt(1 - k["e"] ** 2) * np.sin(Ek); w, inc = np.radians(k["omega_deg"]), np.radians(k["i_deg"])
        return a_phot * np.sin(inc) * (np.sin(w) * X + np.cos(w) * Y)             # au, away from the observer, for the astrometric omega
    # the velocities choose the node: v_F = -d(z_astro)/dt (S = -1), so the F star's true z is -z_astro
    node_sign = -1.0 if np.mean([v[0] for v in S_free.values()]) < 0 else +1.0
    L = node_sign * z_astro(tc) * C_AU_MIN                                         # min; light-travel term of the F star (inner pair) if the companion is faint
    tg = np.linspace(tc.min(), tc.min() + k["P_d"], 2000); Lg = node_sign * z_astro(tg) * C_AU_MIN
    D = np.vstack([np.ones_like(E), E - E.mean(), L]).T / sig[:, None]; y = (tc - tc.mean()) * 1440.0 / sig
    beta, *_ = np.linalg.lstsq(D, y, rcond=None); cov = np.linalg.inv(D.T @ D)
    s_hat, s_err = float(beta[2]), float(np.sqrt(cov[2, 2]))
    chi2 = float(np.sum((y - D @ beta) ** 2))
    # permutation check of the error: shuffle the residuals of the linear ephemeris among the epochs
    D0 = D[:, :2]; b0, *_ = np.linalg.lstsq(D0, y, rcond=None); res0 = (y - D0 @ b0) * sig
    rng = np.random.default_rng(3); sp = []
    for _ in range(4000):
        yp = (D0 @ b0) + rng.permutation(res0) / sig; bp, *_ = np.linalg.lstsq(D, yp, rcond=None); sp.append(bp[2])
    s_perm_sd = float(np.std(sp))
    s_use = max(s_err, s_perm_sd)
    H = {"H0 faint companion, eclipses on the F star": 1.0,
         "H1 bright companion, eclipses on the F star": bright["a_F_au"] / a_phot}
    # H2: the pair is the companion. Its light: a primary of mass m1p (v3: 1.08, 0.99-1.21 after the secondary-eclipse cut) + an M dwarf of 0.20
    m1p_grid = np.linspace(0.85, 1.35, 501); sol = []
    for m1p in m1p_grid:
        a, a_rel, bet = alpha_over_plx(m1p + 0.20, m1p, M_in=M_F)
        sol.append(abs(a) - a_phot)
    sol = np.array(sol); j = np.where(sol[:-1] * sol[1:] < 0)[0]
    pairs = []
    for jj in j:
        m1p = float(np.interp(0, [sol[jj], sol[jj + 1]] if sol[jj] < sol[jj + 1] else [sol[jj + 1], sol[jj]], [m1p_grid[jj], m1p_grid[jj + 1]] if sol[jj] < sol[jj + 1] else [m1p_grid[jj + 1], m1p_grid[jj]]))
        a, a_rel, bet = alpha_over_plx(m1p + 0.20, m1p, M_in=M_F); Mc = m1p + 0.20
        bRP = flux(m1p, "RP") / (flux(M_F, "RP") + flux(m1p, "RP"))
        pairs.append(dict(m1p=m1p, Mc=Mc, beta_G=float(bet), beta_RP=float(bRP), a_rel=float(a_rel), a_pair_au=float(a_rel * M_F / (M_F + Mc)), a_F_au=float(a_rel * Mc / (M_F + Mc)),
                          K1_pair=float(K1(m1p, 0.20)), K_apparent=float(bRP * K1(m1p, 0.20))))
    out["H2_pairs_consistent_with_astrometry"] = pairs
    for p_ in pairs:
        H[f"H2 eclipses on the companion pair (primary {p_['m1p']:.2f} Msun)"] = -p_["a_pair_au"] / a_phot
        print(f"H2 pair consistent with the photocentre orbit: primary {p_['m1p']:.3f} + 0.20 Msun; share of the light G {p_['beta_G']:.2f}, RP {p_['beta_RP']:.2f}; its orbit {p_['a_pair_au']:.3f} au; "
              f"apparent 11.6-d amplitude of the blend {p_['K_apparent']:.1f} km/s (pair primary moves by {p_['K1_pair']:.1f})")
    T = dict(s_hat=s_hat, s_err_formal=s_err, s_err_permutation=s_perm_sd, chi2=chi2, dof=len(tc) - 3, half_range_at_epochs_min=float((L.max() - L.min()) / 2), half_range_full_orbit_min=float((Lg.max() - Lg.min()) / 2),
             node_sign=node_sign, hyp={})
    print(f"transit timing: light-travel scale s = {s_hat:+.2f} +- {s_err:.2f} (formal; permutation sd {s_perm_sd:.2f}); chi2 {chi2:.1f}/{len(tc) - 3}; template half-range {T['half_range_at_epochs_min']:.2f} min at the 18 epochs, {T['half_range_full_orbit_min']:.2f} over an orbit")
    for lab, sH in H.items():
        z = (s_hat - sH) / s_use; T["hyp"][lab] = dict(s_pred=float(sH), z=float(z), chi2=float(z ** 2))
    c0 = T["hyp"]["H0 faint companion, eclipses on the F star"]["chi2"]
    for lab, v in T["hyp"].items():
        v["LR_vs_H0"] = float(np.exp(-0.5 * (v["chi2"] - c0))); print(f"   {lab:58s}: predicts s = {v['s_pred']:+.2f}; data {v['z']:+.2f} sigma away; likelihood relative to H0 {v['LR_vs_H0']:.3f}")
    out["timing"] = T

    # ---------------------------------------------------------------- (b) the 11.6-d velocity amplitude
    rng = np.random.default_rng(11); n = 200000
    # H0: a star whose mass follows from its radius (0.115, 0.106-0.126 Msun) around a 1.25 +- 0.08 Msun star
    syn = json.load(open(f"{PROJ}/results/dr4_night2_synthesis.json"))
    mr = syn["mass_from_radius_alone"]["corr (741 pc)"]; mr = mr if isinstance(mr, list) else mr.get("q", mr)
    mr = np.array(mr, float); m_b = rng.normal(mr[len(mr) // 2], (mr[-2] - mr[1]) / 2 if len(mr) >= 5 else 0.01, n)
    K_H0 = K1(rng.normal(1.25, 0.08, n), np.clip(m_b, 0.05, 0.3))
    dens = lambda Kp: float(np.mean(np.exp(-0.5 * ((K_OBS - Kp) / SK_OBS) ** 2) / (SK_OBS * np.sqrt(2 * np.pi))))
    L0 = dens(K_H0)
    # H1: same star, but the F star's lines are diluted by the bright companion's
    bRP_bright = flux(bright["Mc"], "RP") / (flux(M_F, "RP") + flux(bright["Mc"], "RP"))
    L1 = dens(K_H0 * (1 - bRP_bright))
    # mass-radius consistency under H1: the true amplitude is K_obs/(1 - beta), the mass follows, and so does a model radius
    K_true = rng.normal(K_OBS, SK_OBS, n) / (1 - bRP_bright); M1s = rng.normal(1.25, 0.08, n)
    m_true = S.mass_from_K(np.clip(K_true, 0.5, None), M1s, np.full(n, 87.65))
    isoR = S.bhac15("BHAC15_iso.2mass", 3.0); oR = np.argsort(isoR[:, 0]); R_model = np.interp(m_true, isoR[oR, 0], isoR[oR, 4]) * rng.normal(1.03, 0.05, n)
    Rq = json.load(open(f"{PROJ}/results/dr4_night2_system.json"))["inner"]["joint"]["R_b_Rsun[corr]"]; R_obs, sR = Rq[2], (Rq[3] - Rq[1]) / 2
    m_true0 = S.mass_from_K(np.clip(rng.normal(K_OBS, SK_OBS, n), 0.5, None), M1s, np.full(n, 87.65)); R_model0 = np.interp(m_true0, isoR[oR, 0], isoR[oR, 4]) * rng.normal(1.03, 0.05, n)
    densR = lambda Rm: float(np.mean(np.exp(-0.5 * ((R_obs - Rm) / sR) ** 2)))
    LR_MR = densR(R_model) / densR(R_model0)
    # H2/H3: a blend. Pairs from the paper's pre-DR4 light-curve match: primary 1.08 (0.99-1.21) Msun, M dwarf 0.20 (0.18-0.23) Msun
    m1p = np.clip(rng.normal(1.08, 0.11, n), 0.7, 1.39); m2p = np.clip(rng.normal(0.20, 0.025, n), 0.1, 0.4)
    bRP = flux(m1p, "RP") / (flux(M_F, "RP") + flux(m1p, "RP")); K_blend = bRP * K1(m1p, m2p)
    L2 = dens(K_blend)
    # H2 only (v2): the astrometry fixes the pair, so use its own apparent amplitude. Spread: the M dwarf's mass (0.20 +- 0.025
    # Msun, as above) and an ASSUMED 10 % uncertainty of the pair's share of the light (model fluxes)
    L2_H2, K_H2 = None, None
    if pairs:
        p0 = pairs[0]
        K_H2 = np.clip(p0["beta_RP"] * rng.normal(1.0, 0.10, n), 0.05, 0.95) * K1(p0["m1p"], np.clip(rng.normal(0.20, 0.025, n), 0.1, 0.4))
        L2_H2 = dens(K_H2)
    out["velocity_amplitude"] = dict(K_obs=[K_OBS, SK_OBS], K_pred_H0=[float(np.mean(K_H0)), float(np.std(K_H0))], beta_RP_bright_root=float(bRP_bright), K_pred_H1=[float(np.mean(K_H0) * (1 - bRP_bright)), float(np.std(K_H0) * (1 - bRP_bright))],
                                     K_pred_blend=[float(np.mean(K_blend)), float(np.std(K_blend))], LR_H1_vs_H0=L1 / L0, LR_blend_vs_H0=L2 / L0,
                                     K_pred_H2=[float(np.mean(K_H2)), float(np.std(K_H2))] if K_H2 is not None else None, LR_H2_vs_H0=(L2_H2 / L0) if L2_H2 is not None else None, LR_mass_radius_H1_vs_H0=LR_MR,
                                     m_b_under_H1=[float(x) for x in np.percentile(m_true, [16, 50, 84])], pair_share_of_RP_light=[float(x) for x in np.percentile(bRP, [16, 50, 84])])
    print(f"11.6-d amplitude: observed {K_OBS:.2f} +- {SK_OBS:.2f}; H0 predicts {np.mean(K_H0):.2f} +- {np.std(K_H0):.2f}; H1 (lines diluted by {100 * bRP_bright:.0f} %) {np.mean(K_H0) * (1 - bRP_bright):.2f}; "
          f"a blended pair {np.mean(K_blend):.2f} +- {np.std(K_blend):.2f}  -> likelihood relative to H0: H1 {L1 / L0:.3f}, blend {L2 / L0:.3f}")
    if K_H2 is not None:
        print(f"   H2, the pair fixed by the astrometry: apparent amplitude {np.mean(K_H2):.2f} +- {np.std(K_H2):.2f} km/s -> likelihood relative to H0 {L2_H2 / L0:.3f} (v1 used the generic blend, {L2 / L0:.3f})")
    print(f"mass-radius under H1: true amplitude {K_OBS / (1 - bRP_bright):.1f} km/s -> {np.median(m_true):.3f} Msun -> model radius {np.median(R_model):.3f} Rsun against the measured {R_obs:.3f} +- {sR:.3f}: likelihood relative to H0 {LR_MR:.3f}")

    # ---------------------------------------------------------------- (d) H3: could a bright pair hide on a wider orbit?
    acc = json.load(open(f"{PROJ}/results/dr4_night2_accel.json")); wid = json.load(open(f"{PROJ}/results/dr4_night2_gaia_width.json"))
    Mi, Gi, _ = iso(); MGF = syn["abs_G_of_F_star"]; Dpc = 1000.0 / PLX
    a = 10 ** rng.normal(np.log10(55.0), 1.52, n); keep = (a > 7) & (a < 20000); a = a[keep]; m1 = m1p[keep]; mtot = m1 + m2p[keep]
    s = a * np.sqrt(1 - rng.uniform(-1, 1, len(a)) ** 2); sm = s / Dpc * 1000.0
    dG = -2.5 * np.log10(flux(m1) / flux(M_F)); f = 10 ** (-0.4 * dG)
    ra, ma = np.array(acc["mass_limit_95"]["r_au"]), np.array(acc["mass_limit_95"]["m4_Msun"])
    d_acc = (a <= ra.max()) & (mtot > np.interp(a, ra, ma))
    d_wid = (sm >= 15) & (sm <= 90) & (f / (1 + f) ** 2 * sm ** 2 > wid["fs2_limit_mas2_99p7"])
    Lm = syn["fourth_star_image_limits"]; rho = np.array([x["rho_mas"] for x in Lm]); dgl = np.array([x["delta_G"] for x in Lm]); oo = np.argsort(rho)
    d_img = (sm >= rho.min()) & (sm <= rho.max()) & (dG < np.interp(sm, rho[oo], dgl[oo]))
    d_cat = (sm > 2000)
    det = d_acc | d_wid | d_img | d_cat; f_esc = float(1 - det.mean())
    out["H3_wide_pair"] = dict(n=int(len(a)), escape_fraction=f_esc, by_method=dict(acceleration=float(d_acc.mean()), elongation=float(d_wid.mean()), raw_images=float(d_img.mean()), source_list=float(d_cat.mean())),
                               delta_G_of_pair=[float(x) for x in np.percentile(dG, [16, 50, 84])], hidden_true_sep_au=[float(x) for x in np.percentile(a[~det], [16, 50, 84])] if (~det).sum() > 5 else None)
    print(f"H3: a bright eclipsing pair (delta G {np.median(dG):.2f} mag from the F star) on a wider orbit would have been found in {100 * det.mean():.2f} % of cases; escape fraction {f_esc:.4f}"
          + (f"; the hidden ones sit at {np.median(a[~det]):.0f} au (true), seen nearly along the line of sight" if (~det).sum() > 5 else ""))

    # ---------------------------------------------------------------- probabilities
    prior = rep["E"]["prior"]; pi_seb, pi_star = prior["SEB"], prior["VLMS"]
    t_ = out["timing"]["hyp"]
    lr_t_H2 = max(v["LR_vs_H0"] for lab, v in t_.items() if lab.startswith("H2")) if pairs else 0.0
    post_H2 = pi_seb * lr_t_H2 * ((L2_H2 if L2_H2 is not None else L2) / L0); post_H3 = pi_seb * f_esc * (L2 / L0); post_H0 = pi_star
    tot = post_H0 + post_H2 + post_H3
    # bright root: prior odds from a flat mass-ratio distribution and the width of the mass interval that maps onto the measured photocentre orbit
    prior_odds = abs(faint["dalpha_dM"]) / abs(bright["dalpha_dM"])
    lr_t_H1 = t_["H1 bright companion, eclipses on the F star"]["LR_vs_H0"]
    odds_H1 = prior_odds * lr_t_H1 * (L1 / L0) * LR_MR
    out["probabilities"] = dict(prior_bound_pair=pi_seb, prior_star_on_F=pi_star, P_H2_upper=post_H2 / tot, P_H3_upper=post_H3 / tot, P_not_on_F_upper=(post_H2 + post_H3) / tot,
                                P_on_F_lower=post_H0 / tot, bright_root=dict(prior_odds=prior_odds, LR_timing=lr_t_H1, LR_amplitude=L1 / L0, LR_mass_radius=LR_MR, posterior_odds=odds_H1, P=odds_H1 / (1 + odds_H1),
                                                                             P_timing_only=prior_odds * lr_t_H1 / (1 + prior_odds * lr_t_H1)),
                                note="H2 and H3 are each given the whole pre-DR4 probability of a bound eclipsing pair, so their sum is an upper bound")
    p = out["probabilities"]
    print(f"eclipses on a bound pair: before DR4 {pi_seb:.3f}; after: the pair is the 790-d companion <= {p['P_H2_upper']:.1e}; a wider pair <= {p['P_H3_upper']:.1e}; together <= {p['P_not_on_F_upper']:.1e} -> P(eclipses on the F star) >= {p['P_on_F_lower']:.5f}")
    b_ = p["bright_root"]
    print(f"bright root for the outer companion: prior odds {b_['prior_odds']:.2f} x timing {b_['LR_timing']:.3f} x amplitude {b_['LR_amplitude']:.3f} x mass-radius {b_['LR_mass_radius']:.3f} = {b_['posterior_odds']:.4f} -> P = {b_['P']:.4f} (timing alone: {b_['P_timing_only']:.3f})")
    json.dump(out, open(f"{PROJ}/results/dr4_night3_alternatives.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
