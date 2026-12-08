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

v3 (2026-12-04, after the referees' reports on paper v4; v2 code and output kept as *_v2_separate_K_R_factors*):
  - v2 multiplied an "amplitude" factor, P(K | radius), by a "radius" factor, P(radius | K). That is one test used twice
    (both referees). v3 computes ONE likelihood of the three transit and velocity data (K, the radius ratio k and the stellar
    density from the transit shape) under each hypothesis, with the mass of the transiting star integrated out.
  - v2 kept the F star at 1.25 Msun under H1, which made the system 0.39 mag brighter than observed. v3 solves for the
    primary so that the two stars together give the observed light ("light-conserving" root) and rescales the primary's
    radius, the dilution of the transit and of the velocity amplitude accordingly.
  - the timing factors come from three-body transit times (night3_timing_nbody.py), not from the light-travel term alone.
  - new: the colour-magnitude test of night3_cmd.py (real stars within 100 pc), applied to H1, H2 and H3.
  - prior odds of the bright root for two mass-ratio laws; both parallax branches.
  - (later the same day) the prior on the extinction in the colour test comes from neighbouring stars (night3_cmd.py v2,
    night3_extinction.py) and no longer from the dust map; the output with the dust-map prior is kept as
    results/dr4_night3_alternatives_v3a_extinction_from_dust_map.json.
v4 (2026-12-04, second referee round; v3 code and output kept as *_v3_density_not_diluted.*). Each point was reproduced first.
  - Under H1 the transit is diluted by B's light. v3 diluted the predicted radius ratio, but compared the stellar density of a
    transit fit WITHOUT third light (0.94 g/cc) with H1's prediction. With the dilution the same contact times give a deeper
    transit, a smaller impact parameter and a density about 1.3 times higher (third_light_geometry below). v4 compares H1
    with that value. The joint factor of K, k and density falls from 1.25 to about 1.0.
  - The light-time scale s predicted by H1 was still taken from the withdrawn configuration (1.07 Msun added to an unchanged
    F star, s = 3.10). v4 takes it from the light-conserving root (3.00).
  - The mass of Ab comes from results/dr4_night3_masses.json (0.102), no longer a typed 0.11.
  - The three-body timing factors are also stored for timing errors inflated by 1.74 only (the paper inflates them a second
    time, by the ratio of the shuffled to the formal error of s).
  - Sensitivity of the colour factor, for the ADOPTED version (larger of independent and same-rank colours): kernel width,
    magnitude window, photometry release, comparison stars restricted in metallicity, StarHorse extinctions.
  - H2: prior odds from the width of the mass interval, as for H1, beside the 2.9 % of the first analysis.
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
import night3_timing_nbody as NB
import night3_cmd as CMD
from astrofit import kepler_E

PROJ = S.PROJ
LIVE = S.LIVE
PLX = 1.2844182881697660 + 0.0651093          # mas, orbit-fit parallax + the archive's tentative bias
P_IN = 11.6245058
T0_EPH = 2458475.81296                         # the paper's linear ephemeris (epoch 0)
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


def third_light_geometry(k, b, aR, beta, P=P_IN):
    """A transit fitted without third light has radius ratio k, impact parameter b and a/R* = aR. If a share beta of the light
    does not come from the eclipsed star, the true depth is larger by 1/(1 - beta) and the same contact times (first to
    fourth, second to third) give other values (Seager & Mallen-Ornelas 2003). Returns k', b', aR' and (aR'/aR)^3, the factor
    on the stellar density."""
    si = np.sqrt(1 - (b / aR) ** 2)
    sT = np.sqrt((1 + k) ** 2 - b ** 2) / (aR * si); sF = np.sqrt((1 - k) ** 2 - b ** 2) / (aR * si)      # sin(pi t_T / P), sin(pi t_F / P)
    k2 = k / np.sqrt(1 - beta); r = (sF / sT) ** 2
    b2 = np.sqrt(((1 - k2) ** 2 - r * (1 + k2) ** 2) / (1 - r)); aR2 = np.sqrt(((1 + k2) ** 2 - b2 ** 2 * (1 - sT ** 2)) / sT ** 2)
    return float(k2), float(b2), float(aR2), float((aR2 / aR) ** 3)


def third_light_refit(k, b, aR, beta, P=P_IN, ld=(0.22, 0.31)):
    """The same question answered with a limb-darkened model (third referee round): the adopted transit curve, with the share beta
    of the light removed, is fitted again with k, b and a/R* free and the limb darkening of the adopted fit. The contact-time
    formula above ignores limb darkening and gives a density factor about 2 % larger."""
    import batman
    from scipy.optimize import least_squares
    tt = np.linspace(-0.14, 0.14, 561)
    def model(k_, b_, a_):
        pm = batman.TransitParams(); pm.t0, pm.per, pm.rp, pm.a, pm.ecc, pm.w = 0.0, P, k_, a_, 0.0, 90.0
        pm.inc = np.degrees(np.arccos(min(b_ / a_, 1.0))); pm.u, pm.limb_dark = list(ld), "quadratic"
        return batman.TransitModel(pm, tt).light_curve(pm)
    target = 1.0 - (1.0 - model(k, b, aR)) / (1.0 - beta); k0, b0, a0, _ = third_light_geometry(k, b, aR, beta)
    sol = least_squares(lambda q: (model(*q) - target) * 1e6, [k0, b0, a0], bounds=([0.05, 0.0, 10.0], [0.3, 1.0, 40.0]), x_scale=[0.01, 0.05, 1.0])
    return float(sol.x[0]), float(sol.x[1]), float(sol.x[2]), float((sol.x[2] / aR) ** 3), float(np.sqrt(np.mean(sol.fun ** 2)))


def main():
    global K_OBS, SK_OBS
    rep = json.load(open(f"{LIVE}/report_run2_controls/report.json"))
    k = rep["B"]["kep"]
    chk = json.load(open(f"{PROJ}/results/dr4_night2_advisor_checks.json"))["A_K_outer_fixed"]
    K_OBS, SK_OBS = chk["gaia_pipeline"]["corr_1.349"]["K_fixed"]
    S_free = {lab: chk[lab]["corr_1.349"]["S_free"] for lab in chk}
    out = dict(inputs=dict(parallax_mas=PLX, K_obs=[K_OBS, SK_OBS], S_free=S_free, a0_mas=k["a0_mas"], P_out_d=k["P_d"]))
    a_phot = k["a0_mas"] / PLX                                   # au; photocentre orbit
    A0_REL = float(rep["B"]["kep_boot_sd"]["a0_mas"] / k["a0_mas"])  # relative error of a0 (posterior standard deviation of the frozen fit)
    Pyr = k["P_d"] / 365.25

    # ---------------------------------------------------------------- roots of the astrometric mass equation
    M_F = 1.25; M_AB = float(json.load(open(f"{PROJ}/results/dr4_night3_masses.json"))["M_Ab"][2]); out["inputs"]["M_Ab"] = M_AB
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
    sol = np.array(sol); j = np.where(sol[:-1] * sol[1:] < 0)[0]; j_h2 = j.copy(); sol_h2 = sol.copy()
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

    # ================================================================= v3: everything below replaces the v2 factors
    rng = np.random.default_rng(11); n = 400000
    syn = json.load(open(f"{PROJ}/results/dr4_night2_synthesis.json")); sysj = json.load(open(f"{PROJ}/results/dr4_night2_system.json"))
    fit = json.load(open(f"{PROJ}/paper/data/fitF_317801367.json"))
    k_obs, sk_obs = fit["k"][1], (fit["k"][2] - fit["k"][0]) / 2
    rho = fit["rho_star_fit"]; lr0, slo, shi = np.log10(rho[1]), np.log10(rho[1] / rho[0]), np.log10(rho[2] / rho[1])
    AGE = 3.0
    t2 = S.bhac15("BHAC15_iso.2mass", AGE); o2 = np.argsort(t2[:, 0]); Mi, Gi, RPi = iso()
    R_model = lambda m: np.interp(m, t2[o2, 0], t2[o2, 4]); T_model = lambda m: np.interp(m, t2[o2, 0], t2[o2, 1])
    inv_flux = lambda f_: float(np.interp(-2.5 * np.log10(f_), Gi[::-1], Mi[::-1]))          # mass of a star with G flux f_
    assert np.all(np.diff(Gi) < 0), "the G magnitude must fall with mass for the inversion"
    RINFL = (1.03, 0.05)                                          # radius of a low-mass star relative to BHAC15: +3 +- 5 %

    def joint_like(M_A, R_A, beta_RP, n_=n, rho_factor=1.0):
        """P(K_obs, k_obs, rho_obs | hypothesis), mass of the transiting star integrated out (log-uniform, 0.075-0.30 Msun).
        M_A, R_A: the eclipsed star; beta_RP: share of the red light that does not come from it (dilution of depth and amplitude);
        rho_factor: factor on the density of the transit fit when that fit is repeated with the third light of the hypothesis."""
        lr0 = np.log10(rho[1] * rho_factor)
        m = np.exp(rng.uniform(np.log(0.075), np.log(0.30), n_)); MA = rng.normal(M_A, 0.08 * M_A / 1.25, n_); RA = R_A * rng.normal(1.0, 0.05, n_)
        dilK = np.clip(1 - beta_RP * rng.normal(1.0, 0.15, n_), 0.05, 1.0) if beta_RP > 0 else 1.0      # 15 %: a blended line is not a pure flux average
        dilT = 1 - beta_RP
        Kp = dilK * K1(MA, m)
        kp = RINFL[0] * R_model(m) * rng.normal(1.0, RINFL[1], n_) / RA * np.sqrt(dilT)
        lrp = np.log10(1.41 * MA / RA ** 3); z = lrp - lr0; sr = np.where(z < 0, slo, shi)
        LK = np.exp(-0.5 * ((K_OBS - Kp) / SK_OBS) ** 2); Lk = np.exp(-0.5 * ((k_obs - kp) / sk_obs) ** 2); Lr = np.exp(-0.5 * (z / sr) ** 2)
        w = LK * Lk
        return dict(all=float(np.mean(w * Lr)), K_and_k=float(np.mean(w)), K=float(np.mean(LK)), k=float(np.mean(Lk)), rho=float(np.mean(Lr)),
                    m_b=[float(x) for x in np.percentile(np.random.default_rng(1).choice(m, 20000, p=w / w.sum()), [16, 50, 84])],
                    K_pred_at_m=[float(np.sum(w * Kp) / np.sum(w))], rho_pred=float(1.41 * M_A / R_A ** 3))

    tim_sig = sig * (s_perm_sd / s_err if s_perm_sd > s_err else 1.0)       # timing errors, inflated as the error of s is
    out["v3"] = {}
    for plab, plx in (("corr", PLX), ("raw", 1.2844182881697660)):
        a_ph = k["a0_mas"] / plx; R_F = sysj["host"][plab]["R_star"][2]; M_F = 1.25
        B = dict(a_phot_au=float(a_ph), R_F=float(R_F))
        # ---- roots. faint: F star 1.25 Msun as measured. bright: light-conserving (the two stars give the light of the one)
        F_tot = float(flux(M_F))

        def alpha_lc(MB, mb):
            fB = float(flux(MB)); fA = F_tot - fB
            if fA <= fB:
                return None
            MA = inv_flux(fA); Mt = MA + mb + MB; a_rel = (Mt * Pyr ** 2) ** (1 / 3); beta = fB / F_tot
            return a_rel * (MB / Mt - beta), MA, a_rel, beta
        mb1 = 0.15; root = None
        for _ in range(3):
            gB = np.linspace(0.60, 1.15, 1101); al_ = [alpha_lc(x, mb1) for x in gB]
            ok = [(x, v) for x, v in zip(gB, al_) if v is not None]
            xs = np.array([x for x, _ in ok]); av = np.array([v[0] for _, v in ok]); cr = np.where((av[:-1] - a_ph) * (av[1:] - a_ph) < 0)[0]
            assert len(cr) >= 1, "no light-conserving bright root"
            j = cr[-1]; MB = float(np.interp(0.0, sorted([av[j] - a_ph, av[j + 1] - a_ph]), [xs[j], xs[j + 1]] if av[j] < av[j + 1] else [xs[j + 1], xs[j]]))
            al, MA, a_rel, beta = alpha_lc(MB, mb1)
            # The root lies next to the 1.00-Msun node of the isochrone grid, where linear interpolation has a kink, and a difference over
            # one grid step of 0.0005 Msun takes the slope of one side only (third referee round). The slope is kept for the record
            # (central difference over +-0.002 Msun); the prior odds below no longer use it: they take the width of the mass interval
            # that maps onto a0 +- its error, which is exact across the kink.
            slope_one_step = float((av[j + 1] - av[j]) / (xs[j + 1] - xs[j])); slope = float((alpha_lc(MB + 0.002, mb1)[0] - alpha_lc(MB - 0.002, mb1)[0]) / 0.004)
            xs_root, av_root = xs.copy(), av.copy()
            bRP = float(flux(MB, "RP") / (flux(MA, "RP") + flux(MB, "RP")))
            R_A = R_F * np.sqrt(1 - beta) * (T_model(M_F) / T_model(MA)) ** 2          # same surface-brightness scaling as the single star
            mb1 = float(S.mass_from_K(np.array([K_OBS / (1 - bRP)]), np.array([MA]), np.array([87.65]))[0])
            root = dict(M_A=MA, M_B=MB, m_b=mb1, beta_G=float(beta), beta_RP=bRP, a_rel=float(a_rel), a_pair_au=float(a_rel * MB / (MA + mb1 + MB)), dalpha_dM=slope, dalpha_dM_one_grid_step=slope_one_step, R_A=float(R_A),
                        T_A=float(T_model(MA)), T_B=float(T_model(MB)), n_roots=int(len(cr)))
        # faint root on this branch
        md = np.linspace(0.1, 0.6, 5001); ad = np.array([alpha_over_plx(m_, m_)[0] for m_ in md]); MBf = float(np.interp(a_ph, ad, md))
        sl_f = float(np.interp(MBf + 0.005, md, ad) - np.interp(MBf - 0.005, md, ad)) / 0.01
        fr = dict(M_B=MBf, dalpha_dM=sl_f, a_pair_au=float(alpha_over_plx(MBf, MBf)[1] * MBf / (M_F + M_AB + MBf)))
        da = a_ph * A0_REL
        def interval(xg, ag, x_root, half=0.03):
            """width of the mass interval around x_root on which |alpha| lies within a0 +- its error"""
            q_ = np.abs(xg - x_root) < half; xq, aq = xg[q_], np.abs(ag[q_]); d_ = np.diff(aq); assert np.all(d_ > 0) or np.all(d_ < 0), "alpha is not monotonic near the root"
            o_ = np.argsort(aq); lo_, hi_ = np.interp([a_ph - da, a_ph + da], aq[o_], xq[o_]); assert aq.min() < a_ph - da and aq.max() > a_ph + da
            return float(abs(hi_ - lo_))
        fr["interval_width"] = interval(md, ad, MBf); root["interval_width"] = interval(xs_root, av_root, root["M_B"])
        B["faint_root"] = fr; B["bright_root_light_conserving"] = root
        print(f"[{plab}] photocentre orbit {a_ph:.4f} au. Faint root {MBf:.3f} Msun. Bright root with the light conserved: primary {root['M_A']:.3f} + companion {root['M_B']:.3f} Msun "
              f"({100 * root['beta_G']:.0f} % of the G light, {100 * root['beta_RP']:.0f} % of RP); primary radius {root['R_A']:.2f} Rsun; its orbit {root['a_pair_au']:.3f} au; transiting star then {root['m_b']:.3f} Msun")
        # ---- (1) K, radius ratio and transit density: one likelihood per hypothesis
        tl_ct = third_light_geometry(fit["k"][1], fit["b"][1], fit["aR"][1], root["beta_RP"]); tl = third_light_refit(fit["k"][1], fit["b"][1], fit["aR"][1], root["beta_RP"])
        tl_lo = third_light_geometry(fit["k"][1], fit["b"][0], fit["aR"][2], root["beta_RP"]); tl_hi = third_light_geometry(fit["k"][1], fit["b"][2], fit["aR"][0], root["beta_RP"])
        B["third_light_H1"] = dict(beta=root["beta_RP"], k=tl[0], b=tl[1], aR=tl[2], rho_factor=tl[3], rho_gcc=rho[1] * tl[3], refit_rms_ppm=tl[4], rho_factor_contact_times=tl_ct[3], aR_contact_times=tl_ct[2], rho_factor_at_b16=tl_lo[3], rho_factor_at_b84=tl_hi[3])
        J0 = joint_like(M_F, R_F, 0.0); J1 = joint_like(root["M_A"], root["R_A"], root["beta_RP"], rho_factor=tl[3]); J1u = joint_like(root["M_A"], root["R_A"], root["beta_RP"])
        B["joint_H0"], B["joint_H1"] = J0, J1; B["LR_data_H1_density_not_diluted"] = J1u["all"] / J0["all"]
        print(f"   third light under H1 ({100 * root['beta_RP']:.0f} %): the transit fit would give k {tl[0]:.4f}, b {tl[1]:.3f}, a/R* {tl[2]:.2f}, density x{tl[3]:.2f} = {rho[1] * tl[3]:.2f} g/cc "
              f"(factor {tl_lo[3]:.2f} and {tl_hi[3]:.2f} at the 16 % and 84 % impact parameters); joint factor with the undiluted density {B['LR_data_H1_density_not_diluted']:.3f}")
        B["LR_data_H1"] = dict(K_k_rho=J1["all"] / J0["all"], K_k=J1["K_and_k"] / J0["K_and_k"], K_alone=J1["K"] / J0["K"], k_alone=J1["k"] / J0["k"], rho_alone=J1["rho"] / J0["rho"])
        print(f"   K, k and density together: P(data|H1)/P(data|H0) = {B['LR_data_H1']['K_k_rho']:.3f}  (K and k only {B['LR_data_H1']['K_k']:.3f}; each alone: K {B['LR_data_H1']['K_alone']:.2f}, k {B['LR_data_H1']['k_alone']:.2f}, density {B['LR_data_H1']['rho_alone']:.2f}); "
              f"density predicted {J0['rho_pred']:.2f} (H0) and {J1['rho_pred']:.2f} (H1) g/cc against {rho[1]:.2f} from the transit")
        # ---- (2) transit times, three-body
        m_b0 = float(S.mass_from_K(np.array([K_OBS]), np.array([M_F]), np.array([87.65]))[0])
        scans = {"H0": NB.scan(M_F, m_b0, MBf, k["omega_deg"], k, E, tc, tim_sig, T0_EPH, P_IN),
                 "H1": NB.scan(root["M_A"], root["m_b"], root["M_B"], k["omega_deg"], k, E, tc, tim_sig, T0_EPH, P_IN)}
        if pairs and plab == "corr":
            p0 = pairs[0]
            scans["H2"] = NB.scan(p0["m1p"], 0.20, M_F, k["omega_deg"] + 180.0, k, E, tc, tim_sig, T0_EPH, P_IN)
        Tm = {}
        for h_, (rows_, chi_lin) in scans.items():
            full = NB.marginal(rows_, "chi2"); lto = NB.marginal(rows_, "chi2_light_time_only"); low = NB.marginal(rows_, "chi2", sel=lambda r: r["i_mut"] < 30)
            sel = [r for r in rows_ if r["i_mut"] < 39.2 or r["i_mut"] > 140.8]
            Tm[h_] = dict(L=full[0], chi2_min=full[1], n=full[2], L_light_time_only=lto[0], L_low_tilt=low[0], chi2_linear=chi_lin,
                          half_range_dyn=[float(min(r["half_range_dyn"] for r in sel)), float(max(r["half_range_dyn"] for r in sel))],
                          half_range_lt=float(np.median([r["half_range_lt"] for r in sel])))
        for h_ in Tm:
            Tm[h_]["LR_vs_H0"] = Tm[h_]["L"] / Tm["H0"]["L"]; Tm[h_]["LR_light_time_only"] = Tm[h_]["L_light_time_only"] / Tm["H0"]["L_light_time_only"]; Tm[h_]["LR_low_tilt"] = Tm[h_]["L_low_tilt"] / Tm["H0"]["L_low_tilt"]
            print(f"   timing, {h_}: three-body likelihood relative to H0 {Tm[h_]['LR_vs_H0']:.3f} (light time only {Tm[h_]['LR_light_time_only']:.3f}; tilts below 30 deg {Tm[h_]['LR_low_tilt']:.3f}); "
                  f"dynamical half-range {Tm[h_]['half_range_dyn'][0]:.1f}-{Tm[h_]['half_range_dyn'][1]:.1f} min, light time {Tm[h_]['half_range_lt']:.1f} min after the linear ephemeris; best chi2 {Tm[h_]['chi2_min']:.1f} (linear ephemeris {Tm[h_]['chi2_linear']:.1f})")
        B["timing_nbody"] = Tm
        # the same with the timing errors inflated by 1.74 only (no second inflation)
        sc1 = {"H0": NB.scan(M_F, m_b0, MBf, k["omega_deg"], k, E, tc, sig, T0_EPH, P_IN), "H1": NB.scan(root["M_A"], root["m_b"], root["M_B"], k["omega_deg"], k, E, tc, sig, T0_EPH, P_IN)}
        if pairs and plab == "corr":
            sc1["H2"] = NB.scan(pairs[0]["m1p"], 0.20, M_F, k["omega_deg"] + 180.0, k, E, tc, sig, T0_EPH, P_IN)
        L1_ = {h_: NB.marginal(rows_, "chi2") for h_, (rows_, _) in sc1.items()}
        B["timing_nbody_inflation_1p74_only"] = {h_: dict(LR_vs_H0=L1_[h_][0] / L1_["H0"][0], chi2_min=L1_[h_][1], chi2_linear=sc1[h_][1]) for h_ in sc1}
        B["timing_inflation"] = dict(first=INFL, second=float(s_perm_sd / s_err if s_perm_sd > s_err else 1.0), total=float(INFL * (s_perm_sd / s_err if s_perm_sd > s_err else 1.0)))
        print("   timing with errors x1.74 only: " + "; ".join(f"{h_} {v['LR_vs_H0']:.4f}" for h_, v in B["timing_nbody_inflation_1p74_only"].items()) + f"; chi2 of the linear ephemeris {sc1['H0'][1]:.1f}; second inflation {B['timing_inflation']['second']:.3f}")
        # ---- (3) colour and absolute magnitude (night3_cmd.py)
        Ci = CMD.likelihood_ratio(root["beta_G"], plx); Cc = CMD.likelihood_ratio(root["beta_G"], plx, correlated=True)
        C1 = dict(Ci, LR_by_prior={kk: max(Ci["LR_by_prior"][kk], Cc["LR_by_prior"][kk]) for kk in Ci["LR_by_prior"]})      # adopt the version kinder to H1
        B["cmd_H1"] = dict(beta_G=root["beta_G"], LR_by_prior=C1["LR_by_prior"], LR_independent=Ci["LR_by_prior"], LR_correlated=Cc["LR_by_prior"], LR_at_AG_0=max(Ci["LR_at_AG_0"], Cc["LR_at_AG_0"]),
                           LR_at_AG_0p24=max(Ci["LR_at_AG_0p24"], Cc["LR_at_AG_0p24"]), n_local=Ci["n_local"], sample=Ci["sample"],
                           at_0p24=next(g_ for g_ in Ci["grid"] if abs(g_["A_G"] - 0.24) < 1e-6), at_0=Ci["grid"][0], grid=Ci["grid"],
                           LR_vs_AG=[[g_["A_G"], (max(g_["L1"], gc_["L1"]) / g_["L0"] if g_["L0"] > 0 else None)] for g_, gc_ in zip(Ci["grid"], Cc["grid"])])
        print("   colour-magnitude, H1 (larger of independent and correlated colours): " + "; ".join(f"{v:.4f} ({kk})" for kk, v in C1["LR_by_prior"].items())
              + "  [independent " + ", ".join(f"{v:.4f}" for v in Ci["LR_by_prior"].values()) + "; correlated " + ", ".join(f"{v:.4f}" for v in Cc["LR_by_prior"].values()) + "]")
        # ---- prior odds of the bright root: number of companions per unit mass at each root, times the width of the mass interval that maps onto the measured photocentre orbit
        qf, qb = MBf / (M_F + M_AB), root["M_B"] / (root["M_A"] + root["m_b"])
        wr_ = root["interval_width"] / fr["interval_width"]
        pri = {"flat in mass ratio": wr_, "falling as q^-0.5": wr_ * (qb / qf) ** -0.5}
        B["prior_odds_H1"] = dict(pri, q_faint=float(qf), q_bright=float(qb), from_local_slopes=float(abs(sl_f) / abs(root["dalpha_dM"])), from_one_grid_step=float(abs(sl_f) / abs(root["dalpha_dM_one_grid_step"])), a0_rel_err=A0_REL)
        # ---- posterior of H1 for every combination
        P = {}
        for pl_, po in pri.items():
            for cl_, lc in C1["LR_by_prior"].items():
                for tl_, lt_ in (("three-body timing", Tm["H1"]["LR_vs_H0"]),):
                    od = po * lt_ * B["LR_data_H1"]["K_k_rho"] * lc
                    P[f"{pl_} | {cl_}"] = dict(odds=float(od), P_H1=float(od / (1 + od)), without_colour=float(po * lt_ * B["LR_data_H1"]["K_k_rho"] / (1 + po * lt_ * B["LR_data_H1"]["K_k_rho"])))
        B["P_H1"] = P
        # ---- sensitivity of the colour factor (adopted version: the larger of independent and same-rank colours)
        NBK, NBB, SHK = "neighbours: F and G stars within 1 deg and 75 pc in distance", "neighbours, minus the near-field median", "StarHorse extinctions of the same neighbours"
        other = pri["flat in mass ratio"] * Tm["H1"]["LR_vs_H0"] * B["LR_data_H1"]["K_k_rho"]

        def adopted(**kw):
            a_ = CMD.likelihood_ratio(root["beta_G"], plx, **kw); b_ = CMD.likelihood_ratio(root["beta_G"], plx, correlated=True, **kw)
            f_ = {kk: max(a_["LR_by_prior"][kk], b_["LR_by_prior"][kk]) for kk in a_["LR_by_prior"]}
            return dict(factor=f_.get(NBK), factor_bias_subtracted=f_.get(NBB), factor_starhorse=f_.get(SHK), factor_no_extinction=max(a_["LR_at_AG_0"] or 0.0, b_["LR_at_AG_0"] or 0.0),
                        factor_independent=a_["LR_by_prior"].get(NBK), n_local=a_["n_local"],
                        P_H1=float(other * f_[NBK] / (1 + other * f_[NBK])), P_H1_bias_subtracted=float(other * f_[NBB] / (1 + other * f_[NBB])))
        mh_spec, mh_phot = CMD.load_local_mh(); Gd4, cd4 = CMD.load_target_dr4()
        var = {"adopted": adopted(), "kernel 0.012": adopted(h=0.012), "kernel 0.03": adopted(h=0.03), "window 0.20": adopted(dM=0.20), "DR4 photometry of the target": adopted(G=Gd4, bprp=cd4),
               "[M/H] -0.35 to -0.05": adopted(sel=(mh_spec > -0.35) & (mh_spec < -0.05)), "[M/H] -0.50 to -0.20": adopted(sel=(mh_spec > -0.50) & (mh_spec < -0.20)), "[M/H] below -0.30": adopted(sel=mh_spec < -0.30)}
        # several unfavourable choices at once (third referee round): what the choices that raise the factor give together
        var["kernel 0.03 and [M/H] below -0.30"] = adopted(h=0.03, sel=mh_spec < -0.30)
        var["kernel 0.03, [M/H] below -0.30 and DR4 photometry"] = adopted(h=0.03, sel=mh_spec < -0.30, G=Gd4, bprp=cd4)
        var["kernel 0.03, window 0.20, [M/H] below -0.30 and DR4 photometry"] = adopted(h=0.03, dM=0.20, sel=mh_spec < -0.30, G=Gd4, bprp=cd4)
        var["StarHorse extinction"] = dict(var["adopted"], factor=var["adopted"]["factor_starhorse"], P_H1=float(other * var["adopted"]["factor_starhorse"] / (1 + other * var["adopted"]["factor_starhorse"])))
        var["no extinction"] = dict(var["adopted"], factor=var["adopted"]["factor_no_extinction"], P_H1=float(other * var["adopted"]["factor_no_extinction"] / (1 + other * var["adopted"]["factor_no_extinction"])))
        B["cmd_sensitivity"] = dict(other_factors=float(other), variants=var, local_mh=dict(n_gspspec=int(np.isfinite(mh_spec).sum()), median_gspspec=float(np.nanmedian(mh_spec)), median_gspphot=float(np.nanmedian(mh_phot))),
                                    target_dr4=dict(G=Gd4, bp_rp=cd4))
        for nm_, v_ in var.items():
            print(f"   colour sensitivity [{nm_}] (n = {v_['n_local']}): factor {v_['factor']:.4f} -> P(H1) {100 * v_['P_H1']:.2f} %; bias subtracted {v_['factor_bias_subtracted']:.4f} -> {100 * v_['P_H1_bias_subtracted']:.2f} %")
        for kk, v in P.items():
            print(f"   P(bright root) [{kk}] = {100 * v['P_H1']:.2f} %   (without the colour test {100 * v['without_colour']:.1f} %)")
        out["v3"][plab] = B

    # ---------------------------------------------------------------- H2 and H3 (corrected-parallax branch)
    Bc = out["v3"]["corr"]
    # light-time scale predicted by H1: from the light-conserving root (v3 used the withdrawn configuration)
    hk = "H1 bright companion, eclipses on the F star"; T["hyp"][hk]["s_pred_withdrawn_configuration"] = T["hyp"][hk]["s_pred"]
    sH1 = Bc["bright_root_light_conserving"]["a_pair_au"] / Bc["a_phot_au"]; z_ = (s_hat - sH1) / s_use
    T["hyp"][hk].update(s_pred=float(sH1), z=float(z_), chi2=float(z_ ** 2), LR_vs_H0=float(np.exp(-0.5 * (z_ ** 2 - c0))))
    print(f"H1 light-time scale from the light-conserving root: s = {sH1:+.3f} (was {T['hyp'][hk]['s_pred_withdrawn_configuration']:+.3f})")
    acc = json.load(open(f"{PROJ}/results/dr4_night2_accel.json")); wid = json.load(open(f"{PROJ}/results/dr4_night2_gaia_width.json"))
    # amplitude under H2 (the pair fixed by the astrometry) and H3 (pairs that matched the light curve before DR4), as in v2
    dens = lambda Kp: float(np.mean(np.exp(-0.5 * ((K_OBS - Kp) / SK_OBS) ** 2)))
    mr = np.array(syn["mass_from_radius_alone"]["corr (741 pc)"], float); m_b = rng.normal(mr[len(mr) // 2], (mr[-2] - mr[1]) / 2, n)
    L0K = dens(K1(rng.normal(1.25, 0.08, n), np.clip(m_b, 0.05, 0.3)))
    m1p = np.clip(rng.normal(1.08, 0.11, n), 0.7, 1.39); m2p = np.clip(rng.normal(0.20, 0.025, n), 0.1, 0.4)
    bRPp = flux(m1p, "RP") / (flux(M_F, "RP") + flux(m1p, "RP")); K_blend = bRPp * K1(m1p, m2p); L3K = dens(K_blend)
    H2 = {}
    if pairs:
        p0 = pairs[0]
        K_H2 = np.clip(p0["beta_RP"] * rng.normal(1.0, 0.15, n), 0.05, 0.95) * K1(p0["m1p"], np.clip(rng.normal(0.20, 0.025, n), 0.1, 0.4)); L2K = dens(K_H2)
        C2 = CMD.likelihood_ratio(p0["beta_G"], PLX); _c = CMD.likelihood_ratio(p0["beta_G"], PLX, correlated=True)
        C2 = dict(C2, LR_by_prior={kk: max(C2["LR_by_prior"][kk], _c["LR_by_prior"][kk]) for kk in C2["LR_by_prior"]}, LR_at_AG_0=max(C2["LR_at_AG_0"], _c["LR_at_AG_0"]))
        H2 = dict(excess_light_mag=float(2.5 * np.log10(1.0 / (1.0 - p0["beta_G"]))), K_pred=[float(np.mean(K_H2)), float(np.std(K_H2))], LR_amplitude=L2K / L0K, LR_timing=Bc["timing_nbody"]["H2"]["LR_vs_H0"], LR_timing_light_time_only=Bc["timing_nbody"]["H2"]["LR_light_time_only"],
                  cmd=dict(beta_G=p0["beta_G"], LR_by_prior=C2["LR_by_prior"], LR_at_AG_0=C2["LR_at_AG_0"]))
    # H3: detectability of a wider bright pair, as in v2
    Mi_, Gi_, _ = iso(); MGF = syn["abs_G_of_F_star"]; Dpc = 1000.0 / PLX
    a = 10 ** rng.normal(np.log10(55.0), 1.52, n); keep = (a > 7) & (a < 20000); a = a[keep]; m1 = m1p[keep]; mtot = m1 + m2p[keep]
    s_ = a * np.sqrt(1 - rng.uniform(-1, 1, len(a)) ** 2); sm = s_ / Dpc * 1000.0
    dG = -2.5 * np.log10(flux(m1) / flux(M_F)); f = 10 ** (-0.4 * dG)
    ra, ma = np.array(acc["mass_limit_95"]["r_au"]), np.array(acc["mass_limit_95"]["m4_Msun"])
    d_acc = (a <= ra.max()) & (mtot > np.interp(a, ra, ma)); d_wid = (sm >= 15) & (sm <= 90) & (f / (1 + f) ** 2 * sm ** 2 > wid["fs2_limit_mas2_99p7"])
    Lm = syn["fourth_star_image_limits"]; rho_ = np.array([x["rho_mas"] for x in Lm]); dgl = np.array([x["delta_G"] for x in Lm]); oo = np.argsort(rho_)
    d_img = (sm >= rho_.min()) & (sm <= rho_.max()) & (dG < np.interp(sm, rho_[oo], dgl[oo])); d_cat = (sm > 2000)
    det = d_acc | d_wid | d_img | d_cat; f_esc = float(1 - det.mean()); bet3 = float(np.median(f / (1 + f)))
    C3 = CMD.likelihood_ratio(bet3, PLX); _c = CMD.likelihood_ratio(bet3, PLX, correlated=True)
    C3 = dict(C3, LR_by_prior={kk: max(C3["LR_by_prior"][kk], _c["LR_by_prior"][kk]) for kk in C3["LR_by_prior"]}, LR_at_AG_0=max(C3["LR_at_AG_0"], _c["LR_at_AG_0"]))
    H3 = dict(n=int(len(a)), escape_fraction=f_esc, delta_G_of_pair=[float(x) for x in np.percentile(dG, [16, 50, 84])], K_pred=[float(np.mean(K_blend)), float(np.std(K_blend))], LR_amplitude=L3K / L0K,
              hidden_true_sep_au=[float(x) for x in np.percentile(a[~det], [16, 50, 84])], cmd=dict(beta_G=bet3, LR_by_prior=C3["LR_by_prior"], LR_at_AG_0=C3["LR_at_AG_0"]))
    out["H2"], out["H3"] = H2, H3
    # ---- H2 with the light conserved (third referee round). Above, the pair stands beside an unchanged F star of 1.25 Msun, so that
    # the system would be brighter than observed by H2["excess_light_mag"]; H1 was corrected for exactly this in the second round.
    # Here the eclipsed star m1 (with its small companion mb) and the other star MA together give the observed light, m1 being the
    # fainter of the two. (The solution in which the eclipsed star is the brighter one is H1 itself.) Everything else as for H1:
    # joint likelihood of K, k and the density with the dilution of this configuration, three-body timing, prior odds from the
    # width of the mass interval that maps onto a0 +- its error.
    F_tot = float(flux(M_F)); a_phc, R_Fc = Bc["a_phot_au"], Bc["R_F"]; da_c = a_phc * A0_REL

    def alpha_h2(m1, mb):
        f1 = float(flux(m1)); fA = F_tot - f1
        if fA <= f1:
            return None
        MA = inv_flux(fA); Mt = MA + m1 + mb; a_rel = (Mt * Pyr ** 2) ** (1 / 3)
        return a_rel * ((m1 + mb) / Mt - f1 / F_tot), MA, a_rel, f1 / F_tot

    def h2_roots(mb):
        g1 = np.linspace(0.60, 1.20, 1201); vv = [(x, alpha_h2(x, mb)) for x in g1]; vv = [(x, v) for x, v in vv if v is not None]
        x1 = np.array([x for x, _ in vv]); a1 = np.abs(np.array([v[0] for _, v in vv])); cr = np.where((a1[:-1] - a_phc) * (a1[1:] - a_phc) < 0)[0]
        return x1, a1, [float(x1[j] + (a_phc - a1[j]) * (x1[j + 1] - x1[j]) / (a1[j + 1] - a1[j])) for j in cr]
    H2L = []
    x1, a1, r0 = h2_roots(0.15)
    for m1_0 in r0:
        m1, mb2 = m1_0, 0.15
        for _ in range(4):
            x1, a1, rr_ = h2_roots(mb2); m1 = min(rr_, key=lambda z_: abs(z_ - m1)); al2, MA2, arel2, bG2 = alpha_h2(m1, mb2)
            bRP2 = float(flux(m1, "RP") / (flux(MA2, "RP") + flux(m1, "RP"))); mb2 = float(S.mass_from_K(np.array([K_OBS / bRP2]), np.array([m1]), np.array([87.65]))[0])
        q_ = np.abs(x1 - m1) < 0.03; xq, aq = x1[q_], a1[q_]; o_ = np.argsort(aq); mono = bool(np.all(np.diff(aq) > 0) or np.all(np.diff(aq) < 0))
        wid2 = float(abs(np.diff(np.interp([a_phc - da_c, a_phc + da_c], aq[o_], xq[o_]))[0])) if mono and aq.min() < a_phc - da_c and aq.max() > a_phc + da_c else None
        R1 = float(R_Fc * np.sqrt(bG2) * (T_model(M_F) / T_model(m1)) ** 2); tl2 = third_light_refit(fit["k"][1], fit["b"][1], fit["aR"][1], 1 - bRP2)
        J2 = joint_like(m1, R1, 1 - bRP2, rho_factor=tl2[3]); J0c = Bc["joint_H0"]
        rows2, chi_lin2 = NB.scan(m1, mb2, MA2, k["omega_deg"] + 180.0, k, E, tc, tim_sig, T0_EPH, P_IN); LRt2 = float(NB.marginal(rows2, "chi2")[0] / Bc["timing_nbody"]["H0"]["L"])
        Cc2 = CMD.likelihood_ratio(bG2, PLX); _c = CMD.likelihood_ratio(bG2, PLX, correlated=True); LRc2 = {kk: max(Cc2["LR_by_prior"][kk], _c["LR_by_prior"][kk]) for kk in Cc2["LR_by_prior"]}
        od = (wid2 / Bc["faint_root"]["interval_width"]) if wid2 else None; LRd2 = float(J2["all"] / J0c["all"]); w_ = od * LRt2 * LRd2 if od else None
        H2L.append(dict(m1=float(m1), m_b=mb2, M_other=float(MA2), beta_G_pair=float(bG2), beta_RP_pair=bRP2, a_rel=float(arel2), R1=R1, T1=float(T_model(m1)), T_other=float(T_model(MA2)),
                        total_light_over_observed=float((flux(m1) + flux(MA2)) / F_tot), third_light=dict(k=tl2[0], b=tl2[1], aR=tl2[2], rho_factor=tl2[3], rms_ppm=tl2[4]),
                        K_true=float(K1(m1, mb2)), LR_data=LRd2, LR_K_alone=float(J2["K"] / J0c["K"]), LR_timing=LRt2, LR_colour=LRc2, interval_width=wid2, prior_odds=od,
                        P_without_colour=(float(w_ / (1 + w_)) if w_ else None), P_with_colour=({kk: float(w_ * v / (1 + w_ * v)) for kk, v in LRc2.items()} if w_ else None)))
        h_ = H2L[-1]
        print(f"H2 with the light conserved: eclipsed star {m1:.3f} + {mb2:.3f} Msun ({100 * bG2:.0f} % of the G light), other star {MA2:.3f} Msun; third light {100 * (1 - bRP2):.0f} % -> k {tl2[0]:.3f}, b {tl2[1]:.3f}, density x{tl2[3]:.2f} (rms {tl2[4]:.0f} ppm); "
              f"factors: prior {od if od is None else round(od, 3)}, timing {LRt2:.4f}, K-k-density {LRd2:.3f} (K alone {h_['LR_K_alone']:.3f}); P without colour {None if w_ is None else round(100 * w_ / (1 + w_), 3)} %; "
              f"with colour (neighbours) {None if w_ is None else round(100 * h_['P_with_colour']['neighbours: F and G stars within 1 deg and 75 pc in distance'], 4)} %")
    out["H2_light_conserving"] = dict(roots=H2L, n_roots=len(H2L), note="eclipses on the fainter of two stars that together give the observed light; the solution with the eclipses on the brighter star is H1")
    prior = rep["E"]["prior"]; pi_seb, pi_star = prior["SEB"], prior["VLMS"]
    # H2 with prior odds built as for H1: the width of the mass interval that maps onto the measured photocentre orbit (flat in mass ratio).
    # Whether the F star or the companion hosts the 11.6-d eclipsing star is taken as equally likely a priori.
    if pairs:
        jj_ = int(j_h2[0]); sl2 = float((sol_h2[jj_ + 1] - sol_h2[jj_]) / (m1p_grid[jj_ + 1] - m1p_grid[jj_])); sl_f0 = Bc["faint_root"]["dalpha_dM"]
        od2 = abs(sl_f0) / abs(sl2); w2a = od2 * H2["LR_timing"] * H2["LR_amplitude"]
        H2["prior_odds_mass_interval"] = float(od2); H2["P_H2_mass_interval_prior_without_colour"] = float(w2a / (1 + w2a))
        H2["P_H2_mass_interval_prior"] = {cl_: float(w2a * lc_ / (1 + w2a * lc_)) for cl_, lc_ in H2["cmd"]["LR_by_prior"].items()}
        print(f"H2 with prior odds from the mass interval ({od2:.3f}): P(H2) without the colour test {100 * H2['P_H2_mass_interval_prior_without_colour']:.2f} %; with it " + "; ".join(f"{100 * v:.4f} %" for v in H2["P_H2_mass_interval_prior"].values()))
    PF = {}
    for cl_ in C3["LR_by_prior"]:
        w2 = pi_seb * H2["LR_timing"] * H2["LR_amplitude"] if H2 else 0.0; w3 = pi_seb * f_esc * H3["LR_amplitude"]
        nc = dict(P_H2=w2 / (pi_star + w2 + w3), P_H3=w3 / (pi_star + w2 + w3))
        w2c = w2 * (H2["cmd"]["LR_by_prior"][cl_] if H2 else 0.0); w3c = w3 * C3["LR_by_prior"][cl_]
        PF[cl_] = dict(P_H2=w2c / (pi_star + w2c + w3c), P_H3=w3c / (pi_star + w2c + w3c), P_on_F=pi_star / (pi_star + w2c + w3c), without_colour=dict(nc, P_on_F=1 - nc["P_H2"] - nc["P_H3"]))
    out["P_eclipses_on_F"] = PF
    if H2:
        print(f"H2: amplitude factor {H2['LR_amplitude']:.3f}; timing (three-body) {H2['LR_timing']:.4f} (light time only {H2['LR_timing_light_time_only']:.3f}); colour-magnitude " + "; ".join(f"{v:.4f}" for v in H2["cmd"]["LR_by_prior"].values()))
    print(f"H3: escape fraction {f_esc:.4f}; amplitude factor {H3['LR_amplitude']:.3f}; colour-magnitude " + "; ".join(f"{v:.4f}" for v in C3["LR_by_prior"].values()))
    for cl_, v in PF.items():
        print(f"   eclipses on the F star [{cl_}]: {100 * v['P_on_F']:.3f} %  (H2 {100 * v['P_H2']:.4f} %, H3 {100 * v['P_H3']:.4f} %); without the colour test {100 * v['without_colour']['P_on_F']:.2f} %")
    out["note_v3"] = ("H2 and H3 are each given the whole pre-DR4 probability of a bound eclipsing pair (2.9 %) against the pre-DR4 probability of a star on the F star; "
                      "the probabilities are estimates conditional on those priors, not bounds")
    json.dump(out, open(f"{PROJ}/results/dr4_night3_alternatives.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
