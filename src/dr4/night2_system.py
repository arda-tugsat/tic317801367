"""EXPLORATORY (2026-12-04; NOT pre-registered): one consistent Monte Carlo of the whole TIC 317801367 system.

Inputs are measurements made in this project (results/*.json, the frozen report, DR4 catalogue tables on disk); every
systematic choice is a labelled branch, not a hidden default:
  parallax   : "corr"  = orbit-fit parallax 1.2844 +- 0.0081 minus the archive's tentative bias (-0.0651)  -> 1.3495 mas
               "raw"   = 1.2844 +- 0.0081 mas (no zero-point correction)
  K_b        : "joint" = 8.16 +- 1.38 km/s (outer orbit in the model; exploratory)
               "prereg"= K from the frozen pipeline's control-jitter fit in report.json (pre-registered model)
               "robust"= Student-t fit 8.11 +- 1.84 km/s
  host       : R* from Gaia DR4 GSP-Phot (1.4035 Rsun at 769.4 pc, Teff 6535 K) rescaled linearly with distance, with a
               5 % error for Teff/extinction; M* = 1.25 +- 0.08 Msun (DR4 FLAME 1.22, GSP-Phot 1.21, paper 1.29).
Outputs (results/dr4_night2_system.json): masses, radii, separations, luminosity ratios, the mass-radius comparison with
BHAC15, class probabilities for b (planet / brown dwarf / star), Galactic space motion, stability and timescales.
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
LIVE = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live"
BHAC = "C:/Users/tugsat/AppData/Local/exo-hunt/fresh/bhac15"
G_SI, MSUN, RSUN, AU, DAY, YEAR = 6.674e-11, 1.989e30, 6.957e8, 1.495978707e11, 86400.0, 365.25
MJ = 1.0 / 1047.57
P_IN = 11.6245058
N_MC = 200000
Q = (2.5, 16, 50, 84, 97.5)


def q(x):
    return [float(v) for v in np.nanpercentile(x, Q)]


def bhac15(fname, age):
    """rows (M, Teff, logL, logg, R, ...mags) of one BHAC15 isochrone"""
    rows, on = [], False
    for line in open(f"{BHAC}/{fname}"):
        if "t (Gyr)" in line:
            on = abs(float(line.split("=")[1]) - age) < 1e-6
            continue
        if on and line.strip() and not line.lstrip().startswith("!"):
            try:
                rows.append([float(x) for x in line.split()])
            except ValueError:
                pass
    return np.array(rows)


def mass_from_K(K, M1, inc_deg, P=P_IN, e=0.0):
    f = P * DAY * (K * 1e3) ** 3 * (1 - e ** 2) ** 1.5 / (2 * np.pi * G_SI) / MSUN
    s3 = np.sin(np.radians(inc_deg)) ** 3
    m = np.full_like(K, 0.1)
    for _ in range(100):
        m = (f * (M1 + m) ** 2 / s3) ** (1 / 3)
    return m


def tertiary_mass(a0_mas, plx_mas, P_d, M_in, beta=0.0):
    """Solve a0 = a_rel * plx * (M3/Mtot - beta), a_rel^3 = Mtot P^2 for M3 (the low, dark-companion branch)."""
    a0_au = a0_mas / plx_mas; Py = P_d / YEAR
    m3 = np.full_like(a0_au, 0.27)
    for _ in range(200):
        Mt = M_in + m3
        m3 = (a0_au / (Mt * Py ** 2) ** (1 / 3) + beta) * Mt
    return m3


def main():
    rng = np.random.default_rng(20261204)
    rep = json.load(open(f"{LIVE}/report/report.json"))
    kep = rep["B"]["kep"]; post = rep["B"]["kep_posterior"]; boot = rep["B"]["kep_boot_sd"]
    rv = json.load(open(f"{PROJ}/results/dr4_night2_rv.json"))
    out = dict(n_mc=N_MC, inputs={})

    # ---------------------------------------------------------------- host star
    plx_fit = rng.normal(kep["plx"], kep["plx_err"], N_MC)
    bias = -0.06510929760035476
    plx = {"corr": plx_fit - bias, "raw": plx_fit}
    Ms = rng.normal(1.25, 0.08, N_MC)
    host = {}
    for lab, p in plx.items():
        d = 1000.0 / p
        Rs = 1.4035 * d / 769.382 * rng.normal(1.0, 0.05, N_MC)
        host[lab] = dict(d=d, Rs=Rs)
        out.setdefault("host", {})[lab] = dict(parallax_mas=q(p), distance_pc=q(d), R_star=q(Rs), M_star=q(Ms),
                                               rho_star_gcc=q(1.4097 * Ms / Rs ** 3), logg=q(np.log10(G_SI * Ms * MSUN / (Rs * RSUN) ** 2 * 100)),
                                               L_star=q(Rs ** 2 * (6535.3 / 5772) ** 4))
    out["host"]["rho_star_from_transit_gcc"] = [0.722, 0.938, 1.360]
    out["host"]["note"] = "R* = Gaia DR4 GSP-Phot radius rescaled with distance (+-5 %); transit density is the paper's free-rho fit (16/50/84 %)"

    # ---------------------------------------------------------------- inner companion
    inc = rng.normal(87.65, 0.45, N_MC)
    C = rep["C"]
    Kset = {"joint": (rv["headline"]["K_b"], rv["headline"]["sigma_K_b"]),
            "prereg": (C["control_jitter"]["K"], C["control_jitter"]["sigma_K"]),
            "prereg_target_jitter": (C["target_jitter"]["K"], C["target_jitter"]["sigma_K"]),
            "robust_t": (rv["robustness"]["student_t"]["K_b"], rv["robustness"]["student_t"]["sigma"])}
    out["inputs"]["K_kms"] = {k: list(v) for k, v in Kset.items()}
    k_rr = rng.normal(0.10736, 0.0030, N_MC)
    inner = {}
    iso = {a: bhac15("BHAC15_iso.2mass", a) for a in (1.0, 2.0, 3.0, 5.0, 8.0)}
    for klab, (K0, sK) in Kset.items():
        K = rng.normal(K0, sK, N_MC); ok = K > 0
        m2 = np.full(N_MC, np.nan); m2[ok] = mass_from_K(K[ok], Ms[ok], inc[ok])
        a_in = ((Ms + np.nan_to_num(m2, nan=0.1)) * (P_IN / YEAR) ** 2) ** (1 / 3)
        d_ = dict(K=q(K), M_b_Msun=q(m2), M_b_MJ=q(m2 / MJ), q_in=q(m2 / Ms), a_in_au=q(a_in),
                  P_lt_13MJ=float(np.nanmean(m2 < 13 * MJ)), P_lt_HBL_0p075=float(np.nanmean(m2 < 0.075)), P_lt_0p08=float(np.nanmean(m2 < 0.080)),
                  P_K_negative=float(np.mean(~ok)))
        for plab in plx:
            Rb = k_rr * host[plab]["Rs"]
            d_[f"R_b_Rsun[{plab}]"] = q(Rb); d_[f"R_b_RJ[{plab}]"] = q(Rb / 0.10276)        # IAU nominal equatorial radius (71,492 km), as in the paper; was the mean radius until 01:58
            # model radius at the drawn mass, age 3 Gyr (2-8 Gyr differ by < 1 % above 0.09 Msun: checked below)
            t = iso[3.0]; Rmod = np.interp(m2, t[:, 0], t[:, 4])
            d_[f"R_obs_over_BHAC15_3Gyr[{plab}]"] = q(Rb / Rmod)
            d_[f"rho_b_gcc[{plab}]"] = q(1.4097 * m2 / Rb ** 3)
        inner[klab] = d_
    out["inner"] = inner
    out["bhac15_radius_Rsun"] = {f"{a} Gyr": {f"{m:.3f}": float(np.interp(m, iso[a][:, 0], iso[a][:, 4])) for m in (0.072, 0.075, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.15, 0.20, 0.25, 0.27, 0.30)} for a in iso}
    out["bhac15_teff_K"] = {f"{a} Gyr": {f"{m:.3f}": float(np.interp(m, iso[a][:, 0], iso[a][:, 1])) for m in (0.075, 0.09, 0.10, 0.11, 0.12, 0.13, 0.25, 0.27, 0.30)} for a in (3.0,)}

    # ---------------------------------------------------------------- class probabilities for b (prior x likelihood on a mass grid)
    # Prior: the paper's v3.2 class prior restricted to "transit on the F star" (GP 0.1726, BD 0.1434, VLMS 0.6554),
    # log-uniform in mass inside each class: planet 0.3-13 MJ, brown dwarf 13-78.6 MJ (0.075 Msun), star 0.075-0.20 Msun.
    pri = {"planet": (0.3 * MJ, 13 * MJ, 0.1726), "brown dwarf": (13 * MJ, 0.075, 0.1434), "star": (0.075, 0.20, 0.6554)}
    cls = {}
    for klab, (K0, sK) in Kset.items():
        for like in ("gauss", "student_t4"):
            w = {}
            for c, (lo, hi, p0) in pri.items():
                m = np.exp(rng.uniform(np.log(lo), np.log(hi), 40000))
                M1 = rng.normal(1.25, 0.08, 40000); ii = np.radians(rng.normal(87.65, 0.45, 40000))
                Kp = (2 * np.pi * G_SI / (P_IN * DAY)) ** (1 / 3) * m * MSUN * np.sin(ii) / ((M1 + m) * MSUN) ** (2 / 3) / 1e3
                z = (K0 - Kp) / sK
                L = np.exp(-0.5 * z ** 2) if like == "gauss" else (1 + z ** 2 / 4) ** (-2.5)
                w[c] = p0 * float(np.mean(L))
            tot = sum(w.values())
            cls[f"{klab}/{like}"] = {c: w[c] / tot for c in w}
    out["class_probabilities_b"] = cls
    out["class_prior"] = {c: v[2] for c, v in pri.items()}

    # ---------------------------------------------------------------- outer companion
    a0 = rng.normal(kep["a0_mas"], boot["a0_mas"], N_MC); Pout = rng.normal(kep["P_d"], boot["P_d"], N_MC)
    i_out = rng.normal(np.median(post["i_deg"]), (post["i_deg"][3] - post["i_deg"][1]) / 2, N_MC)
    isoG = bhac15("BHAC15_iso.GAIA", 3.0)                # columns: M Teff logL g R Li ... G_RVS G G_BP G_RP (last four)
    outer = {}
    for plab, p in plx.items():
        for klab in ("joint", "prereg"):
            K0, sK = Kset[klab]
            m2 = mass_from_K(np.clip(rng.normal(K0, sK, N_MC), 0.5, None), Ms, inc)
            M_in = Ms + m2
            m3 = tertiary_mass(a0, p, Pout, M_in)
            # light of the tertiary in G if it is a main-sequence M dwarf (BHAC15, 3 Gyr): second iteration with beta
            MG3 = np.interp(m3, isoG[:, 0], isoG[:, -3])
            MG_F = 13.088947 - 5 * np.log10(host[plab]["d"] / 10) - 0.2427
            beta = 10 ** (-0.4 * (MG3 - MG_F)); beta = beta / (1 + beta)
            m3b = tertiary_mass(a0, p, Pout, M_in, beta=beta)
            Mt = M_in + m3b
            a_rel = (Mt * (Pout / YEAR) ** 2) ** (1 / 3)
            a_in = (M_in * (P_IN / YEAR) ** 2) ** (1 / 3)
            K_in_pair = 2 * np.pi * (m3b / Mt) * a_rel * AU * np.sin(np.radians(i_out)) / (Pout * DAY * np.sqrt(1 - kep["e"] ** 2)) / 1e3
            tkl = 2 * (Pout / YEAR) ** 2 / (3 * np.pi * (P_IN / YEAR)) * (Mt / m3b) * (1 - kep["e"] ** 2) ** 1.5
            ltte = (m3b / Mt) * a_rel * np.sin(np.radians(i_out)) * 499.004784 / 60.0
            MK3 = np.interp(m3b, iso[3.0][:, 0], iso[3.0][:, -1])
            outer[f"{plab}/{klab}"] = dict(M3_dark=q(m3), M3_Mdwarf=q(m3b), flux_fraction_G=q(beta), M_total=q(Mt), a_out_au=q(a_rel), a_out_mas=q(a_rel * p),
                                           a_ratio=q(a_rel / a_in), P_ratio=q(Pout / P_IN), q_out=q(m3b / M_in), K_pair_kms=q(K_in_pair),
                                           t_KL_yr=q(tkl), LTTE_semi_amp_min=q(ltte), abs_MG_tertiary=q(MG3), abs_MK_tertiary=q(MK3),
                                           periastron_au=q(a_rel * (1 - kep["e"])),
                                           mardling_aarseth_crit=q(2.8 * ((1 + m3b / M_in) * (1 + kep["e"]) / np.sqrt(1 - kep["e"])) ** 0.4),
                                           stability_margin=q(a_rel * (1 - kep["e"]) / a_in / (2.8 * ((1 + m3b / M_in) * (1 + kep["e"]) / np.sqrt(1 - kep["e"])) ** 0.4)))
    out["outer"] = outer
    out["outer"]["heavy_branch_Msun"] = rep["B"]["companion_mass_branches"]["Mc_solutions"][1]

    # ---------------------------------------------------------------- Galactic space motion
    try:
        import astropy.units as u
        from astropy.coordinates import SkyCoord, Galactocentric, LSR
        from astropy.table import Table
        nss = Table.read(f"{LIVE}/tab_nss_two_body_orbit.ecsv"); o = nss[[str(x) == "Orbital" for x in nss["solution_type"]]][0]
        gam = rv["headline"]["gamma"]
        kin = {}
        for plab in plx:
            dd = float(np.median(host[plab]["d"]))
            c = SkyCoord(ra=89.1957910571347 * u.deg, dec=-17.248900047190354 * u.deg, distance=dd * u.pc, pm_ra_cosdec=float(o["pmra"]) * u.mas / u.yr,
                         pm_dec=float(o["pmdec"]) * u.mas / u.yr, radial_velocity=gam[0] * u.km / u.s, frame="icrs")
            gal = c.galactic
            vl = 4.74047 * gal.pm_l_cosb.value * dd / 1000; vb = 4.74047 * gal.pm_b.value * dd / 1000; vr = gam[0]
            l, b = np.radians(gal.l.deg), np.radians(gal.b.deg)
            U = vr * np.cos(b) * np.cos(l) - vl * np.sin(l) - vb * np.sin(b) * np.cos(l)
            V = vr * np.cos(b) * np.sin(l) + vl * np.cos(l) - vb * np.sin(b) * np.sin(l)
            W = vr * np.sin(b) + vb * np.cos(b)
            Ul, Vl, Wl = U + 11.1, V + 12.24, W + 7.25           # Schoenrich, Binney & Dehnen 2010 solar motion
            gc = c.transform_to(Galactocentric())
            kin[plab] = dict(distance_pc=dd, l=float(gal.l.deg), b=float(gal.b.deg), U=float(U), V=float(V), W=float(W), U_lsr=float(Ul), V_lsr=float(Vl), W_lsr=float(Wl),
                             v_tot_lsr=float(np.sqrt(Ul ** 2 + Vl ** 2 + Wl ** 2)), z_pc=float(dd * np.sin(b)), R_gc_kpc=float(np.hypot(gc.x.value, gc.y.value) / 1000),
                             v_tan_kms=float(np.hypot(vl, vb)), gamma_kms=gam)
        out["kinematics"] = kin
        out["kinematics"]["convention"] = "U toward the Galactic centre, V along rotation, W toward the NGP; LSR with (11.1, 12.24, 7.25) km/s"
    except Exception as e:
        out["kinematics"] = dict(error=repr(e)[:300])

    # ---------------------------------------------------------------- zero-point cross-check (DR3 recipe on the DR4 single-star solution)
    try:
        from zero_point import zpt
        from astropy.table import Table
        zpt.load_tables()
        a = Table.read(f"{LIVE}/tab_all_source_astrometry.ecsv")[0]
        z5 = zpt.get_zpt(13.088947, float(a["nu_eff_used_in_astrometry"]), float(a["pseudocolour"]), float(a["ecl_lat"]), 31)
        out["zero_point_check"] = dict(L21_DR3_recipe_5p_mas=float(np.atleast_1d(z5)[0]), DR4_tentative_parallax_bias_mas=bias,
                                       note="the Lindegren+2021 function is calibrated on DR3 5/6-parameter solutions; it is shown for scale only")
    except Exception as e:
        out["zero_point_check"] = dict(error=repr(e)[:300])

    json.dump(out, open(f"{PROJ}/results/dr4_night2_system.json", "w"), indent=1, default=float)

    f3 = lambda v: "[" + ", ".join(f"{x:.3f}" for x in v) + "]"
    print("HOST"); [print(f"  {k}: d {f3(v['distance_pc'])} pc  R* {f3(v['R_star'])}  rho* {f3(v['rho_star_gcc'])} (transit 0.72/0.94/1.36)  L {f3(v['L_star'])}") for k, v in out["host"].items() if isinstance(v, dict)]
    print("INNER")
    for k, v in inner.items():
        print(f"  {k}: K {f3(v['K'])}  M_b {f3(v['M_b_Msun'])} Msun = {f3(v['M_b_MJ'])} MJ  P(<13MJ) {v['P_lt_13MJ']:.2e}  P(<0.075) {v['P_lt_HBL_0p075']:.4f}  "
              f"R_b[corr] {f3(v['R_b_Rsun[corr]'])}  R/R_BHAC15 {f3(v['R_obs_over_BHAC15_3Gyr[corr]'])}  [raw] {f3(v['R_obs_over_BHAC15_3Gyr[raw]'])}")
    print("CLASS", json.dumps({k: {c: float(f"{p:.3g}") for c, p in v.items()} for k, v in cls.items()}, indent=0))
    print("OUTER")
    for k, v in outer.items():
        if isinstance(v, dict):
            print(f"  {k}: M3 dark {f3(v['M3_dark'])}  as M dwarf {f3(v['M3_Mdwarf'])}  flux frac G {f3(v['flux_fraction_G'])}  a_out {f3(v['a_out_au'])} au  a ratio {f3(v['a_ratio'])}  "
                  f"K_pair {f3(v['K_pair_kms'])}  t_KL {f3(v['t_KL_yr'])} yr  LTTE {f3(v['LTTE_semi_amp_min'])} min  stability x{f3(v['stability_margin'])}")
    print("BHAC15 R:", json.dumps(out["bhac15_radius_Rsun"]["3.0 Gyr"]), "| 1 Gyr:", json.dumps(out["bhac15_radius_Rsun"]["1.0 Gyr"]), "| 8 Gyr:", json.dumps(out["bhac15_radius_Rsun"]["8.0 Gyr"]))
    print("KIN", json.dumps(out["kinematics"], default=float)[:900])
    print("ZP", json.dumps(out["zero_point_check"]))


if __name__ == "__main__":
    main()
