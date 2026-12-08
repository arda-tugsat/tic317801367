"""Synthetic 'DR4 live' directories for rehearsing run_day_one.py end to end (same layout as fetch_dr4.py output).

Scenarios (truth known):
  S1_triple      outer companion (P 6.1 yr, e 0.40, alpha 1.19 mas) + b = 0.112 Msun (K 8.4 km/s, 12 uas wobble)
  S2_planet_comp outer companion as S1 + b = 1 MJ planet (K 0.076 km/s)
  S3_binary      no outer companion + b = 0.112 Msun
  S4_planet      no outer companion + b = 1 MJ planet
Noise: DR4 pre-release model at G = 13.07 (0.113 mas per CCD, 0.015 mas per transit); RV 12.6 km/s per epoch at the
GOST RVS-row transits (90 % kept); G photometry 1.5 mmag, BP/RP 3 mmag per FoV transit; 20 noise-only control stars.
"""
import csv, os, sys, json, shutil
import numpy as np
import pandas as pd
from astropy.table import Table
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dr4_predict import orbit_xy, J2016, J2017_5, SIG_CCD, S_TR, K_WHITE, N_CCD
from rvfit import K_of_mass

PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
ROOT = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/synthetic"
SID = 2991678303464551808
P_B, T0_B, T14, T12 = 11.6245058, 2458475.81296, 3.74 / 24, 0.45 / 24
L_B, TDB0 = 1.550519768e-8, 2443144.5003725
T_DR4 = (2456863.9375, 2458869.4167)
ORB = dict(Pyr=6.1, e=0.40, om=1.1, Om=2.3, inc=1.66, ph0=0.35, alpha=1.19)
KC = 3.0   # km/s, outer reflex semi-amplitude


def gost():
    rows = list(csv.reader(open(f"{PROJ}/data/gost/gost_target.csv", encoding="utf-8")))
    h = [x.strip() for x in rows[0]]
    ix = {k: h.index(k) for k in ("ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]", "scanAngle[rad]", "parallaxFactorAlongScan", "CcdRow[1-7]")}
    a = np.array([[float(r[ix[k]]) for k in ix] for r in rows[1:]])
    m = (a[:, 0] >= T_DR4[0]) & (a[:, 0] <= T_DR4[1])
    return a[m, 0], a[m, 1], a[m, 2], a[m, 3].astype(int)


def tdb(jd):
    return jd - L_B * (jd - TDB0)


def kepler(M, e):
    E = M + e * np.sin(M)
    for _ in range(30):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E


def outer_rv(t):
    M = 2 * np.pi * (((t - J2016) / 365.25) / ORB["Pyr"] + ORB["ph0"])
    E = kepler(np.mod(M, 2 * np.pi), ORB["e"])
    nu = 2 * np.arctan2(np.sqrt(1 + ORB["e"]) * np.sin(E / 2), np.sqrt(1 - ORB["e"]) * np.cos(E / 2))
    return KC * (np.cos(nu + ORB["om"]) + ORB["e"] * np.cos(ORB["om"]))


def make(name, outer, b_mass_msun, rng, n_ctl=20, s_tr=S_TR):
    live = os.path.join(ROOT, name)
    shutil.rmtree(live, ignore_errors=True); os.makedirs(live)
    t, psi, pf, row = gost()
    # ---------------- astrometry (target + controls), CCD level
    def astro(sid, with_orbit, wob, rng):
        keep = rng.random(len(t)) < 0.92
        tt, ps, pp = t[keep], psi[keep], pf[keep]
        nt = len(tt)
        T = np.repeat(tt, N_CCD); S = np.repeat(np.sin(ps), N_CCD); C = np.repeat(np.cos(ps), N_CCD); PF = np.repeat(pp, N_CCD)
        w = 0.4 * S - 0.2 * C + 1.38 * PF + ((T - J2017_5) / 365.25) * (1.5 * S + 6.1 * C)
        if with_orbit:
            dra, ddec = orbit_xy(T, ORB["Pyr"], ORB["e"], ORB["om"], ORB["Om"], ORB["inc"], ORB["ph0"], ORB["alpha"])
            w = w + dra * S + ddec * C
        if wob > 0:
            Ob = np.radians(40.0)
            sb = wob * np.sin(2 * np.pi * (tdb(T) - T0_B) / P_B)
            w = w + sb * (np.sin(Ob) * S + np.cos(Ob) * C)
        w = w + rng.normal(0, K_WHITE * SIG_CCD, len(T)) + np.repeat(rng.normal(0, s_tr, nt), N_CCD)
        return pd.DataFrame(dict(transit_id=np.repeat(np.arange(nt), N_CCD), t_yr=(T - J2017_5) / 365.25, sin_t=S, cos_t=C, pf=PF,
                                 w=w, sig=np.full(len(T), SIG_CCD)))
    wob = 0.1093 * b_mass_msun / (1.29 + b_mass_msun) / 0.725   # mas
    dA = os.path.join(live, "dl_target_EPOCH_ASTROMETRY"); os.makedirs(dA)
    astro(SID, outer, wob, rng).to_csv(os.path.join(dA, f"{SID}.ccd.csv"), index=False)
    dC = os.path.join(live, "dl_controls_EPOCH_ASTROMETRY"); os.makedirs(dC)
    ctl_ids = [1000000000000000000 + k for k in range(n_ctl)]
    for cid in ctl_ids:
        astro(cid, False, 0.0, rng).to_csv(os.path.join(dC, f"{cid}.ccd.csv"), index=False)
    # ---------------- epoch RVs
    rvs = t[row >= 4]
    def rv_table(sid, K, with_outer, rng):
        k = rng.random(len(rvs)) < 0.90
        tt = rvs[k]
        v = 55.6 - K * np.sin(2 * np.pi * (tdb(tt) - T0_B) / P_B) + (outer_rv(tt) if with_outer else 0.0) + rng.normal(0, 12.6, len(tt))
        return Table(dict(source_id=np.full(len(tt), sid, dtype=np.int64), obs_time_rv=tt - 2455197.5, radial_velocity=v,
                          radial_velocity_error=np.full(len(tt), 12.6), rv_validity_flag=np.ones(len(tt), bool),
                          outlier_status=np.zeros(len(tt), np.int16)))
    dR = os.path.join(live, "dl_target_EPOCH_PARAMETERS_RVS_SINGLE"); os.makedirs(dR)
    rv_table(SID, K_of_mass(b_mass_msun), outer, rng).write(os.path.join(dR, "rv.xml"), format="votable")
    dRC = os.path.join(live, "dl_controls_EPOCH_PARAMETERS_RVS_SINGLE"); os.makedirs(dRC)
    from astropy.table import vstack
    vstack([rv_table(c, 0.0, False, rng) for c in ctl_ids]).write(os.path.join(dRC, "rv.xml"), format="votable")
    # ---------------- epoch photometry (G every FoV transit; BP/RP same times)
    tp = tdb(t)
    n = np.round((tp - T0_B) / P_B); dt = np.abs(tp - (T0_B + n * P_B))
    depth = np.where(dt < T14 / 2 - T12, 1.0, np.where(dt < T14 / 2, (T14 / 2 - dt) / T12, 0.0)) * 0.01153
    dm = -2.5 * np.log10(1 - depth)
    ph = Table(dict(source_id=np.full(len(t), SID, dtype=np.int64), transit_id=np.arange(len(t)), g_obs_time=t - 2455197.5,
                    g_mag=13.0735 + dm + rng.normal(0, 0.0015, len(t)), bp_obs_time=t - 2455197.5,
                    bp_mag=13.39 + dm + rng.normal(0, 0.003, len(t)), rp_obs_time=t - 2455197.5, rp_mag=12.62 + dm + rng.normal(0, 0.003, len(t))))
    dP = os.path.join(live, "dl_target_EPOCH_PHOTOMETRY"); os.makedirs(dP); ph.write(os.path.join(dP, "phot.xml"), format="votable")
    # ---------------- catalogue tables
    Table(dict(source_id=[SID], ruwe=[np.nan], astrometric_excess_noise=[np.nan], parallax=[1.379], pmra=[1.5], pmdec=[6.1],
               phot_g_mean_mag=[13.0735], radial_velocity=[55.6], rv_nb_transits=[74], external_apparent_grvs=[12.47])).write(
        os.path.join(live, "tab_gaia_source.ecsv"), format="ascii.ecsv")
    Table(dict(source_id=[SID], has_epoch_rv=[True], has_epoch_astrometry=[True], non_single_star=[0])).write(
        os.path.join(live, "tab_all_source_flags.ecsv"), format="ascii.ecsv")
    for tname in ("all_source_rvs", "nss_two_body_orbit", "nss_acceleration_astro", "nss_masses", "spurious_signal", "vari_planetary_transit"):
        open(os.path.join(live, f"tab_{tname}.none"), "w").write("synthetic")
    json.dump(dict(source_id=SID, via="synthetic"), open(os.path.join(live, "resolve.json"), "w"))
    json.dump(dict(scenario=name, outer=outer, b_mass_msun=b_mass_msun, K_b=float(K_of_mass(b_mass_msun)), wobble_uas=1e3 * wob, orbit=ORB if outer else None),
              open(os.path.join(live, "TRUTH.json"), "w"), indent=1)
    return live


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    s_pess = float(np.sqrt(0.092 ** 2 - SIG_CCD ** 2 / 9))
    for name, outer, mb, st in (("S1_triple", True, 0.112, S_TR), ("S2_planet_comp", True, 9.5459e-4, S_TR), ("S3_binary", False, 0.112, S_TR),
                                ("S4_planet", False, 9.5459e-4, S_TR), ("S5_planet_pessnoise", False, 9.5459e-4, s_pess),
                                ("S6_triple_pessnoise", True, 0.112, s_pess)):
        print(make(name, outer, mb, rng, s_tr=st))
