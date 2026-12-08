"""Gaia DR4 day-one analysis of TIC 317801367 (DR3 2991678303464551808).

Reads the directory written by fetch_dr4.py (or by make_synthetic.py for rehearsals) and produces
<live>/report/report.json, report.md and figures. Every decision rule below was fixed on 2026-12-01, before DR4,
in research/05_DR4_PREREGISTRATION.md; do not tune them after looking at the data.

Blocks
  A  catalogue summary: gaia_source, all_source_flags, all_source_rvs, NSS tables, spurious_signal, vari tables
  B  epoch astrometry: 5p / acceleration (7p) / jerk (9p) / Keplerian (12p) at CCD level, robust clip, ML jitter;
     false-alarm calibration on the control stars; Campbell elements; companion mass (BHAC15 2 Gyr luminosity
     correction, same as the paper); 11.6-d phase-locked wobble of b on top of the best outer model
  C  epoch radial velocities: K of b at the TESS ephemeris with a quadratic trend (or the astrometric outer orbit);
     jitter from the control stars; likelihood ratio star vs zero; mass of b
  D  epoch photometry: G (and BP/RP) at the two predicted in-transit epochs (2017-11-11) vs the out-of-transit level
  E  Bayes update of the paper's class probabilities (update_dr4.py)
"""
import glob, json, os, sys, io, contextlib, logging
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
logging.disable(logging.CRITICAL)
from astrofit import Fitter, orbit_columns, bic, campbell, TL, base_columns, wls
import rvfit

PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
FRESH = "C:/Users/tugsat/AppData/Local/exo-hunt/fresh"
P_B, T0_B, T14 = 11.6245058, 2458475.81296, 3.74 / 24
M_F, PLX_PAPER, G_F, A_G = 1.29, 1 / 0.725, 13.0735, 0.228
L_B, TDB0 = 1.550519768e-8, 2443144.5003725
JD_OFF = 2455197.5
DR3 = dict(ruwe=1.758, aen=0.133, aen_sig=22.1, pmra=1.4887, pmdec=6.0705, plx=1.3414, rv=55.577, rv_err=2.126, rv_nb=35)
# decision thresholds (pre-registered; see research/05_DR4_PREREGISTRATION.md)
DBIC_MIN = 20.0          # minimum Delta-BIC for any model upgrade, in addition to the control-calibrated FAP
FAP_MAX = 0.003          # target statistic must exceed the 99.7th percentile of the control stars


def tcb2tdb(jd):
    return jd - L_B * (jd - TDB0)


# ------------------------------------------------------------------------------------------------ helpers
def read_any(path):
    from astropy.table import Table
    for fmt in ("votable", "ascii.ecsv", "fits", "csv"):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                return Table.read(path, format=fmt)
        except Exception:
            continue
    raise IOError(path)


def dl_files(live, tag, rt):
    d = os.path.join(live, f"dl_{tag}_{rt}")
    fs = [f for f in glob.glob(os.path.join(d, "**", "*"), recursive=True) if os.path.isfile(f) and not f.endswith(".zip")]
    return sorted(fs)


def as_df(t):
    """astropy Table -> pandas, tolerating fixed-size array columns (DR4 has them, and to_pandas() raises on mixed
    multi-dimensional columns; referee reproduced a crash in block_D and a silent 'no epoch RVs' in load_epoch_rv)."""
    try:
        return t.to_pandas()
    except Exception:
        t2 = t.copy()
        for c in list(t2.colnames):
            col = t2[c]
            if getattr(col, "ndim", 1) > 1:
                flat = np.asarray(col).reshape(len(t2), -1)
                for i in range(flat.shape[1]):
                    t2[f"{c}_{i}"] = flat[:, i]
                t2.remove_column(c)
        return t2.to_pandas()


def tab(live, name):
    p = os.path.join(live, f"tab_{name}.ecsv")
    return as_df(read_any(p)) if os.path.exists(p) else None


def first(df, *cands, default=np.nan):
    if df is None or len(df) == 0:
        return default
    for c in cands:
        if c in df.columns:
            v = df[c].iloc[0]
            try:
                return v.item() if hasattr(v, "item") else v
            except Exception:
                return v
    return default


# ------------------------------------------------------------------------------------------------ A
def block_A(live):
    out = {}
    gs = tab(live, "gaia_source")
    out["gaia_source"] = {c: first(gs, c) for c in ("source_id", "ruwe", "astrometric_excess_noise", "astrometric_params",
                                                     "astrometry_origin", "unreliable_astrometry", "winning_source_id_astro",
                                                     "parallax", "parallax_error", "pmra", "pmdec", "phot_g_mean_mag", "bp_rp",
                                                     "radial_velocity", "radial_velocity_error", "rv_nb_transits",
                                                     "external_apparent_grvs", "rv_assumed_sb2", "ipd_frac_odd_win",
                                                     "ipd_gof_harmonic_amplitude", "ipd_frac_high_gof", "phot_variable_flag",
                                                     "astrometric_n_good_obs_al", "astrometric_matched_transits", "teff", "logg")} if gs is not None else None
    fl = tab(live, "all_source_flags")
    out["flags"] = {c: first(fl, c) for c in ("non_single_star", "has_epoch_rv", "has_epoch_astrometry", "has_rvs",
                                              "phot_variable_flag", "sea_env_flag")} if fl is not None else None
    rv = tab(live, "all_source_rvs")
    out["all_source_rvs"] = {c: first(rv, c) for c in ("radial_velocity_single", "radial_velocity_single_error", "rv_nb_transits",
                                                      "rv_chisq_pvalue", "rv_renormalised_gof", "rv_amplitude_robust", "rv_std_dev",
                                                      "rv_std_dev_robust", "rv_mean_of_errors", "rv_mean_of_errors_robust", "rv_uwe",
                                                      "rv_uwe_robust", "rv_time_duration", "external_apparent_grvs", "has_systemic_rv",
                                                      "radial_velocity_sys", "scan_angle_signal_significance")} if rv is not None else None
    nss = {}
    for t in ("nss_two_body_orbit", "nss_acceleration_astro", "nss_masses", "nss_multiple_orbits", "nss_non_linear_spectro",
              "nss_resolved_pair", "rvs_two_body_orbit", "spurious_signal", "vari_summary", "vari_planetary_transit",
              "vari_eclipsing_binary", "vari_rad_vel_statistics", "vari_classifier_result"):
        df = tab(live, t)
        nss[t] = None if df is None else json.loads(df.to_json(orient="records", default_handler=str))
    out["tables"] = nss
    # quick DR3 -> DR4 comparison
    if gs is not None:
        out["dr3_vs_dr4"] = dict(ruwe=(DR3["ruwe"], first(gs, "ruwe")), aen=(DR3["aen"], first(gs, "astrometric_excess_noise")),
                                 plx=(DR3["plx"], first(gs, "parallax")), pmra=(DR3["pmra"], first(gs, "pmra")),
                                 pmdec=(DR3["pmdec"], first(gs, "pmdec")), rv=(DR3["rv"], first(gs, "radial_velocity")))
    return out


# ------------------------------------------------------------------------------------------------ B
def load_epoch_astrometry(live, tag="target", source_id=None):
    """Returns {source_id: ccd-level DataFrame}. Accepts the DataLink RAW VOTable (via ea_io / gaiasupdate) or a
    pre-built CCD-level CSV (synthetic rehearsals: columns transit_id,t_yr,sin_t,cos_t,pf,w,sig)."""
    out = {}
    for f in dl_files(live, tag, "EPOCH_ASTROMETRY"):
        if f.endswith(".ccd.csv"):
            d = pd.read_csv(f)
            sid = int(os.path.basename(f).split(".")[0])
            out[sid] = d
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            from ea_io import read_votable, ccd_table
            df = read_votable(f)
        for sid, g in df.groupby("source_id"):
            with contextlib.redirect_stdout(io.StringIO()):
                d, _ = ccd_table(g)
            out[int(sid)] = d
    if source_id is None:
        if len(out) == 1:
            return next(iter(out.values()))
        return out
    return out.get(int(source_id))


def astro_stats(d, kep=True, nP=160, jitter_fit=True):
    """Two levels, deliberately (revised 2026-12-01 04:50 after the referee review):
    - CCD level: DIAGNOSTICS ONLY (UWE, ML jitter, 5-sigma outlier fraction, Delta-BIC on formal errors).
    - transit level (astrofit.TL): THE decision statistic. One point per FoV transit, per-model maximum-likelihood
      jitter, and NOTHING is clipped: a 5-sigma clip against a model that lacks the orbit censors the orbit itself
      (synthetic S1: 97 CCDs and 9 transits dropped, a0 pushed from 1.00 to 0.59 mas against a truth of 1.19).
      The per-model jitter absorbs outliers instead."""
    f = Fitter(d, jitter=0.0, clip=1e9)
    j5, _ = f.fit_jitter("5p") if jitter_fit else (0.0, None)
    f0 = Fitter(d, jitter=0.0, clip=1e9)
    l5_formal = f0.fit_linear("5p")            # formal errors only: this is the RUWE analogue (3.4 real vs 1.0 artefact)
    fz = Fitter(d, jitter=0.0, clip=1e9)
    fz.jitter = j5
    fits = {m: fz.fit_linear(m) for m in ("5p", "accel", "jerk")}
    n_ccd = len(d)
    res = dict(n_ccd=n_ccd, n_transits=int(d["transit_id"].nunique()), jitter_5p=float(j5),
               uwe_5p=float(np.sqrt(l5_formal["chi2"] / max(n_ccd - 5, 1))),
               frac_out_5p=float(np.mean(np.abs(l5_formal["res"]) / d["sig"].values > 5.0)),
               beta_5p=fits["5p"]["beta"].tolist(), beta_jerk=fits["jerk"]["beta"].tolist())
    for m, k in (("accel", 7), ("jerk", 9)):
        res[f"dbic_{m}_ccd"] = float(bic(fits["5p"]["chi2"], 5, n_ccd) - bic(fits[m]["chi2"], k, n_ccd))
    tl = TL(d)
    n5, jt5 = tl.nll("5p")
    na, jta = tl.nll("accel")
    nj, jtj = tl.nll("jerk")
    res["transit_level"] = dict(n_transits=len(tl.d), jitter_5p=jt5, jitter_accel=jta, jitter_jerk=jtj,
                                dbic_accel=float(tl.dbic(n5, na, 2)), dbic_jerk=float(tl.dbic(n5, nj, 4)),
                                dbic_kep=np.nan, dbic_kep_vs_jerk=np.nan, jitter_kep=np.nan)
    if not kep:
        return res
    tl.phys_cap = (M_F, 1.4)          # photocentre orbit of a companion no heavier than 1.4 Msun
    best, Ps, nllP = tl.grid_search(Pmin=40, Pmax=40000, nP=nP, nM=14)
    res["phys_cap_applied"] = best[1] is not None
    if best[1] is None:               # e.g. parallax not determined: fall back, and say so
        tl.phys_cap = None
        best, Ps, nllP = tl.grid_search(Pmin=40, Pmax=40000, nP=nP, nM=14)
        res["phys_cap_disabled"] = True
    if best[1] is None:
        return res
    r = tl.refine(*best[1])
    dk = tl.dbic(n5, r["nll"], 7) if np.isfinite(r["nll"]) else np.nan
    dkj = tl.dbic(nj, r["nll"], 3) if np.isfinite(r["nll"]) else np.nan
    res["transit_level"].update(dbic_kep=float(dk), dbic_kep_vs_jerk=float(dkj), jitter_kep=r["jitter"])
    A, B, F_, G = r["beta"][5:9]
    a0, inc, om, Om = campbell(A, B, F_, G)
    res["kep"] = dict(P_d=r["P"], e=r["e"], M0=r["M0"], a0_mas=a0, i_deg=inc, omega_deg=om, Omega_deg=Om,
                      plx=float(r["beta"][2]), plx_err=float(np.sqrt(max(r["cov"][2, 2], 0.0))),
                      TI=[float(x) for x in (A, B, F_, G)], level="transit")
    res["periodogram"] = dict(P=Ps.tolist(), nll=nllP.tolist())
    res["_fitter"] = fz; res["_tl"] = tl; res["_kep"] = r
    return res


def companion_mass(a0_mas, P_d, plx_mas, M1=M_F):
    """Invert alpha = a_rel * plx * |Mc/Mtot - beta(Mc)| with BHAC15 2 Gyr G-band luminosity (as in the paper)."""
    G_iso = bhac15_G()
    DM = 5 * np.log10(1000 / plx_mas) - 5
    M_G_F = G_F - DM - A_G
    Mc = np.logspace(-3, np.log10(1.5), 3000)
    fG = np.where(Mc >= 0.075, 10 ** (-0.4 * (np.interp(Mc, G_iso[0], G_iso[1]) - M_G_F)), 0.0)
    beta = fG / (1 + fG)
    a_rel = ((M1 + Mc) * (P_d / 365.25) ** 2) ** (1 / 3)
    alpha = a_rel * plx_mas * np.abs(Mc / (M1 + Mc) - beta)
    # alpha(Mc) rises then can fall (equal-luminosity cancellation) -> report all branches
    sol = []
    for k in range(len(Mc) - 1):
        if (alpha[k] - a0_mas) * (alpha[k + 1] - a0_mas) <= 0:
            sol.append(float(Mc[k]))
    return dict(Mc_solutions=sol, dark_companion_Mc=float(np.interp(a0_mas, a_rel * plx_mas * Mc / (M1 + Mc), Mc)))


_BH = None


def bhac15_G(age=2.0):
    global _BH
    if _BH is None:
        rows, cur = {}, None
        for l in open(f"{FRESH}/bhac15/BHAC15_iso.GAIA").read().splitlines():
            if "t (Gyr)" in l:
                cur = float(l.split("=")[-1]); rows[cur] = []; continue
            s = l.split()
            if cur is not None and len(s) > 24:
                try:
                    rows[cur].append([float(x) for x in s])
                except ValueError:
                    pass
        ages = np.array(sorted(rows)); a = ages[np.argmin(np.abs(np.log(ages / age)))]
        A = np.array(rows[a]); _BH = (A[:, 0], A[:, 22])
    return _BH


def bwobble(f, base_extra, d_tt):
    """Delta-chi2 for the 11.6-d phase-locked photocentre wobble (2 linear parameters) on top of a model."""
    s = np.sin(2 * np.pi * (d_tt - T0_B) / P_B)
    Bw = np.vstack([s * f.d["sin_t"].values, s * f.d["cos_t"].values]).T
    l0 = f.fit_linear("5p", extra=base_extra)
    l1 = f.fit_linear("5p", extra=np.hstack([base_extra, Bw]) if base_extra is not None else Bw)
    b = l1["beta"][-2:]; cov = l1["cov"][-2:, -2:]
    amp = float(np.hypot(*b))
    return dict(dchi2=float(l0["chi2"] - l1["chi2"]), amp_uas=1e3 * amp, sig_amp_uas=1e3 * float(np.sqrt(np.trace(cov) / 2)),
                expected_star_uas=1e3 * 0.1093 * 0.112 / 1.402 * PLX_PAPER,
                pq=[float(1e3 * b[0]), float(1e3 * b[1])], cov=(1e6 * cov).tolist())


def _ctl_one(item):
    """Worker for the control stars (must be module level so it can be pickled by ProcessPoolExecutor)."""
    csid, cd = item
    try:
        c = astro_stats(cd, kep=True, nP=160, jitter_fit=False)
        tl_ = c["transit_level"]
        try:                                    # the same DR2/DR3-window replay, so the target can be ranked
            rp = replay_windows(cd)
            uwe_dr3 = rp.get("DR3", {}).get("uwe", np.nan)
            dmu = (rp.get("dmu_DR3_minus_DR2") or {}).get("mag", np.nan)
        except Exception:
            uwe_dr3, dmu = np.nan, np.nan
        return dict(source_id=int(csid), uwe_5p=c["uwe_5p"], dbic_accel=tl_["dbic_accel"], dbic_jerk=tl_["dbic_jerk"],
                    dbic_kep=tl_["dbic_kep"], jitter_tr=tl_["jitter_5p"], replay_uwe_dr3=uwe_dr3, replay_dmu=dmu)
    except Exception as e:
        return dict(source_id=int(csid), error=repr(e)[:100])


def replay_windows(d):
    """Replay the DR3 and DR2 astrometry from the DR4 epochs (referee's idea): fit the 5-parameter model to the epochs
    inside the DR3 (<= 2017-05-28) and DR2 (<= 2016-05-23) windows and compare the proper-motion difference with the
    catalogue change (|dmu| = 0.798 mas/yr, DR3 RUWE 1.758 vs DR2 1.038). If the anomaly is real it must reappear in the
    same epochs when they are reprocessed; if it was a DR3-pipeline artefact it will not."""
    J2017_5 = 2451545.0 + 17.5 * 365.25
    jd = d["t_yr"].values * 365.25 + J2017_5
    out = {}
    for lab, cut in (("DR2", 2457531.5), ("DR3", 2457901.5), ("DR4", 1e12)):
        m = jd <= cut
        if m.sum() < 40:
            continue
        dd = d[m].reset_index(drop=True)
        t = TL(dd)
        n5, j = t.nll("5p")
        D, _ = base_columns(dd, "5p")
        s = np.sqrt(dd["sig"].values ** 2 + j ** 2)      # jitter-weighted fit: robust proper motion
        beta, cov, chi2, ld = wls(D, dd["w"].values, s)
        # UWE with FORMAL errors only (the RUWE analogue). Erratum 2026-12-01 06:05: this used the jitter-inflated
        # errors, which deflates UWE below 1 even for a real orbit (S1 read 0.67 in the DR3 window) and would have
        # made the gate read "artefact" for a real companion.
        _, _, chi2_f, _ = wls(D, dd["w"].values, dd["sig"].values)
        out[lab] = dict(n_ccd=int(len(dd)), n_transits=int(len(t.d)), uwe=float(np.sqrt(chi2_f / max(len(dd) - 5, 1))),
                        jitter=float(j), pmra=float(beta[3]), pmdec=float(beta[4]), plx=float(beta[2]))
    if "DR2" in out and "DR3" in out:
        a, b = out["DR3"], out["DR2"]
        out["dmu_DR3_minus_DR2"] = dict(dpmra=a["pmra"] - b["pmra"], dpmdec=a["pmdec"] - b["pmdec"],
                                        mag=float(np.hypot(a["pmra"] - b["pmra"], a["pmdec"] - b["pmdec"])),
                                        catalogue_mag=0.798)
    return out


def block_B(live, A):
    sid = A["gaia_source"]["source_id"] if A.get("gaia_source") else None
    d = load_epoch_astrometry(live, "target", sid)
    if d is None:
        return dict(status="no epoch astrometry")
    st = astro_stats(d)
    f = st.pop("_fitter", None); r = st.pop("_kep", None); tl = st.pop("_tl", None)
    if r is None or "kep" not in st:
        st["verdict"] = dict(best_model="none", companion_detected=False, note="Keplerian search found no physical orbit")
        return st
    J2017_5 = 2451545.0 + 17.5 * 365.25
    tt = d["t_yr"].values * 365.25 + J2017_5            # barycentric TCB JD (the time origin is J2017.5 TCB)
    tt = tcb2tdb(tt)
    t_, s_, c_ = d.t_yr.values, d.sin_t.values, d.cos_t.values
    st["bwobble_on_jerk"] = bwobble(f, np.vstack([0.5 * t_ ** 2 * s_, 0.5 * t_ ** 2 * c_, t_ ** 3 / 6 * s_, t_ ** 3 / 6 * c_]).T, tt)
    st["bwobble_on_kep"] = bwobble(f, orbit_columns(d, r["P"], r["e"], r["M0"]), tt)
    # scan-angle harmonics (3th, 5th) as an instrumental null: the Keplerian must beat it, not just the 5p model
    th = np.arctan2(tl.d["sin_t"].values, tl.d["cos_t"].values)
    S = np.hstack([np.stack([np.sin(k * th), np.cos(k * th)], 1) for k in (3, 5)])
    n5_tl, _ = tl.nll("5p")
    n_scan, j_scan = tl.nll("5p", extra=S)
    st["scan_angle"] = dict(jitter_scan=j_scan, dbic_5p_vs_scan=float(tl.dbic(n5_tl, n_scan, 4)),
                            dbic_kep_vs_scan=float(tl.dbic(n_scan, r["nll"], 3)))
    st["replay_dr2_dr3"] = replay_windows(d)
    # controls: false-alarm calibration on real DR4 noise, SAME grid as the target (fair comparison); 600 stars x ~25 s
    # serial would cost hours, so run them in a process pool
    ctl = load_epoch_astrometry(live, "controls")
    items = [(csid, cd) for csid, cd in ctl.items() if sid is None or int(csid) != int(sid)]
    if items:
        from concurrent.futures import ProcessPoolExecutor
        nproc = max(1, min(os.cpu_count() or 4, 12))
        try:
            with ProcessPoolExecutor(max_workers=nproc) as ex:
                cs = list(ex.map(_ctl_one, items, chunksize=2))
        except Exception as e:      # e.g. a locked-down sandbox: fall back to serial
            st["controls_pool_error"] = repr(e)[:200]
            cs = [_ctl_one(it) for it in items]
    else:
        cs = []
    cdf = pd.DataFrame(cs)
    st["controls"] = dict(n=int(len(cdf)), rows=cs)
    # rank the target's replayed DR3-window UWE and |dmu| among the controls (RUWE is renormalised in the catalogue,
    # so the comparison that means something is against stars of the same G/colour run through the same code)
    rp_t = st.get("replay_dr2_dr3") or {}
    for key, val in (("replay_uwe_dr3", rp_t.get("DR3", {}).get("uwe")), ("replay_dmu", (rp_t.get("dmu_DR3_minus_DR2") or {}).get("mag"))):
        if val is not None and key in cdf and cdf[key].notna().sum() >= 10:
            col = cdf[key].dropna()
            st.setdefault("replay_rank", {})[key] = dict(target=float(val), frac_controls_below=float(np.mean(col < val)),
                                                         controls_median=float(col.median()), n=int(len(col)))
    best_model, best_stat = "5p", 0.0
    for m in ("accel", "jerk", "kep"):
        x = st["transit_level"][f"dbic_{m}"]
        n_ctl = int(cdf[f"dbic_{m}"].notna().sum()) if len(cdf) and f"dbic_{m}" in cdf else 0
        fap = float((np.sum(cdf[f"dbic_{m}"].dropna() >= x) + 1) / (n_ctl + 1)) if n_ctl >= 20 else np.nan
        st[f"fap_{m}"] = fap
        # with n controls the empirical FAP floor is 1/(n+1); below 100 controls the 0.003 target is unreachable
        ok = np.isfinite(x) and x > DBIC_MIN and (not np.isfinite(fap) or fap <= max(FAP_MAX, 1.0 / (n_ctl + 1)))
        if ok and (not np.isfinite(x) or x > best_stat):
            best_model, best_stat = m, x
    # a Keplerian must beat the jerk model AND the scan-angle harmonics, not only the 5p model
    if best_model == "kep":
        if st["transit_level"]["dbic_kep_vs_jerk"] < DBIC_MIN:
            best_model = "jerk" if st["transit_level"]["dbic_jerk"] > DBIC_MIN else ("accel" if st["transit_level"]["dbic_accel"] > DBIC_MIN else "5p")
            # report the statistic of the model actually adopted (it was left at the Keplerian value: label bug)
            best_stat = float(st["transit_level"].get(f"dbic_{best_model}", 0.0)) if best_model != "5p" else 0.0
        elif st["scan_angle"]["dbic_kep_vs_scan"] < DBIC_MIN:
            best_model = "instrumental"
            st["verdict_note"] = "Keplerian does not beat the scan-angle harmonics (3th, 5th)"
    if st["controls"]["n"] < 100:
        st["fap_calibration"] = f"UNCALIBRATED ({st['controls']['n']} controls; the 0.003 target needs >= 300)"
    st["verdict"] = dict(best_model=best_model, companion_detected=best_model in ("accel", "jerk", "kep"),
                         stat=float(best_stat), level="transit")
    # 11.6-d wobble on top of the adopted model (5p: no extra columns)
    base = {"5p": None, "accel": np.vstack([0.5 * t_ ** 2 * s_, 0.5 * t_ ** 2 * c_]).T,
            "jerk": np.vstack([0.5 * t_ ** 2 * s_, 0.5 * t_ ** 2 * c_, t_ ** 3 / 6 * s_, t_ ** 3 / 6 * c_]).T,
            "kep": orbit_columns(d, r["P"], r["e"], r["M0"]), "instrumental": None}[best_model]
    st["bwobble_pq"] = bwobble(f, base, tt)
    if best_model in ("kep", "instrumental", "jerk", "accel"):
        k = st["kep"]
        st["companion_mass_branches"] = companion_mass(k["a0_mas"], k["P_d"], k["plx"])
    if best_model == "kep":
        # Bayesian orbit with physical priors and NESTED SAMPLING (bayes_orbit.py): the orbit size is derived from the
        # companion mass (paper population prior, BHAC15 photocentre), the 5 linear parameters are marginalised, and
        # dynesty also returns ln Z, i.e. a Bayes factor against the no-orbit model. Calibration: test_bayes_sbc.py.
        from bayes_orbit import BayesOrbit
        bo = BayesOrbit(d, plx_ref=float(r["beta"][2]), M1=M_F)
        smp = bo.sample_ns(nlive=400, seed=1)
        q = lambda x: [float(v) for v in np.percentile(x, [2.5, 16, 50, 84, 97.5])]
        Mc = smp["Mc"]
        st["kep_posterior"] = dict(method="bayes_orbit v2 (nested sampling, paper prior)", n_draws=int(len(Mc)), lnZ=smp["lnZ"],
                                   lnZ_err=smp["lnZ_err"], lnZ_null=bo.lnZ_null(), dlnZ=float(smp["lnZ"] - bo.lnZ_null()),
                                   P_yr=q(smp["P_d"] / 365.25), e=q(smp["e"]), a0_mas=q(smp["a0_mas"]),
                                   i_deg=q(np.degrees(np.arccos(np.clip(smp["cosi"], -1, 1)))), jitter_mas=q(smp["jitter"]),
                                   P_Mc_lt_0p6=float(np.mean(Mc < 0.6)), P_Mc_gt_0p8=float(np.mean(Mc > 0.8)),
                                   note="a0(Mc) is double-valued (a ~1 Msun companion pulls the photocentre back); a spectrum or "
                                        "the SED settles which branch")
        st["companion_mass"] = dict(Mc_q=q(Mc), P_Mc_lt_0p6=float(np.mean(Mc < 0.6)), P_Mc_gt_0p8=float(np.mean(Mc > 0.8)))
        st["kep_boot_sd"] = dict(P_d=float(np.std(smp["P_d"])), e=float(np.std(smp["e"])), a0_mas=float(np.std(smp["a0_mas"])), plx=0.0)
        Mtot = M_F + Mc
        a_rel = (Mtot * (smp["P_d"] / 365.25) ** 2) ** (1 / 3)
        aF_mas = a_rel * bo.plx * Mc / Mtot                                       # the F star's own reflex orbit
        sel = np.linspace(0, len(Mc) - 1, min(400, len(Mc))).astype(int)
        st["_post_samples"] = [dict(P_d=float(smp["P_d"][j]), e=float(smp["e"][j]), M0=float(smp["M0"][j]), a0_mas=float(aF_mas[j]),
                                    i_deg=float(np.degrees(np.arccos(np.clip(smp["cosi"][j], -1, 1)))), omega_deg=float(np.degrees(smp["omega"][j])),
                                    plx=float(bo.plx), Mc=float(Mc[j])) for j in sel]
    return st


# ------------------------------------------------------------------------------------------------ C
def load_epoch_rv(live, tag="target"):
    rows = []
    for f in dl_files(live, tag, "EPOCH_PARAMETERS_RVS_SINGLE"):
        try:
            t = as_df(read_any(f))
        except Exception as e:
            print(f"[load_epoch_rv] {f}: {e!r}", flush=True)
            continue
        rows.append(t)
    if not rows:
        return None
    df = pd.concat(rows, ignore_index=True)
    tcol = next((c for c in ("obs_time_rv", "obs_time", "obs_time_tcb") if c in df.columns), None)
    vcol = next((c for c in ("radial_velocity", "rv", "radial_velocity_single") if c in df.columns), None)
    ecol = next((c for c in ("radial_velocity_error", "rv_error") if c in df.columns), None)
    if tcol is None or vcol is None or ecol is None:
        raise KeyError(f"epoch RV columns not found: {list(df.columns)}")
    df["bjd_tdb"] = tcb2tdb(df[tcol].astype(float) + JD_OFF)
    df["v"] = df[vcol].astype(float); df["ev"] = df[ecol].astype(float)
    good = np.isfinite(df.v) & np.isfinite(df.ev) & (df.ev > 0)
    if "rv_validity_flag" in df:
        good &= df["rv_validity_flag"].astype(str).str.lower().isin(["true", "1", "valid"]) | (df["rv_validity_flag"].astype(str) == "nan")
    if "outlier_status" in df:
        # data model, p. 5263: an epoch is an outlier only for the statuses in {1,4,5,6,9,11,13,15}; other bits are not
        stt = pd.to_numeric(df["outlier_status"], errors="coerce").fillna(0).astype(int)
        flag = stt.isin([1, 4, 5, 6, 9, 11, 13, 15])
        df["outlier_flag"] = flag
        good &= ~flag
    if "rv_outlier_probability" in df:
        df["rp_out"] = pd.to_numeric(df["rv_outlier_probability"], errors="coerce")
    df["good"] = good
    return df


def block_C(live, A, B):
    df = load_epoch_rv(live, "target")
    if df is None:
        return dict(status="no epoch RVs")
    if "source_id" in df.columns and A.get("gaia_source"):
        df = df[df.source_id.astype("int64") == int(A["gaia_source"]["source_id"])]
    g = df[df.good]
    t, v, e = g.bjd_tdb.values, g.v.values, g.ev.values
    out = dict(n_epochs=int(len(df)), n_good=int(len(g)), median_err=float(np.median(e)) if len(e) else np.nan,
               span_d=float(t.max() - t.min()) if len(t) else np.nan)
    if len(g) < 8:
        out["status"] = "too few good epochs"; return out
    # jitter from the controls (same magnitude/colour): ML jitter of a constant + trend model
    ctl = load_epoch_rv(live, "controls_rv")
    if ctl is None:
        ctl = load_epoch_rv(live, "controls")
    jit = []
    if ctl is not None and "source_id" in ctl.columns:
        for sid, c in ctl[ctl.good].groupby("source_id"):
            if len(c) >= 8:
                jit.append(rvfit.ml_jitter(c.bjd_tdb.values, c.v.values, c.ev.values, trend=1))
    jitter = float(np.median(jit)) if jit else 0.0
    out["control_jitter_kms"] = jitter; out["n_control_rv_stars"] = len(jit)
    # control check: K at the target's ephemeris should be ~N(0,1) in units of sigma_K
    zc = []
    if ctl is not None and "source_id" in ctl.columns:
        for sid, c in ctl[ctl.good].groupby("source_id"):
            if len(c) >= 8:
                fc = rvfit.fit(c.bjd_tdb.values, c.v.values, c.ev.values, jitter=jitter, trend=2)
                zc.append(fc["K"] / fc["sigma_K"])
    out["control_K_over_sigma"] = dict(n=len(zc), mean=float(np.mean(zc)) if zc else None, sd=float(np.std(zc)) if zc else None)
    jt = rvfit.ml_jitter(t, v, e, trend=2)
    out["target_ml_jitter_kms"] = float(jt)
    for lab, j in (("control_jitter", jitter), ("target_jitter", jt)):
        r = rvfit.fit(t, v, e, jitter=j, trend=2)
        out[lab] = r
    # mass of b from the K posterior (flat prior in K >= 0), using the control jitter (pre-registered choice)
    r = out["control_jitter"]
    out["robust_t"] = rvfit.fit_robust(t, v, e, jitter=jitter, trend=2)
    out["null_trial_ephemerides"] = rvfit.null_test(t, v, e, jitter=jitter, trend=2)
    out["selection"] = dict(n_epochs_flagged=int(df["outlier_flag"].sum()) if "outlier_flag" in df else None,
                            n_used=int(len(g)),
                            frac_rv_outlier_p_gt0p5=float((df.get("rp_out", pd.Series(dtype=float)) > 0.5).mean()) if "rp_out" in df else None)
    # an eccentric orbit shifts the phase of the fundamental: a large offset means the fixed-phase K is biased low
    out["phase_check"] = dict(amp_free=float(r["amp_free"]), phase_offset_deg=float(r["phase_offset_deg"]),
                              amp_free_over_K=float(r["amp_free"] / max(abs(r["K"]), 1e-9)))
    if abs(r["phase_offset_deg"]) > 60:
        out["phase_check"]["warning"] = "phase offset > 60 deg: the circular K understates the true amplitude (eccentricity); read amp_free"
    Ks = np.linspace(0, 30, 3001); like = np.exp(-0.5 * ((Ks - r["K"]) / r["sigma_K"]) ** 2)
    cdf = np.cumsum(like); cdf /= cdf[-1]
    qK = [float(np.interp(q, cdf, Ks)) for q in (0.025, 0.16, 0.5, 0.84, 0.975)]
    out["K_posterior_q"] = qK
    out["Mb_Msun_q"] = [float(rvfit.mass_of_K(k)[0]) for k in qK]
    out["Mb_MJ_q"] = [m * 1047.57 for m in out["Mb_Msun_q"]]
    # periodogram of residuals (sanity: is the power at 11.62 d, or at 2P (an EB at twice the period)?)
    Ps = np.exp(np.linspace(np.log(1.5), np.log(300), 4000))
    s2 = np.sqrt(e ** 2 + jitter ** 2)
    pw = []
    for P in Ps:
        Dm = np.vstack([np.ones_like(t), (t - t.mean()) / 365.25, ((t - t.mean()) / 365.25) ** 2,
                        np.sin(2 * np.pi * t / P), np.cos(2 * np.pi * t / P)]).T
        b, c, chi = rvfit.wls(Dm, v, s2)
        pw.append(chi)
    pw = np.array(pw)
    D0 = np.vstack([np.ones_like(t), (t - t.mean()) / 365.25, ((t - t.mean()) / 365.25) ** 2]).T
    _, _, chi0 = rvfit.wls(D0, v, s2)
    out["periodogram_best"] = dict(P=float(Ps[np.argmin(pw)]), dchi2=float(chi0 - pw.min()),
                                   dchi2_at_P_b=float(chi0 - np.interp(P_B, Ps, pw)), dchi2_at_2P_b=float(chi0 - np.interp(2 * P_B, Ps, pw)))
    out["_data"] = dict(t=t.tolist(), v=v.tolist(), e=e.tolist())
    return out


# ------------------------------------------------------------------------------------------------ D
def block_D(live, A):
    fs = dl_files(live, "target", "EPOCH_PHOTOMETRY")
    if not fs:
        return dict(status="no epoch photometry")
    df = pd.concat([as_df(read_any(f)) for f in fs], ignore_index=True)
    if "source_id" in df.columns and A.get("gaia_source"):
        df = df[df.source_id.astype("int64") == int(A["gaia_source"]["source_id"])]
    out = {}
    for band, tc, mc in (("G", "g_obs_time", "g_mag"), ("BP", "bp_obs_time", "bp_mag"), ("RP", "rp_obs_time", "rp_mag")):
        if tc not in df or mc not in df:
            continue
        t = tcb2tdb(pd.to_numeric(df[tc], errors="coerce").values + JD_OFF)
        m = pd.to_numeric(df[mc], errors="coerce").values
        ok = np.isfinite(t) & np.isfinite(m)
        t, m = t[ok], m[ok]
        n = np.round((t - T0_B) / P_B); dt = t - (T0_B + n * P_B)
        intr = np.abs(dt) < T14 / 2
        oot = np.abs(dt) > T14
        med = np.median(m[oot]); mad = 1.4826 * np.median(np.abs(m[oot] - med))
        pts = [dict(bjd_tdb=float(tt_), dt_h=float(d_ * 24), dmag_mmag=float(1e3 * (mm - med)), z=float((mm - med) / mad))
               for tt_, d_, mm in zip(t[intr], dt[intr], m[intr])]
        out[band] = dict(n=int(len(m)), n_in_transit=int(intr.sum()), oot_median=float(med), oot_robust_sd_mmag=float(1e3 * mad),
                         in_transit=pts, expected_flat_mmag=12.6)
    return out



# ------------------------------------------------------------------------------------------------ F
def block_F(B):
    """Light-travel-time test with the TESS transit times (paper Table 3, 18 transits 2018-2026).
    If DR4 gives the outer orbit, the F star's line-of-sight motion z(t) is fixed up to a sign (astrometry alone
    cannot tell omega from omega + 180 deg). Transits ON the F star must then show a timing delay z/c with
    |s| = 1; transits on the outer companion (bound-EB variant) would show |s| = M_F / M_c (~3.4 for 0.38 Msun),
    opposite in sign; no companion (or transits unaffected) gives s = 0. Fit O-C = c0 + c1 E + s * LTTE(t)."""
    if "kep" not in B or B.get("verdict", {}).get("best_model") != "kep":
        return dict(status="no Keplerian outer orbit")
    import csv as _csv
    rows = list(_csv.DictReader(open(f"{PROJ}/paper/data/transit_times.csv")))
    E = np.array([int(r["epoch"]) for r in rows]); tc = np.array([float(r["tc_bjd_tdb"]) for r in rows])
    sig = np.array([float(r["sigma_min_formal"]) for r in rows]) / 1440.0 * 1.73
    J2017_5 = 2451545.0 + 17.5 * 365.25
    from astrofit import kepler_E
    from bayes_orbit import flux_ratio

    def one(k, Mc):
        M = k["M0"] + 2 * np.pi * (tc - J2017_5) / k["P_d"]
        Ek = kepler_E(M, k["e"])
        X = np.cos(Ek) - k["e"]; Y = np.sqrt(1 - k["e"] ** 2) * np.sin(Ek)
        w, inc = np.radians(k["omega_deg"]), np.radians(k["i_deg"])
        a_star_au = k["a0_mas"] / k["plx"]          # a0 here is the F star's reflex orbit (set in block_B)
        z = a_star_au * (np.sin(w) * np.sin(inc) * X + np.cos(w) * np.sin(inc) * Y)
        ltte = z * 499.004784 / 86400.0
        D = np.vstack([np.ones_like(E), E, ltte]).T / sig[:, None]
        yv = tc / sig
        beta, *_ = np.linalg.lstsq(D, yv, rcond=None)
        cov = np.linalg.inv(D.T @ D)
        s_hat, s_err = float(beta[2]), float(np.sqrt(cov[2, 2]))
        chi2_min = float(np.sum((yv - D @ beta) ** 2))
        # a sample whose own orbit fits the transit times badly must not be saved by a free scale factor
        lnL = lambda s: -0.5 * (chi2_min + (s_hat - s) ** 2 / s_err ** 2)
        # the bound-EB variant needs the outer companion to supply the 1.15 % dip: f_pair >= 0.0115 in the TESS band
        fG = float(flux_ratio(Mc, k["plx"])) if np.isfinite(Mc) else 0.0
        ratio = M_F / Mc if np.isfinite(Mc) and Mc > 0 else np.nan
        return dict(a_star_au=a_star_au, amp_min=float(1440 * (ltte.max() - ltte.min()) / 2), s_hat=s_hat, s_err=s_err,
                    chi2_min=chi2_min, flux_ratio=fG, eb_possible=bool(fG >= 0.0115),
                    lnL_onF=lnL(+1.0), lnL_on_companion=(lnL(ratio) if (fG >= 0.0115 and np.isfinite(ratio)) else -np.inf),
                    lnL_zero=lnL(0.0), ratio=ratio)
    samples = B.get("_post_samples") or [dict(B["kep"], Mc=((B.get("companion_mass") or {}).get("Mc_solutions") or [np.nan])[0])]
    res = [one(k, k.get("Mc", np.nan)) for k in samples]
    q = lambda key: [float(v) for v in np.nanpercentile([r[key] for r in res], [16, 50, 84])]
    # marginal likelihoods over the orbit posterior (mean of likelihoods, not of log-likelihoods)
    mL = lambda key: float(np.log(np.nanmean(np.exp([r[key] for r in res]))))
    out = dict(n_samples=len(res), ltte_amp_min_q=q("amp_min"), s_hat_q=q("s_hat"), s_err_q=q("s_err"), mass_ratio_q=q("ratio"),
               lnL_onF=mL("lnL_onF"), lnL_on_companion=mL("lnL_on_companion"), lnL_zero=mL("lnL_zero"))
    return out


# ------------------------------------------------------------------------------------------------ main
def main(live):
    rep = os.path.join(live, "report"); os.makedirs(rep, exist_ok=True)

    def run(name, fn, *a):
        """A failure in one block must never stop the others: the watcher runs unattended, and a partial report with a
        named error is worth far more than no report at all."""
        try:
            return fn(*a)
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            print(f"[block {name} FAILED] {e!r}\n{tb}", flush=True)
            return dict(status=f"ERROR in block {name}: {e!r}", traceback=tb[-2000:], failed=True)

    A = run("A", block_A, live)
    B = run("B", block_B, live, A)
    C = run("C", block_C, live, A, B)
    D = run("D", block_D, live, A)
    F = run("F", block_F, B)
    from update_dr4 import update
    E = run("E", update, A, B, C, D)
    R = dict(A=A, B={k: v for k, v in B.items() if k != "periodogram" and not k.startswith("_")},
             C={k: v for k, v in C.items() if k != "_data" and not k.startswith("_")}, D=D, E=E, F=F)
    json.dump(R, open(os.path.join(rep, "report.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    run("figs", make_figs, rep, B, C)
    md = render_md(R)
    open(os.path.join(rep, "report.md"), "w", encoding="utf-8").write(md)
    print(md)
    return R


def make_figs(rep, B, C):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    if "periodogram" in B:
        fig, ax = plt.subplots(figsize=(7, 3))
        pg = B["periodogram"]; y = np.array(pg.get("nll", pg.get("chi2")))
        ax.semilogx(np.array(pg["P"]) / 365.25, y - np.nanmin(y))
        ax.set_xlabel("trial period (yr)"); ax.set_ylabel("Delta(-lnL) above the best Keplerian"); fig.tight_layout()
        fig.savefig(os.path.join(rep, "astro_periodogram.png"), dpi=130)
        plt.close(fig)
    if "_data" in C:
        t, v, e = map(np.array, (C["_data"]["t"], C["_data"]["v"], C["_data"]["e"]))
        ph = ((t - T0_B) / P_B) % 1
        r = C["control_jitter"]
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.errorbar(ph, v - r["gamma"], e, fmt="o", ms=3, alpha=0.7)
        x = np.linspace(0, 1, 300)
        ax.plot(x, -rvfit.K_of_mass(0.112) * np.sin(2 * np.pi * x), "r--", label="b = 0.112 Msun (8.4 km/s)")
        ax.plot(x, -r["K"] * np.sin(2 * np.pi * x), "k-", label=f"fit K = {r['K']:.1f} +- {r['sigma_K']:.1f} km/s")
        ax.set_xlabel("phase from transit"); ax.set_ylabel("RV - gamma (km/s)"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(rep, "rv_phase.png"), dpi=130); plt.close(fig)


def render_md(R):
    A, B, C, D, E = R["A"], R["B"], R["C"], R["D"], R["E"]
    L = ["# Gaia DR4 day-one report: TIC 317801367", ""]
    gs = A.get("gaia_source") or {}
    L += ["## A. Catalogue", f"- DR4 source_id {gs.get('source_id')}; RUWE {gs.get('ruwe')} (DR3 1.758); AEN {gs.get('astrometric_excess_noise')} mas (DR3 0.133)",
          f"- astrometric_params {gs.get('astrometric_params')}, astrometry_origin {gs.get('astrometry_origin')}; non_single_star {(A.get('flags') or {}).get('non_single_star')}",
          f"- NSS rows: " + ", ".join(f"{k}={len(v) if v else 0}" for k, v in A["tables"].items()), ""]
    if "verdict" in B:
        L += ["## B. Epoch astrometry", f"- {B['n_ccd']} CCD obs in {B['n_transits']} transits; UWE(5p) {B['uwe_5p']:.2f}; jitter(5p) {B['jitter_5p']:.3f} mas",
              f"- transit level (ML jitter per model): dBIC accel {B['transit_level']['dbic_accel']:.1f} (FAP {B.get('fap_accel')}), jerk {B['transit_level']['dbic_jerk']:.1f} (FAP {B.get('fap_jerk')}), Keplerian {B['transit_level']['dbic_kep']:.1f} (FAP {B.get('fap_kep')}); Kep vs jerk {B['transit_level']['dbic_kep_vs_jerk']:.1f}; jitter 5p/kep {B['transit_level']['jitter_5p']:.3f}/{B['transit_level']['jitter_kep']:.3f} mas",
              f"- CCD level (diagnostic only, formal errors, no clip): dBIC accel {B.get('dbic_accel_ccd', float('nan')):.1f}, jerk {B.get('dbic_jerk_ccd', float('nan')):.1f}; 5-sigma outlier fraction {B.get('frac_out_5p', float('nan')):.4f}",
              f"- scan-angle harmonics (3th, 5th): the Keplerian beats them by dBIC {B.get('scan_angle', {}).get('dbic_kep_vs_scan', float('nan')):.1f}",
              f"- **verdict: {B['verdict']}**"]
        rp = B.get("replay_dr2_dr3") or {}
        if rp.get("dmu_DR3_minus_DR2"):
            dm = rp["dmu_DR3_minus_DR2"]
            L += [f"- replay of the DR2/DR3 windows: UWE {rp.get('DR2', {}).get('uwe', float('nan')):.2f} (DR2) / "
                  f"{rp.get('DR3', {}).get('uwe', float('nan')):.2f} (DR3) / {rp.get('DR4', {}).get('uwe', float('nan')):.2f} (full); "
                  f"|dmu(DR3-DR2)| = {dm['mag']:.3f} mas/yr vs 0.798 in the catalogues"]
        for key, lab in (("replay_uwe_dr3", "DR3-window UWE"), ("replay_dmu", "|dmu(DR3-DR2)|")):
            rr = (B.get("replay_rank") or {}).get(key)
            if rr:
                L += [f"  - {lab}: target {rr['target']:.3f} is above {100 * rr['frac_controls_below']:.1f} % of {rr['n']} controls (median {rr['controls_median']:.3f})"]
        if B.get("fap_calibration"):
            L += [f"- FAP calibration: {B['fap_calibration']}"]
        if "kep" in B:
            k = B["kep"]; sd = B.get("kep_boot_sd", {})
            if B["verdict"].get("best_model") in ("kep", "instrumental"):
                L += [f"- Keplerian: P {k['P_d']:.0f} +- {sd.get('P_d', float('nan')):.0f} d, e {k['e']:.2f} +- {sd.get('e', float('nan')):.2f}, a0 {k['a0_mas']:.3f} +- {sd.get('a0_mas', float('nan')):.3f} mas, i {k['i_deg']:.1f}, plx {k['plx']:.4f}"]
            else:
                L += [f"- best Keplerian trial (rejected): P {k['P_d']:.0f} d, a0 {k['a0_mas']:.3f} mas, e {k['e']:.2f}"]
        if "kep_posterior" in B:
            kp = B["kep_posterior"]
            L += [f"- posterior (2.5/16/50/84/97.5 %): P {[round(x, 2) for x in kp['P_yr']]} yr; e {[round(x, 2) for x in kp['e']]}; a0 {[round(x, 3) for x in kp['a0_mas']]} mas; i {[round(x, 1) for x in kp['i_deg']]} deg; jitter {[round(x, 3) for x in kp['jitter_mas']]} mas",
                  f"- evidence: lnZ(orbit) - lnZ(no orbit) = {kp.get('dlnZ', float('nan')):.1f} +- {kp.get('lnZ_err', float('nan')):.1f} (nested sampling, paper prior)"]
        if "companion_mass" in B:
            cm = B['companion_mass']
            L += [f"- companion mass (Msun, 2.5/16/50/84/97.5 %): {[round(x, 2) for x in cm.get('Mc_q', [])]}; P(Mc < 0.6) {cm.get('P_Mc_lt_0p6')}, P(Mc > 0.8) {cm.get('P_Mc_gt_0p8')}"]
        L += [f"- b wobble (11.6 d, phase-locked) on Keplerian: dchi2 {B['bwobble_on_kep']['dchi2']:.1f}, amp {B['bwobble_on_kep']['amp_uas']:.1f} +- {B['bwobble_on_kep']['sig_amp_uas']:.1f} uas (star predicts {B['bwobble_on_kep']['expected_star_uas']:.1f})", ""]
    else:
        L += ["## B. Epoch astrometry", f"- {B.get('status')}", ""]
    if "control_jitter" in C:
        r = C["control_jitter"]
        L += ["## C. Epoch RVs", f"- {C['n_good']}/{C['n_epochs']} good epochs, median error {C['median_err']:.1f} km/s; control jitter {C['control_jitter_kms']:.2f} km/s ({C['n_control_rv_stars']} stars)",
              f"- **K(b) = {r['K']:.2f} +- {r['sigma_K']:.2f} km/s** (star predicts 8.40, 1 MJ predicts 0.076); ln L(star)/L(K=0) = {r['lnLR_star_vs_zero']:.1f}",
              f"- M_b quantiles (2.5/16/50/84/97.5 %): {[round(x, 1) for x in C['Mb_MJ_q']]} MJ",
              f"- control K/sigma: {C['control_K_over_sigma']}; residual periodogram best {C['periodogram_best']}"]
        if "robust_t" in C:
            rt = C["robust_t"]
            L += [f"- Student-t (nu = 4) fit: K {rt['K']:.2f} +- {rt['sigma_K']:.2f} km/s ({rt['n_downweighted']} epochs downweighted); selection: {C.get('selection')}"]
        if "null_trial_ephemerides" in C:
            nt = C["null_trial_ephemerides"]
            L += [f"- K at {nt['n']} trial periods away from the ephemeris: mean {nt['mean']:.2f}, sd {nt['sd']:.2f}, 99th pct {nt['z99']:.2f}, max {nt['zmax']:.2f} (sigma_K calibration)"]
        if "phase_check" in C:
            pc = C["phase_check"]
            L += [f"- free-phase amplitude {pc['amp_free']:.2f} km/s, phase offset {pc['phase_offset_deg']:.1f} deg (amp_free/K {pc['amp_free_over_K']:.2f})" + (f" — {pc['warning']}" if pc.get("warning") else "")]
        L += [""]
    else:
        L += ["## C. Epoch RVs", f"- {C.get('status')}", ""]
    L += ["## D. Epoch photometry"]
    for b, v in D.items():
        if isinstance(v, dict) and "in_transit" in v:
            L += [f"- {b}: {v['n']} points, {v['n_in_transit']} in transit; oot sd {v['oot_robust_sd_mmag']:.1f} mmag; in-transit: " +
                  "; ".join(f"dt {p['dt_h']:+.2f} h -> {p['dmag_mmag']:+.1f} mmag (z {p['z']:+.1f})" for p in v["in_transit"])]
    if not D or "status" in D:
        L += [f"- {D.get('status')}"]
    F = R.get("F", {})
    L += ["", "## F. Light-travel time in the TESS transit times"]
    if "s_hat_q" in F:
        L += [f"- over {F['n_samples']} orbit-posterior samples: predicted LTTE half-range {F['ltte_amp_min_q']} min; fitted scale s {F['s_hat_q']} +- {F['s_err_q']} "
              f"(on F: |s| = 1; on outer companion: |s| = M_F/M_c {F['mass_ratio_q']}; none: 0); marginal lnL onF {F['lnL_onF']:.1f}, on companion {F['lnL_on_companion']:.1f}, zero {F['lnL_zero']:.1f}"]
    else:
        L += [f"- {F.get('status')}"]
    L += ["", "## E. Updated probabilities", "```", json.dumps(E, indent=1), "```"]
    return "\n".join(L)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ["LOCALAPPDATA"], "exo-hunt", "dr4", "live"))
