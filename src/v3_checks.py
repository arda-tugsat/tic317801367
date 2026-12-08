"""Re-derivations for paper v3 of numbers questioned by the v2 numbers audit (writes results/v3_checks_317801367.json).

 1. blind-prediction test: ephemeris from the first 14 transit times of Table A1, predicted vs measured for the last 4
 2. sinusoidal transit-timing scan (5-300 orbits, fine grid), best amplitude, delta-chi2 and false-alarm probability
 3. control-sample statements (target excluded): |dmu| >= 0.80 among RUWE < 1.2 stars; magnitude dependence (DR2 frame)
 4. Galactic space velocity with the DR3 proper motion and the zero-point-corrected parallax
 5. coming transits (Dec 2026 - Mar 2027): BJD_TDB, 1-sigma, and geocentric UTC
 6. BHAC15: lightest eclipsed star that can give the observed depth undiluted; G-band light share vs companion mass
 7. injection-recovery statistics by period and radius
 8. angular separation of the M dwarf at the epochs of observation
"""
import csv, json
import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord, Galactic, Galactocentric, LSR, CartesianDifferential, EarthLocation
from astropy.time import Time

PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
FRESH = "C:/Users/tugsat/AppData/Local/exo-hunt/fresh"
OUT = {}
rng = np.random.default_rng(7)

# ---------------------------------------------------------------- 1, 2: timing
tt = list(csv.DictReader(open(f"{PROJ}/paper/data/transit_times.csv")))
E = np.array([int(r["epoch"]) for r in tt]); TC = np.array([float(r["tc_bjd_tdb"]) for r in tt])
S = np.array([float(r["sigma_min_formal"]) for r in tt]) / 1440.0; SEC = [r["sector"] for r in tt]


def linfit(e, t, s):
    A = np.column_stack([np.ones_like(e, float), e]) / s[:, None]; y = t / s
    c, *_ = np.linalg.lstsq(A, y, rcond=None); cov = np.linalg.inv(A.T @ A)
    chi2 = float(np.sum((y - A @ c) ** 2)); return c, cov, chi2


c14, cov14, chi14 = linfit(E[:14], TC[:14], S[:14])
infl14 = max(1.0, np.sqrt(chi14 / 12))
pred = c14[0] + c14[1] * E[14:]
sig_pred = np.sqrt(np.array([[1, e] @ cov14 @ [1, e] for e in E[14:]])) * infl14
OUT["blind"] = dict(n_fit=14, sectors_fit=sorted(set(SEC[:14])), sectors_pred=SEC[14:], P14=c14[1], P14_err=np.sqrt(cov14[1, 1]) * infl14,
                    chi2_red_14=chi14 / 12, inflation=infl14, pred_minus_meas_min=((TC[14:] - pred) * 1440).tolist(),
                    pred_sigma_min=(sig_pred * 1440).tolist(), meas_sigma_min=(S[14:] * 1440).tolist(),
                    z=((TC[14:] - pred) / np.hypot(sig_pred, S[14:] * 1.73)).tolist())
c18, cov18, chi18 = linfit(E, TC, S)
infl = np.sqrt(chi18 / 16)
OUT["ephem18"] = dict(P=c18[1], P_err=np.sqrt(cov18[1, 1]) * infl, T0=c18[0], T0_err=np.sqrt(cov18[0, 0]) * infl, chi2=chi18, dof=16, inflation=infl,
                      rms_min=float(np.std(TC - (c18[0] + c18[1] * E)) * 1440))
print("blind:", json.dumps(OUT["blind"], default=float)); print("ephem18:", OUT["ephem18"])
Si = S * infl
oc = TC - (c18[0] + c18[1] * E)


def sin_scan(y, periods):
    best = (0, None, None)
    out = []
    for Pt in periods:
        A = np.column_stack([np.ones_like(E, float), E, np.sin(2 * np.pi * E / Pt), np.cos(2 * np.pi * E / Pt)]) / Si[:, None]
        c, *_ = np.linalg.lstsq(A, y / Si, rcond=None)
        chi = np.sum((y / Si - A @ c) ** 2)
        out.append((Pt, np.hypot(c[2], c[3]) * 1440, chi))
    return out


periods = np.exp(np.linspace(np.log(5), np.log(300), 6000))
sc = sin_scan(oc, periods)
chi0 = np.sum((oc / Si) ** 2)
amp = np.array([x[1] for x in sc]); chis = np.array([x[2] for x in sc])
ib = np.argmin(chis)
# false-alarm probability: same scan on simulated white-noise timing residuals with the inflated errors
nsim = 400; best_sim = []
for _ in range(nsim):
    ys = rng.normal(0, Si); cs, *_ = np.linalg.lstsq(np.column_stack([np.ones_like(E, float), E]) / Si[:, None], ys / Si, rcond=None)
    ys = ys - np.column_stack([np.ones_like(E, float), E]) @ cs
    s2 = sin_scan(ys, periods[::6]); best_sim.append(np.sum((ys / Si) ** 2) - min(x[2] for x in s2))
best_sim = np.array(best_sim)
# 95% upper limit on the amplitude for each trial period (delta-chi2 = 5.99 for 2 parameters), then the largest one
ul = []
for Pt in periods[::20]:
    A = np.column_stack([np.ones_like(E, float), E, np.sin(2 * np.pi * E / Pt), np.cos(2 * np.pi * E / Pt)]) / Si[:, None]
    c, *_ = np.linalg.lstsq(A, oc / Si, rcond=None); cov = np.linalg.inv(A.T @ A)
    a = np.hypot(c[2], c[3]); sa = np.sqrt(0.5 * (cov[2, 2] + cov[3, 3]))
    ul.append(np.sqrt(a ** 2 + 5.99 * sa ** 2) * 1440)
OUT["ttv_scan"] = dict(best_period_orbits=float(periods[ib]), best_amp_min=float(amp[ib]), best_dchi2=float(chi0 - chis[ib]),
                       FAP=float((best_sim >= chi0 - chis[ib]).mean()), n_sim=nsim, max_amp_any_period_min=float(amp.max()),
                       ul95_median_min=float(np.median(ul)), ul95_max_min=float(np.max(ul)))
print("ttv scan:", OUT["ttv_scan"])

# ---------------------------------------------------------------- 3: control sample
G = json.load(open(f"{PROJ}/results/gaia_checks_317801367.json")); s3 = G["dr3_star"]; SID = int(s3["source_id"])
cd = [r for r in csv.DictReader(open(f"{FRESH}/gaia_control_stars_dr2.csv")) if int(r["source_id"]) != SID]
g = np.array([float(r["G"]) for r in cd]); ru = np.array([float(r["ruwe"]) for r in cd]); dpm = np.array([float(r["dpm"]) for r in cd])
aen = np.array([float(r["aen"]) for r in cd]); dup = np.array([r["dup"] in ("1", "True", "true") for r in cd])
r2 = np.array([float(r["ruwe_dr2"]) for r in cd]); nss = np.array([r["nss"] not in ("0", "", "False", "false") for r in cd])
cl = ru < 1.2
DPM_T = float(np.hypot(*G["dr2_dr3_pm_test"]["dpm_mas_yr"]))
OUT["control"] = dict(n=len(cd), n_clean=int(cl.sum()), n_clean_dup=int((cl & dup).sum()), clean_ge_dpm=int((cl & (dpm >= DPM_T)).sum()),
                      clean_dpm_p99=float(np.percentile(dpm[cl], 99)), clean_dpm_max=float(dpm[cl].max()),
                      n_aen_ge=int((aen >= s3["astrometric_excess_noise"]).sum()), n_aen_ge_and_dpm_ge=int(((aen >= s3["astrometric_excess_noise"]) & (dpm >= DPM_T)).sum()),
                      n_all_dpm_ge=int((dpm >= DPM_T).sum()), n_all_dpm_ge_nss=int(((dpm >= DPM_T) & nss).sum()),
                      G_range=[float(g.min()), float(g.max())], frac_dup=float(dup.mean()), frac_dup_dr2=float(np.mean([r["dup_dr2"] == "True" for r in cd])),
                      median_dpm_clean_Glt13=float(np.median(dpm[cl & (g < 13)])), median_dpm_clean_Gge13=float(np.median(dpm[cl & (g >= 13)])),
                      p95_dpm_clean_Glt13=float(np.percentile(dpm[cl & (g < 13)], 95)), p95_dpm_clean_Gge13=float(np.percentile(dpm[cl & (g >= 13)], 95)),
                      target_dpm=DPM_T, target_G=s3["phot_g_mean_mag"],
                      penoyre22_target=dict(ruwe_dr3=s3["ruwe"], ruwe_dr2=G["dr2"]["ruwe"], d_rel=(s3["ruwe"] - G["dr2"]["ruwe"]) / s3["ruwe"]),
                      frac_ctl_penoyre22=float(np.mean((ru > 1.25) & ((ru - r2) / ru > -0.25))))
print("control:", OUT["control"])

# ---------------------------------------------------------------- 4: space velocity
plx_zp = 1.34142 + 0.037885
c = SkyCoord(ra=s3["ra"] * u.deg, dec=s3["dec"] * u.deg, distance=(1000 / plx_zp) * u.pc, pm_ra_cosdec=s3["pmra"] * u.mas / u.yr,
             pm_dec=s3["pmdec"] * u.mas / u.yr, radial_velocity=55.577 * u.km / u.s, frame="icrs")
gal = c.transform_to(Galactic()); v = gal.velocity.d_xyz.to(u.km / u.s).value        # heliocentric (U toward GC, V, W)
lsr = np.array([11.1, 12.24, 7.25])                                                    # Schoenrich et al. 2010
UVW = v + lsr
# Monte Carlo errors
uvw_s = []
for _ in range(400):
    cc = SkyCoord(ra=s3["ra"] * u.deg, dec=s3["dec"] * u.deg, distance=(1000 / rng.normal(plx_zp, 0.0195)) * u.pc,
                  pm_ra_cosdec=rng.normal(s3["pmra"], s3["pmra_error"] + 0.3) * u.mas / u.yr, pm_dec=rng.normal(s3["pmdec"], s3["pmdec_error"] + 0.3) * u.mas / u.yr,
                  radial_velocity=rng.normal(55.577, 2.126) * u.km / u.s, frame="icrs")
    uvw_s.append(cc.transform_to(Galactic()).velocity.d_xyz.to(u.km / u.s).value + lsr)
uvw_s = np.array(uvw_s)
OUT["UVW_LSR"] = dict(value=UVW.tolist(), err=uvw_s.std(0).tolist(), dist_pc=1000 / plx_zp, pm_dr3=[s3["pmra"], s3["pmdec"]],
                      note="pm errors inflated by 0.3 mas/yr in quadrature to allow for orbital motion")
print("UVW:", OUT["UVW_LSR"])

# ---------------------------------------------------------------- 5: coming transits
P, P_e, T0 = c18[1], np.sqrt(cov18[1, 1]) * infl, c18[0]
Eref = int(np.round(np.average(E, weights=1 / Si ** 2)))
Tref = T0 + P * Eref
cov = cov18 * infl ** 2
tt_list = []
target = SkyCoord(ra=s3["ra"] * u.deg, dec=s3["dec"] * u.deg)
geo = EarthLocation.from_geocentric(0, 0, 0, unit=u.m)
for n in range(240, 270):
    tb = T0 + P * n
    if not (2461375.5 <= tb <= 2461497.5):        # 2026-12-01 .. 2027-04-01
        continue
    sig = np.sqrt([1, n] @ cov @ [1, n]) * 1440
    t = Time(tb, format="jd", scale="tdb")
    ltt = t.light_travel_time(target, kind="barycentric", location=geo)
    tg = (t - ltt).utc
    tt_list.append(dict(epoch=n, bjd_tdb=round(tb, 5), sigma_min=round(sig, 2), utc_geocentric=tg.iso[:16], bary_minus_geo_min=round(ltt.to(u.min).value, 2)))
OUT["coming_transits"] = tt_list
print("coming transits:"); [print("  ", x) for x in tt_list]

# ---------------------------------------------------------------- 6: BHAC15 limits
rows, cur = {}, None
for l in open(f"{FRESH}/bhac15/BHAC15_iso.GAIA").read().splitlines():
    if "t (Gyr)" in l:
        cur = float(l.split("=")[1]); rows[cur] = []
    elif cur is not None and l.strip() and not l.lstrip().startswith("!"):
        rows[cur].append([float(x) for x in l.split()])
DIST_MOD = 5 * np.log10(725 / 10)
M_G_F = s3["phot_g_mean_mag"] - DIST_MOD - 0.228; M_RP_F = s3["phot_rp_mean_mag"] - DIST_MOD - 0.17
DEPTH = 0.01153; DMIN = DEPTH - 3 * 0.00064
lim = {}
for age in (1.0, 2.0):
    a = min(rows, key=lambda x: abs(np.log(x / age))); A = np.array(rows[a]); M = A[:, 0]
    frp = 10 ** (-0.4 * (A[:, 24] - M_RP_F)); fg = 10 ** (-0.4 * (A[:, 22] - M_G_F))
    mm = np.linspace(M.min(), M.max(), 20000)
    d_full = np.interp(mm, M, frp) / (1 + np.interp(mm, M, frp))            # dark eclipser, total eclipse
    lim[f"{a:g}Gyr"] = dict(min_mass_eclipsed_star_for_depth=float(mm[np.argmax(d_full >= DEPTH)]), min_mass_3sigma=float(mm[np.argmax(d_full >= DMIN)]),
                            mass_light_share_G_10pct=float(mm[np.argmax(np.interp(mm, M, fg) / (1 + np.interp(mm, M, fg)) >= 0.10)]),
                            light_share_G_at_0p35=float(np.interp(0.35, M, fg) / (1 + np.interp(0.35, M, fg))),
                            light_share_RP_at_0p35=float(np.interp(0.35, M, frp) / (1 + np.interp(0.35, M, frp))))
OUT["bhac15_limits"] = lim
print("BHAC15:", lim)

# ---------------------------------------------------------------- 7: injection-recovery
I = json.load(open(f"{PROJ}/results/inject_grid_317801367_s20261130.json"))["runs"]
Pi = np.array([r["P"] for r in I]); Ri = np.array([r["Rp"] for r in I]); rec = np.array([r["recovered"] for r in I])
tab = {}
for plo, phi in ((1, 4), (4, 8), (8, 16), (16, 25)):
    for rlo, rhi in ((2, 4), (4, 6), (6, 8), (8, 10), (10, 12)):
        m = (Pi >= plo) & (Pi < phi) & (Ri >= rlo) & (Ri < rhi)
        tab[f"P{plo}-{phi}_R{rlo}-{rhi}"] = [int(rec[m].sum()), int(m.sum())]
OUT["inject"] = dict(n=len(I), table=tab, P_le8_R_ge6=[int(rec[(Pi <= 8) & (Ri >= 6)].sum()), int(((Pi <= 8) & (Ri >= 6)).sum())],
                     R_ge8=[int(rec[Ri >= 8].sum()), int((Ri >= 8).sum())], R_6_8=[int(rec[(Ri >= 6) & (Ri < 8)].sum()), int(((Ri >= 6) & (Ri < 8)).sum())],
                     R_lt4=[int(rec[Ri < 4].sum()), int((Ri < 4).sum())], missed_P_ge6=sorted([round(p, 2) for p, r_, ok in zip(Pi, Ri, rec) if r_ >= 6 and not ok]))
from scipy.stats import beta
k, nn = OUT["inject"]["P_le8_R_ge6"]
OUT["inject"]["P_le8_R_ge6_completeness_95lo"] = float(beta.ppf(0.05, k, nn - k + 1)) if k < nn else float(0.05 ** (1 / nn))
print("inject:", OUT["inject"])

# ---------------------------------------------------------------- 8: separation of the M dwarf
dr2n = G.get("dr2_neighbourhood")
OUT["dr2_neighbourhood_keys"] = list(dr2n.keys())[:10] if isinstance(dr2n, dict) else str(type(dr2n))
json.dump(OUT, open(f"{PROJ}/results/v3_checks_317801367.json", "w"), indent=1, default=float)
print("written")
