"""What is the 1.36-RJ object that transits TIC 317801367, if it orbits the F star? Per-draw class weights (paper v3).

For each Monte Carlo draw and class c in {giant planet (GP), brown dwarf (BD), very-low-mass star (VLMS, 0.075-0.2 Msun)}:
    w_c = R_c x L_R,c x L_occ,c x F_Fe,c            [per star, per dex of period at P = 11.62 d, per Earth radius]
  R_c     occurrence per dex of period in the 10-17 d bin (giant planets: Santerne et al. 2016 / Fressin et al. 2013;
          brown dwarfs: Santerne et al. 2016; VLMS: Moe & Di Stefano 2017 close-binary law extended below q = 0.3);
  L_R,c   probability density of the measured radius 1.36 +- 0.08 RJ for the class (empirical samples of transiting giant
          planets and brown dwarfs from exoplanet.eu with their own errors; BHAC15 radii for stars);
  L_occ,c likelihood ratio of the occultation (secondary-eclipse) scan for the class relative to no occultation
          (only stars are luminous enough to matter); scan errors scaled by 1.24 (measured z-score dispersion);
  F_Fe,c  metallicity (and stellar-mass) factor relative to the Kepler field.
Absolute units are kept so that joint_v3.py can convert TRICERATOPS' scenario scores (which omit all occurrence rates)
into probabilities. Also writes the class weights for the bound eclipsing-binary hypothesis (close-binary rate of the
companion, same metallicity factor as stellar binaries).
Writes results/nature_v3_317801367.json and results/nature_v3_draws.npz
"""
import glob, json
import numpy as np
import pandas as pd
from scipy.stats import norm

PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
FRESH = "C:/Users/tugsat/AppData/Local/exo-hunt/fresh"
rng = np.random.default_rng(20261201)
ND = 60000
RJ_RSUN = 71492.0 / 695700.0; RJ_RE = 71492.0 / 6378.137; MJ = 9.5459e-4
M_F, R_F, TEFF_F = 1.29, 1.30, 6491.0
R_OBS, R_ERR = 1.36, 0.08
K_B, B_B, P_B = 0.1074, 0.772, 11.6245054
AGE, AGE_ERR = 1.79, 1.0                      # FLAME 1.79 +- 0.52 Gyr, error doubled: FLAME assumes solar metallicity and
                                              # underestimates its age errors (Creevey et al. 2023; Fouesneau et al. 2023)
FEH, FEH_ERR = -0.30, 0.20                    # calibrated GSP-Phot (MARCS) -0.27 and StarHorse (EDR3) -0.33
SC = json.load(open(f"{PROJ}/results/scenario_v3_317801367.json"))
SEC = json.load(open(f"{PROJ}/results/secondary_317801367.json"))
OCC_SCALE = 1.24                              # std of depth/sigma over the 321 scan phases (measured: 1.244)
ph_s = np.array(SEC["scan"]["phase"]); d_s = np.array(SEC["scan"]["depth_ppm"]) / 1e6; s_s = np.array(SEC["scan"]["sigma_ppm"]) / 1e6 * OCC_SCALE
d05, s05 = SEC["combined_phase05"]["depth_ppm"] / 1e6, SEC["combined_phase05"]["sigma_ppm"] / 1e6 * OCC_SCALE
M_RP_F = SC["inputs"]["M_RP_F"]
OUT = dict(inputs=dict(FeH=[FEH, FEH_ERR], R_obs=[R_OBS, R_ERR], occ_scale=OCC_SCALE, occ_phase05_ppm=[d05 * 1e6, s05 * 1e6]))

# ------------------------------------------------------------------ reference samples (exoplanet.eu, 2026-11-30 download)
eu = pd.read_csv(f"{FRESH}/eu/exoplanet_eu.csv", low_memory=False)
tr = eu.detection_type.astype(str).str.contains("Primary Transit")
a_ = eu["semi_major_axis"].where(eu["semi_major_axis"].notna(), (eu["star_mass"] * (eu["orbital_period"] / 365.25) ** 2) ** (1 / 3))
teq = eu["star_teff"] * np.sqrt(eu["star_radius"] / (2 * a_ * 215.032))
rerr = 0.5 * (eu.radius_error_min.abs().fillna(0) + eu.radius_error_max.abs().fillna(0))
gp = eu[tr & eu["mass"].between(0.3, 13) & eu.radius.between(0.6, 2.5) & teq.between(900, 1300) & eu.star_teff.between(5500, 7500)
        & eu.orbital_period.between(0.5, 100)]
bd = eu[tr & eu["mass"].between(13, 80) & eu.radius.between(0.6, 2.0) & eu.orbital_period.between(0.3, 100)
        & eu.star_teff.between(4500, 7500) & (eu.star_age > 1.0)]


def emp_like(sample):
    """Population likelihood of R_obs: mean over the sample of N(R_obs | r_i, sqrt(R_ERR^2 + sigma_i^2)) (no smoothing kernel)."""
    s = np.hypot(R_ERR, rerr.loc[sample.index].values)
    return float(norm.pdf(R_OBS, sample.radius.values, s).mean())


L_GP = emp_like(gp); L_BD_emp = emp_like(bd)
OUT["samples"] = dict(GP=dict(n=int(len(gp)), L=L_GP, radius_16_50_84=np.percentile(gp.radius, [16, 50, 84]).tolist(),
                              frac_ge_1p36=float((gp.radius >= 1.36).mean()), period_median=float(gp.orbital_period.median())),
                      BD=dict(n=int(len(bd)), L=L_BD_emp, names=bd.name.tolist(), radius=bd.radius.tolist(), mass=bd["mass"].tolist()))
# warm-giant check: same Teq cut, P > 8 d only
gpw = gp[gp.orbital_period > 8]
OUT["samples"]["GP_P_gt_8d"] = dict(n=int(len(gpw)), L=emp_like(gpw) if len(gpw) > 3 else None)
print("GP sample", len(gp), "L_GP %.3f" % L_GP, "| P>8 d:", OUT["samples"]["GP_P_gt_8d"], "| BD sample", len(bd), "L_BD %.3f" % L_BD_emp, flush=True)


# ------------------------------------------------------------------ models
def bhac15(age):
    rows, cur = {}, None
    for l in open(f"{FRESH}/bhac15/BHAC15_iso.GAIA").read().splitlines():
        if "t (Gyr)" in l:
            cur = float(l.split("=")[1]); rows[cur] = []
        elif cur is not None and l.strip() and not l.lstrip().startswith("!"):
            rows[cur].append([float(x) for x in l.split()])
    ages = np.array(sorted(rows)); a = ages[np.argmin(np.abs(np.log(ages / age)))]
    A = np.array(rows[a]); return dict(M=A[:, 0], T=A[:, 1], R=A[:, 4], RP=A[:, 24])


ISO = {1.0: bhac15(1.0), 2.0: bhac15(2.0)}
atmo = []
for f in glob.glob(f"{FRESH}/atmo2020/evo/*_ATMO_CEQ_vega.txt"):
    d = np.loadtxt(f, comments="#")
    if d.ndim == 2 and d[0, 0] >= 0.008:
        atmo.append((d[0, 0], d[:, 1], d[:, 4]))
atmo.sort(key=lambda x: x[0]); ATMO_M = np.array([x[0] for x in atmo])


def atmo_R(M, age):
    Rm = np.array([np.interp(np.log10(age), np.log10(a[1]), a[2]) for a in atmo])
    return np.array([np.interp(M[j], ATMO_M, Rm[:, j]) for j in range(len(M))])


def planck(lam_nm, T):
    lam = lam_nm * 1e-9; return 1 / lam ** 5 / np.expm1(1.4388e-2 / (lam * T))


def band_ratio(Tc):
    """(contrast in the TESS band) / (contrast in Gaia RP) for a blackbody companion of Tc against the F star (flat bands)."""
    lt, lr = np.linspace(600, 1000, 400), np.linspace(630, 1050, 420)
    ct = np.trapz(planck(lt, Tc), lt) / np.trapz(planck(lt, TEFF_F), lt)
    cr = np.trapz(planck(lr, Tc), lr) / np.trapz(planck(lr, TEFF_F), lr)
    return ct / cr


# BD radius from ATMO (variant)
agesB = np.clip(rng.normal(AGE, AGE_ERR, 20000), 0.3, 6)
Mbd = 10 ** rng.uniform(np.log10(13 * MJ), np.log10(0.075), 20000)
Rbd = atmo_R(Mbd, agesB) / RJ_RSUN
L_BD_atmo = float(norm.pdf(R_OBS, Rbd, np.hypot(R_ERR, 0.04 * Rbd)).mean())
OUT["L_BD_atmo"] = L_BD_atmo

# VLMS radius and occultation: mass prior dN/dlogM ~ M^1.3 (MDS17 q^0.3 slope), age from FLAME, BHAC15 at 1 or 2 Gyr
nV = 80000
Mv = 10 ** rng.uniform(np.log10(0.075), np.log10(0.2), nV); wv = Mv ** 1.3; wv /= wv.mean()
agv = np.clip(rng.normal(AGE, AGE_ERR, nV), 0.3, 6)
iso_of = lambda key, M, a: np.where(a >= 1.4, np.interp(M, ISO[2.0]["M"], ISO[2.0][key]), np.interp(M, ISO[1.0]["M"], ISO[1.0][key]))
Tv = iso_of("T", Mv, agv)
BR = np.interp(Tv, np.linspace(2300, 3600, 27), [band_ratio(T) for T in np.linspace(2300, 3600, 27)])
OUT["tess_over_rp_contrast"] = dict(T2800=float(band_ratio(2800.0)), T3100=float(band_ratio(3100.0)))


def vlms_like(infl, ecc_mode):
    Rv = iso_of("R", Mv, agv) * infl / RJ_RSUN
    Fc = 10 ** (-0.4 * (iso_of("RP", Mv, agv) - M_RP_F)) * BR
    LR = wv * norm.pdf(R_OBS, Rv, np.hypot(R_ERR, 0.04 * Rv))
    if ecc_mode == "circular":
        ee, ww, wt = np.zeros(nV), rng.uniform(0, 2 * np.pi, nV), np.ones(nV)
    else:   # TRICERATOPS/MDS17 binary law p(e) ~ e^-0.4 below e_max(P), conditioned on the transit density and transit probability
        ee = rng.power(0.6, nV); emax = 1 - (P_B / 2.0) ** (-2 / 3); ee = np.where(ee > emax, rng.uniform(0, emax, nV), ee)
        ww = rng.uniform(0, 2 * np.pi, nV)
        g = (1 + ee * np.sin(ww)) / np.sqrt(1 - ee ** 2)
        wt = (1 + ee * np.sin(ww)) / (1 - ee ** 2) * norm.pdf(np.log(g), 0.0415, 0.12)
    phase = 0.5 + 2 / np.pi * ee * np.cos(ww)
    b_occ = B_B * (1 + ee * np.sin(ww)) / (1 - ee * np.sin(ww))
    vis = np.clip((1 + K_B - b_occ) / (2 * K_B), 0, 1)
    dexp = Fc / (1 + Fc) * vis
    inside = (phase >= ph_s[0]) & (phase <= ph_s[-1])
    dd = np.where(np.abs(phase - 0.5) < 1e-6, d05, np.interp(phase, ph_s, d_s))
    ss = np.where(np.abs(phase - 0.5) < 1e-6, s05, np.interp(phase, ph_s, s_s))
    lr = np.where(inside, np.exp(-((dd - dexp) ** 2 - dd ** 2) / (2 * ss ** 2)), 1.0)
    match = np.abs(Rv - R_OBS) < R_ERR
    info = dict(L_R=float(np.average(LR, weights=wt)), L_R_occ=float(np.average(LR * lr, weights=wt)),
                occ_ratio=float(np.average(LR * lr, weights=wt) / np.average(LR, weights=wt)),
                matched_mass=np.percentile(Mv[match], [16, 50, 84]).tolist(), matched_Teff=np.percentile(Tv[match], [16, 50, 84]).tolist(),
                matched_occ_ppm=float(np.median((Fc / (1 + Fc))[match]) * 1e6),
                mean_e=float(np.average(ee, weights=wt)), frac_no_occultation=float(np.average(vis == 0, weights=wt)))
    return info


VL = {}
for infl_name, infl in (("infl0", 1.0), ("infl1.6", 1.016), ("infl5", 1.05)):
    for em in ("ecc", "circular"):
        VL[f"{infl_name}_{em}"] = vlms_like(infl, em)
OUT["VLMS"] = VL
print("VLMS:", json.dumps(VL, indent=0)[:1500], flush=True)

# ------------------------------------------------------------------ occurrence rates per dex at P = 11.6 d (10-17 d bin = 0.2304 dex)
DEX = np.log10(17) - 1.0
lm = np.log10(M_F)
F1 = 0.020 + 0.04 * lm + 0.07 * lm ** 2; F2 = 0.039 + 0.07 * lm + 0.01 * lm ** 2
x = np.linspace(1.0, np.log10(17), 400)
fq03_bin = np.trapz(F1 + (F2 - F1 - 0.018 * 0.7) * (x - 1), x)          # q > 0.3 companions in the bin
A1 = 0.3 ** 0.3 / 0.3 ** -0.5
A2 = 1 + 0.3 / 0.7 * ((1 - 0.3 ** 0.5) / 0.5) / ((1 - 0.95 ** 0.5) / 0.5)  # twin excess F_twin = 0.3 above q = 0.95
I_gt03 = A1 * (0.95 ** 0.5 - 0.3 ** 0.5) / 0.5 + A2 * A1 * (1 - 0.95 ** 0.5) / 0.5
qlo, qhi = 0.075 / M_F, 0.2 / M_F
R_VLMS = fq03_bin * ((qhi ** 1.3 - qlo ** 1.3) / 1.3) / I_gt03 / DEX
R_BD = 0.0029 / np.log10(400)                                          # Santerne et al. 2016: 0.29 % for P < 400 d, log-flat
GP_RATES = dict(smoothed=(0.0012 / DEX, 0.69), santerne=(0.00025 / DEX, 0.68), fressin=(0.0027 / DEX, 0.22))
# companion's own close binary (SEB): MDS17 q > 0.3 rate at log P ~ 1.07 for a ~0.8 Msun primary (TRICERATOPS scaling for M < 1)
F1_1 = 0.020; R_EB_COMP = F1_1 * (0.65 + 0.35 * 0.8) * SC["priors"]["K_q_close"]
OUT["rates_per_dex"] = dict(VLMS=R_VLMS, BD=R_BD, GP={k: v[0] for k, v in GP_RATES.items()}, EB_companion=R_EB_COMP, fq03_bin=fq03_bin)
print("rates per dex:", OUT["rates_per_dex"], flush=True)


def f_close(feh):
    return np.interp(feh, [-1.0, -0.2, 0.5], [0.40, 0.24, 0.10])          # Moe et al. 2019 close-binary fraction vs [Fe/H]


def draws(gp_rate="smoothed", L_vlms_key="infl1.6_ecc", feh=(FEH, FEH_ERR), bd_like="emp", metal=True, family="B", gp_like="all"):
    n = ND
    fe = rng.normal(*feh, n); ref = rng.normal(0.0, 0.10, n)
    law = rng.random(n) < 0.5                                           # Fischer & Valenti 2005 vs Johnson et al. 2010
    bet = np.where(law, 2.0, rng.normal(1.2, 0.2, n)); alp = np.where(law, 0.0, rng.normal(1.0, 0.3, n))
    F_GP = 10 ** (bet * (fe - ref)) * M_F ** alp if metal else np.ones(n)
    F_BIN = f_close(fe) / f_close(ref) if metal else np.ones(n)
    if family == "B":
        mu, sl = GP_RATES[gp_rate]
        r_gp = mu * np.exp(rng.normal(0, sl, n)); r_bd = R_BD * np.exp(rng.normal(0, 0.59, n)); r_vl = R_VLMS * np.exp(rng.normal(0, 0.70, n))
    else:     # family A: Santerne et al. 2016 classification counts (45 GP : 3 BD : 1 + 1-5 hidden VLMS), scaled to the smoothed GP rate
        hid = rng.integers(1, 6, n); dd = np.array([rng.dirichlet([45, 3, 1 + h]) for h in hid])
        scale = GP_RATES["smoothed"][0] / dd[:, 0]; r_gp, r_bd, r_vl = dd[:, 0] * scale, dd[:, 1] * scale, dd[:, 2] * scale
    LB = L_BD_emp if bd_like == "emp" else L_BD_atmo
    LV = VL[L_vlms_key]["L_R_occ"]
    LG = L_GP if gp_like == "all" else OUT["samples"]["GP_P_gt_8d"]["L"]
    w = np.column_stack([r_gp * LG / RJ_RE * F_GP, r_bd * LB / RJ_RE * F_BIN, r_vl * LV / RJ_RE * F_BIN])
    r_eb = R_EB_COMP * np.exp(rng.normal(0, 0.3, n)) * F_BIN
    return w, r_eb


VARIANTS = {"baseline": {}, "gp_santerne": dict(gp_rate="santerne"), "gp_fressin": dict(gp_rate="fressin"), "familyA": dict(family="A"),
            "no_metal": dict(metal=False), "feh_m0.62_uncal": dict(feh=(-0.62, 0.20)), "vlms_infl0": dict(L_vlms_key="infl0_ecc"),
            "vlms_infl5": dict(L_vlms_key="infl5_ecc"), "vlms_circular": dict(L_vlms_key="infl1.6_circular"), "bd_atmo": dict(bd_like="atmo"),
            "gp_radius_P_gt_8d": dict(gp_like="P_gt_8d")}
save = {}
OUT["photometric_split_given_onF"] = {}
for k, kw in VARIANTS.items():
    w, reb = draws(**kw)
    save[f"{k}__w"] = w; save[f"{k}__reb"] = reb
    p = w / w.sum(1, keepdims=True)
    OUT["photometric_split_given_onF"][k] = dict(mean=p.mean(0).round(4).tolist(), p16=np.percentile(p, 16, 0).round(4).tolist(),
                                                 p84=np.percentile(p, 84, 0).round(4).tolist())
    print(f"{k:16s} given on-F, no astrometry: GP/BD/VLMS mean {p.mean(0).round(3)}  16% {np.percentile(p,16,0).round(3)}  84% {np.percentile(p,84,0).round(3)}", flush=True)
np.savez_compressed(f"{PROJ}/results/nature_v3_draws.npz", **save)
# TRICERATOPS' implied prior density for its TP scenario at the observed radius (sample_rp, M > 0.45 Msun, per Earth radius):
Norm1 = 1 / (2.5 + 81 * (6 ** -3 - 3 ** -3) / -3 + (6 ** -4 / 6 ** -0.5) * 81 * (20 ** 0.5 - 6 ** 0.5) / 0.5)
OUT["tric_rp_density_per_RE_at_obs"] = float(Norm1 * 81 * (6 ** -4 / 6 ** -0.5) * (R_OBS * RJ_RE) ** -0.5)
# radial-velocity semi-amplitude of the F star for each class (circular orbit, i = 87.65 deg)
K = lambda m: 28.4329 / np.sqrt(1) * (m / MJ * MJ / 9.5459e-4) * np.sin(np.radians(87.65)) * (M_F + m) ** (-2 / 3) * (P_B / 365.25) ** (-1 / 3)
OUT["rv_K_ms"] = {"1MJ": float(K(MJ)), "13MJ": float(K(13 * MJ)), "30MJ": float(K(30 * MJ)), "75MJ": float(K(0.075)),
                  "VLMS_matched": float(K(VL["infl1.6_ecc"]["matched_mass"][1]))}
json.dump(OUT, open(f"{PROJ}/results/nature_v3_317801367.json", "w"), indent=1, default=float)
print("TRIC rp density", OUT["tric_rp_density_per_RE_at_obs"], "| RV K", OUT["rv_K_ms"])
print("written")
