"""What is the transiting object, if it orbits the F star? Giant planet (GP) vs brown dwarf (BD) vs very-low-mass star (VLMS).

Monte Carlo over prior uncertainties. For each draw:
  posterior_c  ~  prior_c  x  L_radius,c  x  L_secondary,c  x  F_metal,c  x  F_outer,c
Priors (two families, reported separately and as an equal mixture):
  A  RV-classified Kepler giant candidates (Santerne et al. 2016): 45 GP, 3 BD, 1 VLMS, plus 1-5 VLMS hidden among their 48
     undiluted 'EB' systems ('a few binaries are stars with an EGP-like radius', their Sect. 3.3.2). Dirichlet draws.
  B  occurrence rates in the 10-17 d bin: GP from Santerne et al. (2016) or Fressin et al. (2013) (50/50);
     BD from Santerne et al. (2016) (0.29 +- 0.17 % within 400 d, flat in log P);
     VLMS (75 MJ - 0.2 Msun) from the Moe & Di Stefano (2017) short-period law as encoded in TRICERATOPS
     (f_logP;q>0.3, q^0.3 below q = 0.3, q^-0.5 above, 30 % twins), extended below q = 0.1 with the same q^0.3 slope, which matches
     the ~2-dex drop from 1 Msun to 31 MJ in the companion mass function of Grether & Lineweaver (2006).
Likelihoods:
  radius     GP: KDE of measured radii of giant planets (0.3-13 MJ) with Teq 900-1300 K around 5500-7500 K hosts (exoplanet.eu);
             BD: ATMO 2020 (Phillips et al. 2020) at the FLAME age, and an empirical KDE of 27 transiting BDs (larger value kept);
             VLMS: BHAC15 (Baraffe et al. 2015) radii at the FLAME age, mass function dN/dlogM ~ M^1.3.
  secondary  VLMS only (GP and BD occultations are << 100 ppm in the TESS band): combined TESS occultation scan, eccentricity
             marginalised with the TRICERATOPS binary law (P > 10 d); circular orbit as a sensitivity case.
Factors:
  metallicity  GP: 10^(beta ([Fe/H] - ref)), beta ~ U(1.2, 2.0) (Johnson et al. 2010; Fischer & Valenti 2005),
               [Fe/H] = calibrated GSP-Phot value, ref ~ N(0, 0.1) for the Kepler reference samples (assumption);
               BD, VLMS: close-binary fraction vs [Fe/H] (Moe, Kratter & Badenes 2019), linear interpolation.
  outer companion  with probability 1 - f_art the Gaia companion is real; then for GP the suppression S(a)/(1-F) of
               Moe & Kratter (2021): S = 0 at a <= 1 au, 0.15 at 10 au, 1 at >= 200 au (log-linear between anchors: our
               interpolation), F = 0.43 +- 0.07; for BD and VLMS a tertiary factor B ~ log-U(0.5, 2) (tertiary rates of close
               binaries, Rappaport et al. 2013; Borkovits et al. 2016, comparable to companion rates of single stars).
Output: results/nature_mc_317801367.json
"""
import json, glob, warnings
import numpy as np
import pandas as pd
from scipy.stats import norm, gaussian_kde

warnings.filterwarnings("ignore")
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
FRESH = "C:/Users/tugsat/AppData/Local/exo-hunt/fresh"
rng = np.random.default_rng(7)
ND = 40000                                   # prior draws
RJ, MJ = 71492.0 / 695700.0, 9.5459e-4      # Rsun per RJ (IAU 2015 equatorial, as used for Rp = 1.36 RJ), Msun per MJ
M_F, R_OBS, R_ERR = 1.29, 1.36, 0.08
K_B, B_B, P_B = 0.1074, 0.772, 11.6245054
OUT = {}

# ---------------------------------------------------------------- inputs from the other analyses
SC = json.load(open(f"{PROJ}/results/scenario_mc_317801367.json"))
FE = json.load(open(f"{PROJ}/results/feh_calib_317801367.json"))
FEH, FEH_SIG = FE["feh_calibrated_marcs"], 0.20
sec = json.load(open(f"{PROJ}/results/secondary_317801367.json"))
ph_s = np.array(sec["scan"]["phase"]); d_s = np.array(sec["scan"]["depth_ppm"]) / 1e6; s_s = np.array(sec["scan"]["sigma_ppm"]) / 1e6
d05, s05 = sec["combined_phase05"]["depth_ppm"] / 1e6, sec["combined_phase05"]["sigma_ppm"] / 1e6
csam = SC["companion"]["sample"]
a_comp = ((M_F + np.array(csam["M"])) * np.array(csam["P_yr"]) ** 2) ** (1 / 3)
jc = SC["artefact"]["joint_counts"]
OUT["inputs"] = dict(feh=FEH, feh_sig=FEH_SIG, comp_a_16_50_84=np.percentile(a_comp, [16, 50, 84]).tolist(), artefact_counts=jc,
                     secondary_phase05_ppm=[d05 * 1e6, s05 * 1e6])


# ---------------------------------------------------------------- stellar and substellar models
def bhac15(age):
    rows, cur = {}, None
    for l in open(f"{FRESH}/bhac15/BHAC15_iso.GAIA").read().splitlines():
        if "t (Gyr)" in l:
            cur = float(l.split("=")[1]); rows[cur] = []
        elif cur is not None and l.strip() and not l.lstrip().startswith("!"):
            rows[cur].append([float(x) for x in l.split()])
    ages = np.array(sorted(rows)); a = ages[np.argmin(np.abs(np.log(ages / age)))]
    A = np.array(rows[a]); return dict(M=A[:, 0], R=A[:, 4], RP=A[:, 24])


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


DIST_MOD = 5 * np.log10(725 / 10)
M_RP_F = SC["inputs"]["M_RP_F"]

# ---------------------------------------------------------------- likelihoods
eu = pd.read_csv(f"{FRESH}/eu/exoplanet_eu.csv", low_memory=False)
mp = eu["mass"].where(eu["mass"].notna(), eu["mass_sini"])
gp = eu[mp.between(0.3, 13) & eu.radius.notna() & eu.temp_calculated.between(900, 1300) & eu.star_teff.between(5500, 7500)]
grid = np.linspace(0.3, 2.6, 2301)
kde_gp = gaussian_kde(gp.radius.values, bw_method=0.25)
L_GP = float(np.trapz(kde_gp(grid) * norm.pdf(R_OBS, grid, R_ERR), grid))
frac_gp_ge = float((gp.radius >= 1.36).mean())
tbd_all = eu[eu["mass"].between(13, 80) & eu.radius.notna() & eu.orbital_period.between(0.3, 100) & eu.star_teff.between(4500, 7500)]
tbd = tbd_all[tbd_all.star_age > 1.0]                               # age-matched to the 1.8 +- 0.5 Gyr host (BDs contract with age)
kde_bd = gaussian_kde(tbd.radius.values, bw_method=0.35)
L_BD_emp = float(np.trapz(kde_bd(grid) * norm.pdf(R_OBS, grid, R_ERR), grid))
ages = np.clip(rng.normal(1.79, 0.52, 20000), 0.3, 6)
Mbd = 10 ** rng.uniform(np.log10(13 * MJ), np.log10(0.075), 20000)
Rbd = atmo_R(Mbd, ages) / RJ
L_BD_atmo = float(norm.pdf(R_OBS, Rbd, np.hypot(R_ERR, 0.04 * Rbd)).mean())
L_BD = max(L_BD_atmo, L_BD_emp)
# VLMS
Ms = 10 ** rng.uniform(np.log10(0.075), np.log10(0.2), 40000); ws = Ms ** 1.3; ws /= ws.mean()
ag = np.clip(rng.normal(1.79, 0.52, 40000), 0.3, 6)
iso_of = lambda key, M, a: np.where(a >= 1.4, np.interp(M, ISO[2.0]["M"], ISO[2.0][key]), np.interp(M, ISO[1.0]["M"], ISO[1.0][key]))
Rs = iso_of("R", Ms, ag) / RJ
Fc = 10 ** (-0.4 * (iso_of("RP", Ms, ag) - M_RP_F))
LR_rad = ws * norm.pdf(R_OBS, Rs, np.hypot(R_ERR, 0.04 * Rs))


def sec_lr(e_law):
    n = len(Ms)
    if e_law == "circular":
        ee = np.zeros(n)
    else:                                                           # TRICERATOPS binary law for P > 10 d, e < e_max
        ee = rng.power(0.6, n); emax = 1 - (P_B / 2.0) ** (-2 / 3); ee = np.where(ee > emax, rng.uniform(0, emax, n), ee)
    ww = rng.uniform(0, 2 * np.pi, n)
    phase = 0.5 + 2 / np.pi * ee * np.cos(ww)
    b_occ = B_B * (1 + ee * np.sin(ww)) / (1 - ee * np.sin(ww))
    vis = np.clip((1 + K_B - b_occ) / (2 * K_B), 0, 1)
    dexp = Fc / (1 + Fc) * vis
    inside = (phase >= ph_s[0]) & (phase <= ph_s[-1])
    dd = np.where(np.abs(phase - 0.5) < 1e-6, d05, np.interp(phase, ph_s, d_s)); ss = np.where(np.abs(phase - 0.5) < 1e-6, s05, np.interp(phase, ph_s, s_s))
    return np.where(inside, np.exp(-((dd - dexp) ** 2 - dd ** 2) / (2 * ss ** 2)), 1.0)


LR_sec = {k: sec_lr(k) for k in ("tric", "circular")}
L_VLMS = {k: float((LR_rad * LR_sec[k]).mean()) for k in LR_sec}
L_VLMS_radius_only = float(LR_rad.mean())
match = np.abs(Rs - R_OBS) < R_ERR
OUT["likelihoods"] = dict(L_GP=L_GP, frac_GP_radius_ge_1p36=frac_gp_ge, n_GP_ref=int(len(gp)), L_BD_atmo=L_BD_atmo, L_BD_emp=L_BD_emp, L_BD=L_BD,
                          n_BD_ref=int(len(tbd)), n_BD_all_ages=int(len(tbd_all)),
                          L_BD_emp_all_ages=float(np.trapz(gaussian_kde(tbd_all.radius.values, bw_method=0.35)(grid) * norm.pdf(R_OBS, grid, R_ERR), grid)),
                          bd_ref_list=tbd[["name", "mass", "radius", "star_age"]].to_dict("records"), L_VLMS_radius_only=L_VLMS_radius_only, L_VLMS=L_VLMS,
                          vlms_matched_mass=np.percentile(Ms[match], [16, 50, 84]).tolist(),
                          vlms_matched_occultation_ppm=float(np.median((Fc / (1 + Fc))[match]) * 1e6),
                          sec_lr_matched={k: float(LR_sec[k][match].mean()) for k in LR_sec})
print("LIKELIHOODS:", json.dumps(OUT["likelihoods"], indent=1))

# ---------------------------------------------------------------- priors
def priors_A(n):
    hidden = rng.integers(1, 6, n)
    d = np.array([rng.dirichlet([45, 3, 1 + h]) for h in hidden])
    return d                                                        # columns: GP, BD, VLMS


lm = np.log10(M_F)
F1 = 0.020 + 0.04 * lm + 0.07 * lm ** 2; F2 = 0.039 + 0.07 * lm + 0.01 * lm ** 2
x = np.linspace(1.0, np.log10(17), 200)
fq03_bin = np.trapz(F1 + (F2 - F1 - 0.018 * 0.7) * (x - 1), x)       # companions with q > 0.3 in 10-17 d (MDS17 eq. via TRICERATOPS)
A1 = 0.3 ** 0.3 / 0.3 ** -0.5
A2 = 1 + 0.3 / 0.7 * ((1 - 0.3 ** 0.5) / 0.5) / ((1 - 0.95 ** 0.5) / 0.5)
I_gt03 = A1 * (0.95 ** 0.5 - 0.3 ** 0.5) / 0.5 + A2 * A1 * (1 - 0.95 ** 0.5) / 0.5
qlo, qhi = 75 * MJ / M_F, 0.2 / M_F
I_vlms = (qhi ** 1.3 - qlo ** 1.3) / 1.3
R_VLMS = fq03_bin * I_vlms / I_gt03
R_BD = 0.0029 / np.log10(400) * (np.log10(17) - 1.0)
OUT["occurrence_inputs"] = dict(f_q03_10_17d=float(fq03_bin), vlms_q_fraction_rel_q03=float(I_vlms / I_gt03), R_VLMS=float(R_VLMS), R_BD=float(R_BD),
                                R_GP_santerne=0.00025, R_GP_fressin=0.0027)
print("OCCURRENCE:", OUT["occurrence_inputs"])


def priors_B(n):
    which = rng.random(n) < 0.5
    gp_ = np.where(which, 0.00025 * np.exp(rng.normal(0, 0.68, n)), 0.0027 * np.exp(rng.normal(0, 0.22, n)))
    bd_ = R_BD * np.exp(rng.normal(0, 0.59, n))
    vl_ = R_VLMS * np.exp(rng.normal(0, 0.70, n))
    return np.column_stack([gp_, bd_, vl_])


# ---------------------------------------------------------------- factors
def f_close(feh):
    return np.interp(feh, [-1.0, -0.2, 0.5], [0.40, 0.24, 0.10])


def metal(n):
    feh = rng.normal(FEH, FEH_SIG, n); ref = rng.normal(0.0, 0.10, n); beta = rng.uniform(1.2, 2.0, n)
    g = 10 ** (beta * (feh - ref)); b = f_close(feh) / f_close(ref)
    return np.column_stack([g, b, b])


def S_mk(a):
    a = np.asarray(a, float)
    return np.where(a <= 1, 0.0, np.where(a <= 10, 0.15 * np.log10(a), np.where(a <= 200, 0.15 + 0.85 * np.log10(a / 10) / np.log10(20), 1.0)))


F_ART = np.load(f"{FRESH}/f_art_mixture.npy")                     # equal mixture over four definitions of 'target-like'
OUT["inputs"]["f_art"] = dict(mean=float(F_ART.mean()), median=float(np.median(F_ART)), p16_84=np.percentile(F_ART, [16, 84]).tolist())


def outer(n):
    f_art = rng.choice(F_ART, n)
    real = rng.random(n) > f_art
    a = rng.choice(a_comp, n)
    Fsup = np.clip(rng.normal(0.43, 0.07, n), 0.2, 0.7)
    g = np.where(real, S_mk(a) / (1 - Fsup), 1.0)
    B = 10 ** rng.uniform(np.log10(0.5), np.log10(2.0), n)
    t = np.where(real, B, 1.0)
    return np.column_stack([g, t, t]), real


def run(prior_fn, L_vlms, use_metal, use_outer, n=ND):
    pr = prior_fn(n)
    L = np.array([L_GP, L_BD, L_vlms])
    w = pr * L[None, :]
    if use_metal:
        w = w * metal(n)
    if use_outer:
        fo, _ = outer(n); w = w * fo
    p = w / w.sum(1, keepdims=True)
    q = np.percentile(p, [16, 50, 84], axis=0)
    return {c: dict(median=float(q[1, j]), p16=float(q[0, j]), p84=float(q[2, j]), mean=float(p[:, j].mean())) for j, c in
            enumerate(["planet", "brown_dwarf", "vlms"])}, p


res, store = {}, {}
for pk, pf in (("A", priors_A), ("B", priors_B)):
    for lk in ("tric", "circular"):
        for mk, uo in (("base", (False, False)), ("metal", (True, False)), ("outer", (False, True)), ("full", (True, True))):
            key = f"{pk}_{lk}_{mk}"
            res[key], store[key] = run(pf, L_VLMS[lk], *uo)
# headline: equal mixture of the two prior families and the two eccentricity treatments, all factors included
mix = np.vstack([store["A_tric_full"], store["B_tric_full"], store["A_circular_full"], store["B_circular_full"]])
qm = np.percentile(mix, [5, 16, 50, 84, 95], axis=0)
res["headline_mixture"] = {c: dict(p5=float(qm[0, j]), p16=float(qm[1, j]), median=float(qm[2, j]), p84=float(qm[3, j]), p95=float(qm[4, j]),
                                   mean=float(mix[:, j].mean())) for j, c in enumerate(["planet", "brown_dwarf", "vlms"])}
for tag, keys in (("photometry_only_mixture", "base"), ("metal_only_mixture", "metal"), ("outer_only_mixture", "outer")):
    mb = np.vstack([store[f"{p_}_{e_}_{keys}"] for p_ in "AB" for e_ in ("tric", "circular")])
    qb = np.percentile(mb, [16, 50, 84], axis=0)
    res[tag] = {c: dict(p16=float(qb[0, j]), median=float(qb[1, j]), p84=float(qb[2, j]), mean=float(mb[:, j].mean())) for j, c in
                enumerate(["planet", "brown_dwarf", "vlms"])}
# probability that the object is a planet, as a function of a single future measurement: RV semi-amplitude classes
OUT["rv_semi_amplitude_kms"] = dict(planet_1MJ=0.0757, planet_13MJ=0.98, bd_30MJ=2.27, vlms_0p111Msun=8.25)
OUT["posterior"] = res
for k, v in res.items():
    print(f"{k:24s}", "  ".join(f"{c}: {d.get('mean', 0):.3f} [{d.get('p16', d.get('median', 0)):.3f}-{d.get('p84', d.get('median', 0)):.3f}]" for c, d in v.items()))

# ---------------------------------------------------------------- total probabilities including false positives
fv = SC["fpp_update"]["variants"]
for vk in ("calibrated_joint", "mds_q01_only"):
    p_on = 1 - fv[vk]["fpp_mean"]
    OUT[f"total_{vk}"] = dict(P_on_F_star=p_on, P_planet=p_on * res["headline_mixture"]["planet"]["mean"],
                              P_vlms=p_on * res["headline_mixture"]["vlms"]["mean"], P_bd=p_on * res["headline_mixture"]["brown_dwarf"]["mean"],
                              P_false_positive=1 - p_on)
    print(vk, OUT[f"total_{vk}"])
json.dump(OUT, open(f"{PROJ}/results/nature_mc_317801367.json", "w"), indent=1)
print("written")
