"""Scenario probabilities for TIC 317801367 b and the Gaia-detected companion (Monte Carlo).

Part 1  Outer companion (assuming b transits the F star). Companions drawn from a population prior
        (Moe & Di Stefano 2017 period and mass-ratio distributions as encoded in TRICERATOPS for M1 = 1.29 Msun; brown dwarfs
        at the Grether & Lineweaver 2006 frequency; white dwarfs as an explicit, adjustable assumption). Each companion is
        pushed through a Gaia-like astrometric simulation (20 visibility periods / 59 transits over the 34-month DR3 window,
        12 periods inside the 22-month DR2 window, scan angles following the star's measured k=2 scan anisotropy; 5-parameter
        fits for DR2 and DR3), giving the DR3 excess noise and the DR2->DR3 proper-motion change. Likelihood = observed AEN
        and dPM; also the light-travel-time effect on the 18 transit times and the Holman & Wiegert (1999) stability limit
        for b. Output: posterior over companion class, mass and period; the Gaia evidence Z_TP.
Part 2  Bound-companion false positives (TRICERATOPS SEB, STP): the same machinery applied to an eclipsing pair (SEB) or a
        planet-hosting companion star (STP) bound to the F star. Survival factor = the fraction of the TRICERATOPS prior
        (outer periods 10 d up to the 2.2" separation it assumes) consistent with transit timing (LTTE), Gaia (resolution at
        >1" for dG<6, Ziegler et al. 2018; excess noise and dPM), and dynamical stability. Updated FPP for each of the eight
        TRICERATOPS runs.
Part 3  Nature of the transiting object if it orbits the F star: giant planet vs brown dwarf vs very-low-mass star.
        Prior: the RV-classified sample of Santerne et al. (2016) (45 giant planets, 3 brown dwarfs, 1 very-low-mass star);
        alternative prior from period-binned occurrence rates. Likelihoods: radius (ATMO 2020 brown dwarfs, BHAC15 stars,
        empirical giant-planet radii at Teq 900-1300 K) at the FLAME age, and the secondary-eclipse scan (eccentric orbits
        marginalised).
Writes results/scenario_mc_317801367.json and paper/figures/fig8_scenarios.pdf/png
"""
import csv, glob, json, os, sys, warnings
import numpy as np
import astropy.units as u
from astropy.coordinates import get_body_barycentric
from astropy.time import Time
from scipy.stats import norm, gaussian_kde

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from triceratops.priors import sample_q_companion, sample_q

PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
FRESH = "C:/Users/tugsat/AppData/Local/exo-hunt/fresh"
rng = np.random.default_rng(20261130)
OUT = {}

# ============================================================================ inputs
G = json.load(open(f"{PROJ}/results/gaia_checks_317801367.json"))
s3, dr2 = G["dr3_star"], G["dr2"]
RA, DEC = np.radians(s3["ra"]), np.radians(s3["dec"])
PLX = 1.0 / 0.725                      # mas, zero-point corrected (d = 725 pc)
M_F, R_F = 1.29, 1.30
AEN_OBS = s3["astrometric_excess_noise"]
DPM_OBS = np.array(G["dr2_dr3_pm_test"]["dpm_mas_yr"])
SIG_DPM = np.sqrt((2 * np.array([dr2["pmra_error"], dr2["pmdec_error"]])) ** 2 +
                  np.array([s3["pmra_error"], s3["pmdec_error"]]) ** 2 + 0.10 ** 2 + 0.10 ** 2)   # DR2x2, DR3, 0.1 floor, 0.1 model
SIG_LNAEN = 0.25
DIST_MOD = 5 * np.log10(725 / 10)
M_G_F = s3["phot_g_mean_mag"] - DIST_MOD - 0.228                 # A_G (GSP-Phot)
M_RP_F = s3["phot_rp_mean_mag"] - DIST_MOD - 0.17                # A_RP ~ 0.75 A_G
P_B = 11.6245054; A_B = 0.1093
DEPTH = 0.01153
DEPTH_MIN = DEPTH - 3 * 0.00064                                  # 3-sigma lower bound on the undiluted depth
tt = list(csv.DictReader(open(f"{PROJ}/paper/data/transit_times.csv")))
E_TR = np.array([int(r["epoch"]) for r in tt]); TC = np.array([float(r["tc_bjd_tdb"]) for r in tt])
OC = np.array([float(r["oc_min_vs_18tr_ephemeris"]) for r in tt]) / 1440.0
SIG_TC = np.array([float(r["sigma_min_formal"]) for r in tt]) / 1440.0 * 1.73
# DR2 single-observation AL precision, scaled from DR3 via the formal proper-motion errors (sigma_pm ~ sigma_obs / (T sqrt N));
# DR3 weights include the excess noise, so sigma_eff3 = sqrt(sigma3^2 + AEN^2), sigma3 = AEN / sqrt(RUWE^2 - 1)
SIG3 = AEN_OBS / np.sqrt(s3["ruwe"] ** 2 - 1)
T2Y, T3Y = (Time("2016-05-23").jd - Time("2014-07-25").jd) / 365.25, (Time("2017-05-28").jd - Time("2014-07-25").jd) / 365.25
pm2 = np.hypot(dr2["pmra_error"], dr2["pmdec_error"]); pm3 = np.hypot(s3["pmra_error"], s3["pmdec_error"])
N2, N3 = dr2["astrometric_n_good_obs_al"], s3["astrometric_n_good_obs_al"]
SIG2 = np.hypot(SIG3, AEN_OBS) * (pm2 / pm3) * (T2Y / T3Y) * np.sqrt(N2 / N3)
RUWE2_OBS, RUWE_SCAT = dr2["ruwe"], 0.10
# detection windows (factor 1.5 around the observed values) used for every cross-scenario comparison
WA = (AEN_OBS / 1.5, AEN_OBS * 1.5); WP = (np.hypot(*DPM_OBS) / 1.5, np.hypot(*DPM_OBS) * 1.5)
ctl = list(csv.DictReader(open(f"{FRESH}/gaia_control_stars.csv")))
c_aen = np.array([float(r["aen"]) for r in ctl]); c_dpm = np.array([float(r["dpm"]) for r in ctl]); c_dup = np.array([r["dup"] == "1" for r in ctl])
c_inA = (c_aen >= WA[0]) & (c_aen <= WA[1]); c_inP = (c_dpm >= WP[0]) & (c_dpm <= WP[1])
OUT["inputs"] = dict(AEN_obs=AEN_OBS, dPM_obs=DPM_OBS.tolist(), sig_dPM=SIG_DPM.tolist(), sig_lnAEN=SIG_LNAEN, M_G_F=M_G_F, M_RP_F=M_RP_F,
                     plx_mas=PLX, n_transits=len(TC), sigma_AL_dr3=SIG3, sigma_AL_dr2=SIG2, ruwe_dr2=RUWE2_OBS, window_AEN=WA, window_dPM=WP)
print("sigma_AL DR3 %.3f mas, DR2 %.3f mas; windows AEN %s dPM %s" % (SIG3, SIG2, WA, WP))

# ============================================================================ stellar / substellar models
def bhac15(age_gyr):
    L = open(f"{FRESH}/bhac15/BHAC15_iso.GAIA").read().splitlines()
    rows, cur = {}, None
    for l in L:
        if "t (Gyr)" in l:
            cur = float(l.split("=")[1]); rows[cur] = []
        elif cur is not None and l.strip() and not l.lstrip().startswith("!"):
            rows[cur].append([float(x) for x in l.split()])
    ages = np.array(sorted(rows)); a = ages[np.argmin(np.abs(np.log(ages / age_gyr)))]
    A = np.array(rows[a])
    return a, dict(M=A[:, 0], Teff=A[:, 1], R=A[:, 4], G=A[:, 22], RP=A[:, 24])


AGE_ISO, ISO = bhac15(2.0)
_, ISO1 = bhac15(1.0)


def iso_interp(key, M, iso=ISO):
    return np.interp(M, iso["M"], iso[key])


atmo = []
for f in glob.glob(f"{FRESH}/atmo2020/evo/*_ATMO_CEQ_vega.txt"):
    d = np.loadtxt(f, comments="#")
    if d.ndim == 2 and d[0, 0] >= 0.008:
        atmo.append((d[0, 0], d[:, 1], d[:, 4], d[:, 2]))
atmo.sort(key=lambda x: x[0])
ATMO_M = np.array([a[0] for a in atmo])


def atmo_R(M, age):
    """Radius [Rsun] of a brown dwarf of mass M [Msun] at age [Gyr] (ATMO 2020 CEQ), bilinear in (log age, mass)."""
    Rm = np.array([np.interp(np.log10(age), np.log10(a[1]), a[2]) for a in atmo])   # (nmass, nsample)
    out = np.empty_like(M)
    for j in range(len(M)):
        out[j] = np.interp(M[j], ATMO_M, Rm[:, j])
    return out


RJ = 71492.0 / 695700.0   # Rsun per Jupiter radius: IAU 2015 nominal equatorial 71 492 km / nominal solar 695 700 km
                          # (v2 used 0.10045 = Jupiter's MEAN radius, inconsistent with Rp = 1.36 RJ_eq in the paper)
MJ = 9.5459e-4        # Msun per Jupiter mass

# ============================================================================ priors (Moe & Di Stefano 2017 via TRICERATOPS)
lm = np.log10(M_F)
F1 = 0.020 + 0.04 * lm + 0.07 * lm ** 2; F2 = 0.039 + 0.07 * lm + 0.01 * lm ** 2; F3 = 0.078 - 0.05 * lm + 0.04 * lm ** 2
AL, DL = 0.018, 0.7


def f_logP(x):
    """Companions (q>0.1) per primary per dex of P[d]: derivative of TRICERATOPS lnprior_bound_* integrand."""
    x = np.asarray(x, float); f = np.zeros_like(x)
    m = (x >= 1) & (x < 2); f[m] = F1 + (F2 - F1 - AL * DL) * (x[m] - 1)
    m = (x >= 2) & (x < 3.4); f[m] = F2 + AL * (x[m] - 2.7)
    m = (x >= 3.4) & (x < 5.5); f[m] = AL * DL + F2 + (F3 - F2 - AL * DL) * (0.476190 * x[m] - 0.952381)
    m = (x >= 5.5) & (x < 8); f[m] = F3 * 5.20698 * np.exp(-0.3 * x[m])
    return f


qs = sample_q_companion(rng.random(2_000_000), M_F)
lq_edges = np.linspace(-1, 0, 201)
h, _ = np.histogram(np.log10(qs), bins=lq_edges, density=True)
lq_c = 0.5 * (lq_edges[1:] + lq_edges[:-1])


def p_logq_star(lq):
    """density per dex of q (q>=0.1, normalised to 1) with a q^0.3 continuation below q=0.1 (dN/dlogq ~ q^1.3)."""
    lq = np.asarray(lq, float)
    out = np.interp(lq, lq_c, h, left=np.nan, right=h[-1])
    lo = lq < lq_c[0]
    out[lo] = h[0] * (10 ** (lq[lo] - lq_c[0])) ** 1.3
    return out


F_BD_P5 = 0.005; DLOGP_GL = np.log10(5 * 365.25); DLOGM_BD = np.log10(80 / 13)
M_BD_HI = 80 * MJ
F_WD = 0.05

# ============================================================================ Gaia-like astrometric simulator
J2016 = 2457389.0
T3 = (Time("2014-07-25").jd, Time("2017-05-28").jd); T2END = Time("2016-05-23").jd
S2, MU2 = s3["scan_direction_strength_k2"], np.radians(s3["scan_direction_mean_k2"])


def realisation(seed):
    r = np.random.default_rng(seed)
    while True:
        tg = np.sort(r.uniform(*T3, 20))
        if np.all(np.diff(tg) > 4) and 11 <= (tg < T2END).sum() <= 13:
            break
    n = 1 + r.multinomial(59 - 20, np.ones(20) / 20)
    t, psi = [], []
    for g in range(20):
        while True:
            a = r.uniform(0, np.pi)
            if r.uniform() < (1 + 2 * S2 * np.cos(2 * (a - MU2))) / (1 + 2 * S2):
                break
        for _ in range(n[g]):
            t.append(tg[g] + r.uniform(0, 1.5)); psi.append(a + r.normal(0, np.radians(5)))
    t, psi = np.array(t), np.array(psi)
    X, Y, Z = get_body_barycentric("earth", Time(t, format="jd")).xyz.to(u.au).value
    pa = X * np.sin(RA) - Y * np.cos(RA)
    pd = X * np.cos(RA) * np.sin(DEC) + Y * np.sin(RA) * np.sin(DEC) - Z * np.cos(DEC)
    tau = (t - J2016) / 365.25
    A = np.column_stack([np.sin(psi), np.cos(psi), np.sin(psi) * tau, np.cos(psi) * tau, pa * np.sin(psi) + pd * np.cos(psi)])
    m2 = t < T2END
    return dict(t=t, psi=psi, A=A, H=np.linalg.pinv(A), A2=A[m2], H2=np.linalg.pinv(A[m2]), m2=m2)


REALS = [realisation(1000 + k) for k in range(6)]
OUT["gaia_sim"] = dict(n_real=len(REALS), n_dr2_epochs=[int(R["m2"].sum()) for R in REALS], scan_k2=[S2, float(np.degrees(MU2))])


def kepler(Mn, e):
    E = Mn + e * np.sin(Mn)
    for _ in range(15):
        E = E - (E - e * np.sin(E) - Mn) / (1 - e * np.cos(E))
    return E


def orbit_xyz(t, P_yr, e, w, Om, inc, ph0, a_rel_mas):
    """Relative orbit on the sky (dRA*, dDec) in mas and its line-of-sight coordinate factor (unitless r/a * sin(nu+w) * sin i)."""
    Mn = 2 * np.pi * (((t[:, None] - J2016) / 365.25) / P_yr[None, :] + ph0[None, :])
    E = kepler(np.mod(Mn, 2 * np.pi), e[None, :])
    X = np.cos(E) - e[None, :]; Y = np.sqrt(1 - e[None, :] ** 2) * np.sin(E)
    cw, sw, cO, sO, ci = np.cos(w), np.sin(w), np.cos(Om), np.sin(Om), np.cos(inc)
    A_ = a_rel_mas * (cw * cO - sw * sO * ci); B_ = a_rel_mas * (cw * sO + sw * cO * ci)
    F_ = a_rel_mas * (-sw * cO - cw * sO * ci); G_ = a_rel_mas * (-sw * sO + cw * cO * ci)
    dra = B_[None, :] * X + G_[None, :] * Y
    ddec = A_[None, :] * X + F_[None, :] * Y
    nu = 2 * np.arctan2(np.sqrt(1 + e[None, :]) * np.sin(E / 2), np.sqrt(1 - e[None, :]) * np.cos(E / 2))
    zf = (1 - e[None, :] * np.cos(E)) * np.sin(nu + w[None, :]) * np.sin(inc[None, :])
    return dra, ddec, zf


def dr2_factor(r2):
    """DR2 looked single (RUWE 1.04): one-sided Gaussian penalty on the predicted DR2 RUWE = sqrt(1 + r2^2/sigma2^2)."""
    u_ = np.sqrt(1 + (r2 / SIG2) ** 2)
    return np.where(u_ <= RUWE2_OBS, 1.0, np.exp(-0.5 * ((u_ - RUWE2_OBS) / RUWE_SCAT) ** 2))


def gaia_like(P_yr, e, w, Om, inc, ph0, alpha):
    """Mean over scanning realisations of
       L  : density likelihood of (AEN_obs, dPM_obs) x DR2-RUWE factor  (used inside one scenario family: companion posterior)
       PD : probability of the categorical outcome D = {AEN in WA, |dPM| in WP, DR2 RUWE normal}  (used across scenarios)
       PA : probability of AEN >= AEN_obs; PAP : probability of AEN >= AEN_obs and |dPM| >= dPM_obs  (calibration)
       plus mean AEN and |dPM|."""
    k = len(P_yr)
    L, PD, PA, PAP, PWA, PWAP, aen_m, dpm_m = (np.zeros(k) for _ in range(8))
    for R in REALS:
        dra, ddec, _ = orbit_xyz(R["t"], P_yr, e, w, Om, inc, ph0, alpha)
        W = dra * np.sin(R["psi"])[:, None] + ddec * np.cos(R["psi"])[:, None]
        c3 = R["H"] @ W; res = W - R["A"] @ c3
        aen = np.sqrt(np.sum(res ** 2, 0) / (len(R["t"]) - 5))
        c2 = R["H2"] @ W[R["m2"]]; res2 = W[R["m2"]] - R["A2"] @ c2
        r2 = np.sqrt(np.sum(res2 ** 2, 0) / (R["m2"].sum() - 5))
        dpm = (c3[2:4] - c2[2:4]).T; adpm = np.hypot(*dpm.T)
        f2 = dr2_factor(r2)
        l_a = norm.pdf(np.log(np.maximum(aen, 1e-6)), np.log(AEN_OBS), SIG_LNAEN)
        l_d = norm.pdf(DPM_OBS[0], dpm[:, 0], SIG_DPM[0]) * norm.pdf(DPM_OBS[1], dpm[:, 1], SIG_DPM[1])
        inA = (aen >= WA[0]) & (aen <= WA[1]); inP = (adpm >= WP[0]) & (adpm <= WP[1])
        nr = len(REALS)
        L += l_a * l_d * f2 / nr; PD += inA * inP * f2 / nr
        PA += (aen >= AEN_OBS) / nr; PAP += ((aen >= AEN_OBS) & (adpm >= np.hypot(*DPM_OBS))) / nr
        PWA += inA / nr; PWAP += (inA & inP) / nr
        aen_m += aen / nr; dpm_m += adpm / nr
    return L, PD, PA, PAP, PWA, PWAP, aen_m, dpm_m


def ltte_like(P_yr, e, w, Om, inc, ph0, a_rel_au, frac):
    """exp(-dchi2/2) of the 18 transit times for a light-travel-time delay = frac * z_rel / c, ephemeris refitted."""
    _, _, zf = orbit_xyz(TC, P_yr, e, w, Om, inc, ph0, np.ones_like(P_yr))
    delay = frac[None, :] * a_rel_au[None, :] * zf * 499.004784 / 86400.0
    Wd = OC[:, None] - delay
    A = np.column_stack([np.ones_like(E_TR), E_TR]) / SIG_TC[:, None]
    Hh = np.linalg.pinv(A)
    def chi2(Y):
        Yw = Y / SIG_TC[:, None]; c = Hh @ Yw; return np.sum((Yw - A @ c) ** 2, 0)
    c0 = chi2(OC[:, None])[0]
    return np.exp(-0.5 * np.clip(chi2(Wd) - c0, 0, 700))


def hw_s(mu, e):
    return 0.464 - 0.380 * mu - 0.631 * e + 0.586 * mu * e + 0.150 * e ** 2 - 0.198 * mu * e ** 2


def hw_p(mu, e):
    return 1.60 + 5.10 * e - 2.22 * e ** 2 + 4.12 * mu - 4.27 * e * mu - 5.09 * mu ** 2 + 4.61 * e ** 2 * mu ** 2


def angles(n):
    return (rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n), np.arccos(rng.uniform(-1, 1, n)), rng.uniform(0, 1, n))


def run_chunks(fn, n, chunk=40000):
    outs = [fn(slice(i, min(i + chunk, n))) for i in range(0, n, chunk)]
    return [np.concatenate([o[k] for o in outs]) for k in range(len(outs[0]))]


if os.environ.get("SMC_TEST"):
    # unit tests of the simulator against analytic expectations
    one = lambda v: np.array([v], float)
    for P_, a_, lab in ((0.15, 0.2, "P=0.15yr circular face-on, alpha=0.2 mas (expect AEN ~ 0.2/sqrt2 = 0.141)"),
                        (0.15, 0.0, "zero orbit (expect 0)"),
                        (1.0, 0.2, "P=1yr (parallax-like, partly absorbed)"),
                        (20.0, 2.0, "P=20yr alpha=2 mas (mostly absorbed into PM)")):
        aens, dpms = [], []
        for R in REALS:
            dra, ddec, _ = orbit_xyz(R["t"], one(P_), one(0.0), one(0.0), one(0.0), one(0.0), one(0.1), one(a_))
            W = dra * np.sin(R["psi"])[:, None] + ddec * np.cos(R["psi"])[:, None]
            c3 = R["H"] @ W; res = W - R["A"] @ c3; aens.append(float(np.sqrt(np.sum(res ** 2) / (len(R["t"]) - 5))))
            c2 = R["H2"] @ W[R["m2"]]; dpms.append(float(np.hypot(*(c3[2:4, 0] - c2[2:4, 0]))))
        print(f"{lab}: AEN {np.mean(aens):.4f} (realisation spread {np.std(aens):.4f}); |dPM| {np.mean(dpms):.3f} mas/yr")
    lt0 = ltte_like(one(3.0), one(0.0), one(0.0), one(0.0), one(np.pi / 2), one(0.0), one(1e-9), one(1.0))
    a30 = 30 * 60 / 499.004784                                    # AU giving a 30-min light-travel amplitude
    lt30 = ltte_like(one(3.0), one(0.0), one(0.0), one(0.0), one(np.pi / 2), one(0.0), one(a30), one(1.0))
    print("LTTE likelihood, zero delay:", lt0, " 30-min amplitude, P=3 yr, edge-on:", lt30)
    print("HW99 S-type a_c/a_b for mu=0.1,e=0:", hw_s(0.1, 0.0), " (paper: 0.464-0.038=0.426)")
    print("f_logP at logP=1,2,2.7,3.4,5.5:", f_logP(np.array([1, 2, 2.7, 3.4, 5.49, 5.5])), " F1,F2,F3:", F1, F2, F3)
    print("BHAC15 2 Gyr: R(0.12 Msun) = %.4f Rsun = %.3f RJ; M_RP(0.12) = %.2f; F star M_RP = %.2f" %
          (iso_interp("R", np.array([0.12]))[0], iso_interp("R", np.array([0.12]))[0] / RJ, iso_interp("RP", np.array([0.12]))[0], M_RP_F))
    print("ATMO R(30 MJ, 1.8 Gyr) = %.3f RJ ; R(70 MJ, 1.8 Gyr) = %.3f RJ ; R(30 MJ, 0.1 Gyr) = %.3f RJ" %
          (atmo_R(np.array([30 * MJ]), np.array([1.8]))[0] / RJ, atmo_R(np.array([70 * MJ]), np.array([1.8]))[0] / RJ,
           atmo_R(np.array([30 * MJ]), np.array([0.1]))[0] / RJ))
    sys.exit(0)

# ============================================================================ PART 1: outer companion (b on the F star)
def companion_population(n_ms, n_wd, f_wd=F_WD, f_bd=F_BD_P5):
    lpmin, lpmax = 1.0, 5.5
    lP = rng.uniform(lpmin, lpmax, n_ms); lM = rng.uniform(np.log10(0.0124), np.log10(M_F), n_ms)
    M = 10 ** lM
    dens = np.where(M >= M_BD_HI, f_logP(lP) * p_logq_star(lM - np.log10(M_F)), f_bd / DLOGP_GL / DLOGM_BD)
    wpri = dens * (lpmax - lpmin) * (np.log10(M_F) - np.log10(0.0124))
    lPw = rng.uniform(lpmin, lpmax, n_wd); Mw = np.clip(rng.normal(0.62, 0.05, n_wd), 0.45, 0.85)
    wpw = f_wd * f_logP(lPw) * (lpmax - lpmin)
    lum = np.r_[np.ones(n_ms, bool), np.zeros(n_wd, bool)]
    return np.r_[lP, lPw], np.r_[M, Mw], np.r_[wpri, wpw], lum


N_MS, N_WD = 240000, 40000
lP, Mc, wpri, lum = companion_population(N_MS, N_WD)
n = len(lP)
Pyr = 10 ** lP / 365.25
e = rng.uniform(0, 0.8, n)
w, Om, inc, ph0 = angles(n)
Mtot = M_F + Mc
a_rel = (Mtot * Pyr ** 2) ** (1 / 3)
fG = np.where(lum & (Mc >= 0.075), 10 ** (-0.4 * (iso_interp("G", Mc) - M_G_F)), 0.0)
beta = fG / (1 + fG)
alpha = a_rel * PLX * np.abs(Mc / Mtot - beta)
stab = A_B < a_rel * hw_s(Mc / Mtot, e)


def comp_chunk(s):
    Lg, PD, PA, PAP, PWA, PWAP, aen, dpm = gaia_like(Pyr[s], e[s], w[s], Om[s], inc[s], ph0[s], alpha[s])
    Lt = ltte_like(Pyr[s], e[s], w[s], Om[s], inc[s], ph0[s], a_rel[s], Mc[s] / Mtot[s])
    sep = outer_sep_mas(Pyr[s], e[s], w[s], Om[s], inc[s], ph0[s], a_rel[s])
    return Lg, PD, PA, PAP, PWA, PWAP, Lt, aen, dpm, sep


SEP_RES_MAS, DG_RES = 1000.0, 6.0          # Gaia DR2/DR3 resolve companions beyond ~1" for dG < ~6 (Ziegler et al. 2018)


def outer_sep_mas(P_yr, e, w, Om, inc, ph0, a_rel_au):
    dra, ddec, _ = orbit_xyz(np.array([J2016]), P_yr, e, w, Om, inc, ph0, a_rel_au * PLX)
    return np.hypot(dra[0], ddec[0])


Lg, PDc, PAc, PAPc, PWAc, PWAPc, Lt, aen_c, dpm_c, sep_c = run_chunks(comp_chunk, n)
dG_c = np.where(fG > 0, -2.5 * np.log10(np.maximum(fG, 1e-30)), 99.0)
unres = ~((sep_c > SEP_RES_MAS) & (dG_c < DG_RES))
# ---- calibration against the 2032 look-alike control stars (no transit-timing or stability terms: generic stars) ----
f_comp_total = float(wpri.mean())                 # companions per star in the simulated range (MS + BD + WD)
cal = dict(f_comp_total=f_comp_total,
           sim_P_AEN_ge_obs=float((wpri * PAc * unres).mean()), ctl_P_AEN_ge_obs=float((c_aen >= AEN_OBS).mean()),
           sim_P_AEN_in_window=float((wpri * PWAc * unres).mean()), ctl_P_AEN_in_window=float(c_inA.mean()),
           sim_P_dPM_given_AEN_ge=float((wpri * PAPc * unres).sum() / (wpri * PAc * unres).sum()),
           ctl_P_dPM_given_AEN_ge=float(((c_aen >= AEN_OBS) & (c_dpm >= np.hypot(*DPM_OBS))).sum() / (c_aen >= AEN_OBS).sum()),
           sim_P_joint_window=float((wpri * PWAPc * unres).mean()), ctl_P_joint_window=float((c_inA & c_inP).mean()),
           ctl_P_joint_window_dupT=float((c_inA & c_inP)[c_dup].mean()), ctl_P_joint_window_dupF=float((c_inA & c_inP)[~c_dup].mean()),
           ctl_n=int(len(c_aen)), ctl_n_dup=int(c_dup.sum()))
print("CALIBRATION:", json.dumps(cal, indent=1))
OUT["calibration"] = cal
# ---- artefact term: excess produced by the duplicate-source processing itself (dup=T minus dup=F rates), bootstrap ----
bs = []
for _ in range(4000):
    iT = rng.choice(np.where(c_dup)[0], c_dup.sum()); iF = rng.choice(np.where(~c_dup)[0], (~c_dup).sum())
    rA = max(0.0, c_inA[iT].mean() - c_inA[iF].mean())
    nrm = (c_aen[iT] < 0.05)                                           # stars with no excess: dPM behaviour of clean sources
    q_lo = (c_inP[iT][nrm].sum() + 0.5) / (nrm.sum() + 1)              # artefacts behave like clean sources (Jeffreys)
    q_hi = (c_inP[iT][c_inA[iT]].sum() + 0.5) / (c_inA[iT].sum() + 1)  # artefacts behave like excess sources (upper bound)
    bs.append((rA, q_lo, q_hi))
bs = np.array(bs)
E_ART_lo, E_ART_hi = bs[:, 0] * bs[:, 1], bs[:, 0] * bs[:, 2]
post = wpri * Lg * Lt * stab * unres
Z_TP = post.sum() / n
E_TP_comp = float((wpri * PDc * Lt * stab * unres).mean())            # categorical evidence, companions
E_TP_emp = cal["ctl_P_joint_window_dupT"]
P_ART = dict(lo_median=float(np.median(E_ART_lo / (E_ART_lo + E_TP_comp))), lo_p84=float(np.percentile(E_ART_lo / (E_ART_lo + E_TP_comp), 84)),
             hi_median=float(np.median(E_ART_hi / (E_ART_hi + E_TP_comp))), hi_p84=float(np.percentile(E_ART_hi / (E_ART_hi + E_TP_comp), 84)),
             rate_excess_from_dup_median=float(np.median(bs[:, 0])), rate_excess_from_dup_p84=float(np.percentile(bs[:, 0], 84)),
             q_lo=float(np.median(bs[:, 1])), q_hi=float(np.median(bs[:, 2])), E_TP_comp=E_TP_comp, E_TP_empirical=E_TP_emp)
# empirical artefact fraction from the joint window (Jeffreys/Beta posteriors on the dup=T and dup=F rates)
kT, nT = int((c_inA & c_inP)[c_dup].sum()), int(c_dup.sum()); kF, nF = int((c_inA & c_inP)[~c_dup].sum()), int((~c_dup).sum())
rT = rng.beta(kT + 0.5, nT - kT + 0.5, 200000); rF = rng.beta(kF + 0.5, nF - kF + 0.5, 200000)
fart = np.clip(1 - rF / rT, 0, 1)
P_ART.update(joint_counts=dict(dupT=[kT, nT], dupF=[kF, nF]), f_art_median=float(np.median(fart)), f_art_mean=float(fart.mean()),
             f_art_p16_84=np.percentile(fart, [16, 84]).tolist(), f_art_p95=float(np.percentile(fart, 95)), P_f_art_zero=float((fart == 0).mean()))
# empirical normalisation of the simulated companion population (shape validated by the conditional dPM fraction)
K_CAL = cal["ctl_P_joint_window"] / cal["sim_P_joint_window"]
K_CAL_AEN = cal["ctl_P_AEN_in_window"] / cal["sim_P_AEN_in_window"]
P_ART.update(K_CAL_joint=K_CAL, K_CAL_aen=K_CAL_AEN, K_MDS_q01=1.43)
OUT["artefact"] = P_ART
print("ARTEFACT:", json.dumps(P_ART, indent=1))
cls = np.select([~lum, Mc < M_BD_HI, Mc < 0.2, Mc < 0.6], ["WD", "BD", "VLMS", "M"], "FGK")
P1 = {c: float(post[cls == c].sum() / post.sum()) for c in ["BD", "VLMS", "M", "FGK", "WD"]}


def wq(x, wts, qs_=(0.16, 0.5, 0.84)):
    o = np.argsort(x); c = np.cumsum(wts[o]) / wts.sum()
    return [float(np.interp(q, c, x[o])) for q in qs_]


neff = post.sum() ** 2 / (post ** 2).sum()
OUT["companion"] = dict(class_prob=P1, Z_TP=float(Z_TP), n_eff=float(neff),
                        mass_Msun_16_50_84=wq(Mc, post), mass_MJ_16_50_84=[m / MJ for m in wq(Mc, post)],
                        period_yr_16_50_84=wq(Pyr, post), a_au_16_50_84=wq(a_rel, post),
                        frac_P_lt_1yr=float(post[Pyr < 1].sum() / post.sum()), frac_P_gt_10yr=float(post[Pyr > 10].sum() / post.sum()),
                        frac_excluded_by_stability_prior=float(1 - (wpri * stab).sum() / wpri.sum()))
print("PART 1 companion:", json.dumps(OUT["companion"], indent=1))
# sensitivity of the class probabilities to the BD and WD prior frequencies
sens = {}
for fbd in (0.002, 0.005, 0.01):
    for fwd in (0.0, 0.05, 0.15):
        wp = np.where(~lum, wpri * fwd / F_WD, np.where(Mc < M_BD_HI, wpri * fbd / F_BD_P5, wpri))
        pp = wp * Lg * Lt * stab * unres
        sens[f"fBD={fbd},fWD={fwd}"] = {c: round(float(pp[cls == c].sum() / pp.sum()), 4) for c in ["BD", "VLMS", "M", "FGK", "WD"]}
OUT["companion"]["sensitivity"] = sens
print("sensitivity:", json.dumps(sens, indent=0))
# keep a thinned posterior sample for the figure
keep = rng.choice(n, size=4000, p=post / post.sum())
OUT["companion"]["sample"] = dict(M=Mc[keep].tolist(), P_yr=Pyr[keep].tolist(), cls=cls[keep].tolist())

# ============================================================================ PART 2: bound-companion false positives
LP_MAX_TRIC = np.log10(np.sqrt((2.2 * 725) ** 3 / 2.2) * 365.25)   # outer period at 2.2" for ~2.2 Msun
E_ART = float(np.median(E_ART_hi))
E_TP_VARIANTS = {"calibrated_joint": E_TP_comp * K_CAL + E_ART, "calibrated_aen": E_TP_comp * K_CAL_AEN + E_ART,
                 "mds_q01_only": E_TP_comp * 1.43 + E_ART, "uncalibrated": E_TP_comp + E_ART}
E_TP_TOT = E_TP_VARIANTS["calibrated_joint"]                         # evidence for D under TP (companions + artefacts, upper)


def seb_population(n):
    lP = rng.uniform(1.0, LP_MAX_TRIC, n); wp = f_logP(lP) * (LP_MAX_TRIC - 1.0)
    M1 = sample_q_companion(rng.random(n), M_F) * M_F
    M2 = np.array([sample_q(np.array([x]), m)[0] for x, m in zip(rng.random(n), M1)]) * M1
    return lP, wp, M1, M2


def seb_terms(n):
    lP, wp, M1, M2 = seb_population(n)
    R1, R2 = iso_interp("R", M1), iso_interp("R", M2)
    F1, F2 = 10 ** (-0.4 * (iso_interp("RP", M1) - M_RP_F)), 10 ** (-0.4 * (iso_interp("RP", M2) - M_RP_F))
    big = R1 >= R2
    Rl, Rs, Fl, Fs = np.where(big, R1, R2), np.where(big, R2, R1), np.where(big, F1, F2), np.where(big, F2, F1)
    maxdepth = np.maximum(Fs, (Rs / Rl) ** 2 * Fl) / (1 + F1 + F2)
    feas = maxdepth >= DEPTH_MIN
    Mp = M1 + M2; Pyr_ = 10 ** lP / 365.25; e_ = rng.uniform(0, 0.8, n); w_, Om_, inc_, ph_ = angles(n)
    a_rel_ = ((M_F + Mp) * Pyr_ ** 2) ** (1 / 3)
    gG = 10 ** (-0.4 * (iso_interp("G", M1) - M_G_F)) + 10 ** (-0.4 * (iso_interp("G", M2) - M_G_F))
    beta_ = gG / (1 + gG); alpha_ = a_rel_ * PLX * np.abs(Mp / (M_F + Mp) - beta_)
    a_in = (Mp * (P_B / 365.25) ** 2) ** (1 / 3)
    stab_ = a_rel_ * (1 - e_) > hw_p(np.minimum(M1, M2) / Mp, 0.0) * a_in
    dG = -2.5 * np.log10(gG)
    return lP, wp, feas, Pyr_, e_, w_, Om_, inc_, ph_, a_rel_, alpha_, stab_, dG, M_F / (M_F + Mp)


def stp_terms(n):
    lP = rng.uniform(1.0, LP_MAX_TRIC, n); wp = f_logP(lP) * (LP_MAX_TRIC - 1.0)
    Mc_ = sample_q_companion(rng.random(n), M_F) * M_F
    Rc, Fc = iso_interp("R", Mc_), 10 ** (-0.4 * (iso_interp("RP", Mc_) - M_RP_F))
    kmax = np.minimum(1.0, 20 * 0.009168 / Rc)                    # 20 Earth radii = TRICERATOPS planet-radius cap
    feas = kmax ** 2 * Fc / (1 + Fc) >= DEPTH_MIN
    Pyr_ = 10 ** lP / 365.25; e_ = rng.uniform(0, 0.8, n); w_, Om_, inc_, ph_ = angles(n)
    a_rel_ = ((M_F + Mc_) * Pyr_ ** 2) ** (1 / 3)
    gG = 10 ** (-0.4 * (iso_interp("G", Mc_) - M_G_F)); beta_ = gG / (1 + gG)
    alpha_ = a_rel_ * PLX * np.abs(Mc_ / (M_F + Mc_) - beta_)
    a_pl = (Mc_ * (P_B / 365.25) ** 2) ** (1 / 3)
    stab_ = a_pl < a_rel_ * hw_s(M_F / (M_F + Mc_), e_)
    dG = -2.5 * np.log10(gG)
    return lP, wp, feas, Pyr_, e_, w_, Om_, inc_, ph_, a_rel_, alpha_, stab_, dG, M_F / (M_F + Mc_)


def survival(terms, label):
    """Evidence ratio E_X / E_TP for the categorical Gaia outcome D, times the timing, stability and resolution terms.
    E_X is averaged over the TRICERATOPS-like conditional prior of scenario X restricted to depth-feasible configurations."""
    lP, wp, feas, Pyr_, e_, w_, Om_, inc_, ph_, a_rel_, alpha_, stab_, dG, frac = terms
    idx = np.where(feas)[0]
    if len(idx) == 0:
        print(f"PART 2 {label}: no depth-feasible configuration in {len(lP)} draws -> factor 0")
        return 0.0, dict(n_feasible=0, n_drawn=int(len(lP)), factor=0.0, note="no configuration reaches the 3-sigma lower depth")
    def ch(s):
        i = idx[s]
        Lg_, PD_, PA_, PAP_, PWA_, PWAP_, aen, dpm = gaia_like(Pyr_[i], e_[i], w_[i], Om_[i], inc_[i], ph_[i], alpha_[i])
        Lt_ = ltte_like(Pyr_[i], e_[i], w_[i], Om_[i], inc_[i], ph_[i], a_rel_[i], frac[i])
        sep = outer_sep_mas(Pyr_[i], e_[i], w_[i], Om_[i], inc_[i], ph_[i], a_rel_[i])
        return PD_, Lt_, aen, dpm, sep
    PD_, Lt_, aen, dpm, sep = run_chunks(ch, len(idx))
    res_ok = ~((sep > SEP_RES_MAS) & (dG[idx] < DG_RES))
    W0 = wp[idx]; S = W0.sum()
    nogaia = W0 * stab_[idx] * res_ok * Lt_
    E_X = float((nogaia * PD_).sum() / S)
    fac = E_X / E_TP_TOT
    lp = lP[idx]
    bins = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7.3)]
    by = {f"{a}-{b}": dict(prior=float(W0[(lp >= a) & (lp < b)].sum() / S),
                           after_timing_stability_resolution=float(nogaia[(lp >= a) & (lp < b)].sum() / S),
                           E_part=float((nogaia * PD_)[(lp >= a) & (lp < b)].sum() / S)) for a, b in bins}
    comp = dict(stability=float((W0 * stab_[idx]).sum() / S), resolution=float((W0 * res_ok).sum() / S),
                timing=float((W0 * Lt_).sum() / S), all_but_gaia=float(nogaia.sum() / S),
                P_D_given_survivors=float((nogaia * PD_).sum() / max(nogaia.sum(), 1e-300)),
                aen_median_survivors=float(np.median(aen[nogaia > 0.5 * W0])) if np.any(nogaia > 0.5 * W0) else None,
                dpm_median_survivors=float(np.median(dpm[nogaia > 0.5 * W0])) if np.any(nogaia > 0.5 * W0) else None)
    print(f"PART 2 {label}: feasible {len(idx)}/{len(lP)}  E_X = {E_X:.3e}  E_TP = {E_TP_TOT:.3e}  factor = {fac:.3f}\n   {comp}")
    return fac, dict(n_feasible=int(len(idx)), n_drawn=int(len(lP)), E_X=E_X, E_TP=E_TP_TOT, factor=fac, by_logP=by,
                     factor_variants={k: E_X / v for k, v in E_TP_VARIANTS.items()},
                     single_constraint=comp, lp_max_tric=float(LP_MAX_TRIC))


f_seb, seb_info = survival(seb_terms(120000), "SEB")
f_stp, stp_info = survival(stp_terms(120000), "STP")
OUT["bound_fp"] = dict(SEB=seb_info, STP=stp_info)

tri = json.load(open(f"{PROJ}/results/tricA_317801367.json"))["runs"]
TGT = ["p_TP", "p_EB", "p_EBx2P", "p_PTP", "p_PEB", "p_PEBx2P", "p_STP", "p_SEB", "p_SEBx2P", "p_DTP", "p_DEB", "p_BTP", "p_BEB", "p_BEBx2P"]
PLAN = ["p_TP", "p_PTP", "p_DTP"]
fac = {"p_SEB": f_seb, "p_SEBx2P": f_seb, "p_STP": f_stp}
old, new = [], []
for r in tri:
    tot = sum(r.get(k, 0.0) for k in TGT); pl = sum(r.get(k, 0.0) for k in PLAN)
    old.append(1 - pl / tot)
    tot2 = sum(r.get(k, 0.0) * fac.get(k, 1.0) for k in TGT)
    new.append(1 - pl / tot2)
OUT["fpp_update"] = dict(fpp_target_old=[float(np.mean(old)), float(np.std(old))], fpp_target_new=[float(np.mean(new)), float(np.std(new))],
                         per_run_old=old, per_run_new=new, factors=dict(SEB=f_seb, STP=f_stp))
var = {}
for vk in E_TP_VARIANTS:
    fs = seb_info["factor_variants"][vk]; ft = stp_info.get("factor_variants", {}).get(vk, 0.0)
    fv = {"p_SEB": fs, "p_SEBx2P": fs, "p_STP": ft}; nn = []
    for r in tri:
        tot2 = sum(r.get(k, 0.0) * fv.get(k, 1.0) for k in TGT); pl = sum(r.get(k, 0.0) for k in PLAN); nn.append(1 - pl / tot2)
    var[vk] = dict(SEB=fs, STP=ft, fpp_mean=float(np.mean(nn)), fpp_std=float(np.std(nn)))
OUT["fpp_update"]["variants"] = var
print("FPP variants:", json.dumps(var, indent=1))
print("FPP (target scenarios): old %.3f +- %.3f  ->  new %.3f +- %.3f" % (np.mean(old), np.std(old), np.mean(new), np.std(new)))

# PART 3 (nature of the transiting object) lives in nature_mc.py, which reads this file's output.
json.dump(OUT, open(f"{PROJ}/results/scenario_mc_317801367.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("written")
