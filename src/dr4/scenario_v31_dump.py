"""v3.1 (Mythos v3 audit fixes): SEB pairs weighted by a light-curve likelihood incl. the secondary-eclipse scan (M1),
per-pair close-binary rate F1(M1) K(M1) (M2a), LP_MAX with the F-star mass (m2), exact truncated eccentricity law;
output results/scenario_v31_<TIC>_s<SEED>.json.

Gaia forward model and per-hypothesis astrometric / timing / stability integrals for TIC 317801367 (paper v3).

What it computes (the joint update of all hypotheses is done in joint_v3.py from these integrals):
  * a population of outer companions of the F star (Moe & Di Stefano 2017 as encoded in TRICERATOPS 1.1.0, with the
    3.4 < log P < 5.5 branch corrected to (log P - 3.4)/2.1; brown dwarfs at the Grether & Lineweaver 2006 upper-limit
    frequency; white dwarfs as an adjustable assumption), log P[d] = 1 ... 7.2 (outer limit of TRICERATOPS' bound-companion
    priors, 2.2" at 725 pc);
  * for each companion, the Gaia astrometric outcome with the real scanning law (GOST forecasts: the target, and 12 random
    positions in the 4-degree control cone), 5-parameter fits in the DR2 (2014-08-22 .. 2016-05-23) and DR3
    (.. 2017-05-28) windows, an empirical noise model from well-behaved control stars, and ONE data definition D used for
    the controls and the simulation alike:  AEN_DR3 and |dmu(DR2->DR3)| within a factor 1.5 of the target's values and
    DR2 RUWE < 1.1 (variants: < 1.2; no DR2 condition);
  * the light-travel-time likelihood of the 18 transit times (ephemeris refitted; unclipped, clipped as a variant),
    Holman & Wiegert (1999) stability of the 11.6-d orbit, and Gaia resolution (>1", dG < 6; Ziegler et al. 2018);
  * the same quantities for the bound eclipsing-binary (SEB) and bound transiting-planet (STP) configurations of
    TRICERATOPS (depth-feasible draws only);
  * the companion posterior if the anomaly is orbital (density likelihood of AEN and the dmu vector, DR2-RUWE condition).
Changes vs scenario_mc.py (v2) after independent review: no calibration factor applied to one hypothesis only; real scan
law; target excluded from its control sample; equatorial Jupiter radius; MDS17 encoding fixed; population extended to
log P = 7.2 for normalisation; planet integrals carry the raw Moe & Kratter (2021) suppression S(a).
Writes results/scenario_v3_317801367.json
"""
import csv, json, os, sys, time, warnings
import numpy as np
import astropy.units as u
from astropy.coordinates import get_body_barycentric
from astropy.time import Time
from scipy.stats import norm

warnings.filterwarnings("ignore")
from triceratops.priors import sample_q_companion, sample_q

T_START = time.time()
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
FRESH = "C:/Users/tugsat/AppData/Local/exo-hunt/fresh"
GOSTD = f"{PROJ}/data/gost"
SEED = int(os.environ.get("SV3_SEED", "20261130"))
rng = np.random.default_rng(SEED)
rr = np.random.default_rng(SEED + 777)          # noise-model stream
OUT = dict(seed=SEED)

# ============================================================================ inputs
G = json.load(open(f"{PROJ}/results/gaia_checks_317801367.json"))
s3, dr2 = G["dr3_star"], G["dr2"]
SID = int(s3["source_id"])
RA, DEC = np.radians(s3["ra"]), np.radians(s3["dec"])
PLX = 1.0 / 0.725                      # mas, zero-point corrected (d = 725 pc)
M_F = 1.29
AEN_OBS = s3["astrometric_excess_noise"]
DPM_OBS = np.array(G["dr2_dr3_pm_test"]["dpm_mas_yr"]); DPM_T = float(np.hypot(*DPM_OBS))
SIG_DPM = np.sqrt((2 * np.array([dr2["pmra_error"], dr2["pmdec_error"]])) ** 2 +
                  np.array([s3["pmra_error"], s3["pmdec_error"]]) ** 2 + 0.10 ** 2 + 0.10 ** 2)
SIG_LNAEN = 0.25
DIST_MOD = 5 * np.log10(725 / 10)
M_G_F = s3["phot_g_mean_mag"] - DIST_MOD - 0.228
M_RP_F = s3["phot_rp_mean_mag"] - DIST_MOD - 0.17
P_B = 11.6245054
A_B = (M_F * (P_B / 365.25) ** 2) ** (1 / 3)          # 0.1093 au
DEPTH = 0.01153; DEPTH_MIN = DEPTH - 3 * 0.00064
tt = list(csv.DictReader(open(f"{PROJ}/paper/data/transit_times.csv")))
E_TR = np.array([int(r["epoch"]) for r in tt]); TC = np.array([float(r["tc_bjd_tdb"]) for r in tt])
OC = np.array([float(r["oc_min_vs_18tr_ephemeris"]) for r in tt]) / 1440.0
SIG_TC = np.array([float(r["sigma_min_formal"]) for r in tt]) / 1440.0 * 1.73
# Gaia astrometric windows (Lindegren et al. 2018, 2021: astrometry starts 2014-08-22; DR2 640 d, DR3 1009 d)
T_AST0 = Time("2014-08-22T21:00:00").jd; T2END = Time("2016-05-23T11:35:00").jd; T3END = Time("2017-05-28T08:44:21").jd
J2016 = 2457389.0
SIG3 = AEN_OBS / np.sqrt(s3["ruwe"] ** 2 - 1)        # per-observation AL precision implied by RUWE and AEN (mas)
pm2 = np.hypot(dr2["pmra_error"], dr2["pmdec_error"]); pm3 = np.hypot(s3["pmra_error"], s3["pmdec_error"])
N2, N3 = dr2["astrometric_n_good_obs_al"], s3["astrometric_n_good_obs_al"]
SIG2 = np.hypot(SIG3, AEN_OBS) * (pm2 / pm3) * (640.0 / 1009.0) * np.sqrt(N2 / N3)
RUWE2_OBS, RUWE_SCAT = dr2["ruwe"], 0.10
WA = (AEN_OBS / 1.5, AEN_OBS * 1.5); WP = (DPM_T / 1.5, DPM_T * 1.5)
OUT["inputs"] = dict(AEN_obs=AEN_OBS, dPM_obs=DPM_OBS.tolist(), sig_dPM=SIG_DPM.tolist(), M_G_F=M_G_F, M_RP_F=M_RP_F, plx_mas=PLX,
                     a_b_au=A_B, sigma_AL_dr3=SIG3, sigma_AL_dr2=SIG2, ruwe_dr2=RUWE2_OBS, window_AEN=WA, window_dPM=WP)
print("sigma_AL DR3 %.3f mas, DR2 %.3f mas; windows AEN %s dPM %s" % (SIG3, SIG2, WA, WP), flush=True)

# ============================================================================ control sample (target excluded) and noise model
cd = [r for r in csv.DictReader(open(f"{FRESH}/gaia_control_stars_dr2.csv")) if int(r["source_id"]) != SID]
ca = np.array([float(r["aen"]) for r in cd]); cp = np.array([float(r["dpm"]) for r in cd])
cr2 = np.array([float(r["ruwe_dr2"]) for r in cd]); cru = np.array([float(r["ruwe"]) for r in cd])
c_nss = np.array([r["nss"] not in ("0", "", "False", "false") for r in cd])
clean = cru < 1.2
U0, A0 = cr2[clean], ca[clean]
SIG_PM_EMP = float(np.median(cp[clean]) / 1.17741)   # Rayleigh median = 1.17741 sigma
c_inA = (ca >= WA[0]) & (ca <= WA[1]); c_inP = (cp >= WP[0]) & (cp <= WP[1])
CTLD = {"n11": c_inA & c_inP & (cr2 < 1.1), "n12": c_inA & c_inP & (cr2 < 1.2), "n_nodr2": c_inA & c_inP}
OUT["control"] = {d: dict(k=int(m.sum()), n=int(len(m)), rate=float(m.mean()), k_nss=int((m & c_nss).sum())) for d, m in CTLD.items()}
OUT["noise_model"] = dict(n_clean=int(clean.sum()), u0_median=float(np.median(U0)), a0_median=float(np.median(A0)), sig_pm_axis=SIG_PM_EMP)
print("control (target excluded):", OUT["control"], flush=True)

# ============================================================================ stellar models
def bhac15(age_gyr):
    rows, cur = {}, None
    for l in open(f"{FRESH}/bhac15/BHAC15_iso.GAIA").read().splitlines():
        if "t (Gyr)" in l:
            cur = float(l.split("=")[1]); rows[cur] = []
        elif cur is not None and l.strip() and not l.lstrip().startswith("!"):
            rows[cur].append([float(x) for x in l.split()])
    ages = np.array(sorted(rows)); a = ages[np.argmin(np.abs(np.log(ages / age_gyr)))]
    A = np.array(rows[a])
    return a, dict(M=A[:, 0], Teff=A[:, 1], R=A[:, 4], G=A[:, 22], RP=A[:, 24])


AGE_ISO, ISO = bhac15(2.0)
iso_interp = lambda key, M: np.interp(M, ISO["M"], ISO[key])
RJ = 71492.0 / 695700.0; MJ = 9.5459e-4

# ============================================================================ priors (Moe & Di Stefano 2017 via TRICERATOPS, corrected)
lm = np.log10(M_F)
F1 = 0.020 + 0.04 * lm + 0.07 * lm ** 2; F2 = 0.039 + 0.07 * lm + 0.01 * lm ** 2; F3 = 0.078 - 0.05 * lm + 0.04 * lm ** 2
AL, DL = 0.018, 0.7


def f_logP(x):
    """Companions with q > 0.3 per primary per dex of P[d] (MDS17 Eq. 23); 3.4-5.5 branch uses (x - 3.4)/2.1 (continuous)."""
    x = np.asarray(x, float); f = np.zeros_like(x)
    m = (x >= 1) & (x < 2); f[m] = F1 + (F2 - F1 - AL * DL) * (x[m] - 1)
    m = (x >= 2) & (x < 3.4); f[m] = F2 + AL * (x[m] - 2.7)
    m = (x >= 3.4) & (x < 5.5); f[m] = AL * DL + F2 + (F3 - F2 - AL * DL) * (x[m] - 3.4) / 2.1
    m = (x >= 5.5) & (x < 8); f[m] = F3 * 5.20698 * np.exp(-0.3 * x[m])
    return f


assert abs(f_logP(np.array([3.3999999]))[0] - f_logP(np.array([3.4]))[0]) < 1e-6
assert abs(f_logP(np.array([5.4999999]))[0] - f_logP(np.array([5.5]))[0]) < 1e-5
qs = sample_q_companion(rng.random(2_000_000), M_F)
K_Q = float(1 / (qs > 0.3).mean())                     # q > 0.1 companions per q > 0.3 companion (TRICERATOPS q law)
qcl = sample_q(rng.random(400_000), 0.6)               # close-binary q law (for the companion's own binary, M1 ~ 0.6)
K_Q_CLOSE = float(1 / (qcl > 0.3).mean())
lq_edges = np.linspace(-1, 0, 201)
h, _ = np.histogram(np.log10(qs), bins=lq_edges, density=True); lq_c = 0.5 * (lq_edges[1:] + lq_edges[:-1])


def p_logq_star(lq):
    lq = np.asarray(lq, float); out = np.interp(lq, lq_c, h, left=np.nan, right=h[-1])
    lo = lq < lq_c[0]; out[lo] = h[0] * (10 ** (lq[lo] - lq_c[0])) ** 1.3
    return out


F_BD_P5 = 0.005; DLOGP_GL = np.log10(5 * 365.25); DLOGM_BD = np.log10(80 / 13)
M_BD_HI = 80 * MJ; F_WD = 0.05
LP_MIN, LP_MAX = 1.0, float(np.log10(np.sqrt((2.2 * 725) ** 3 / M_F) * 365.25))   # v3.1 (m2): TRICERATOPS uses the target mass
OUT["priors"] = dict(K_q=K_Q, K_q_close=K_Q_CLOSE, LP_MAX=LP_MAX, F1=F1, F2=F2, F3=F3)

# ============================================================================ scan laws (GOST)
def read_gost(path):
    rows = list(csv.reader(open(path, encoding="utf-8"))); hdr = [x.strip() for x in rows[0]]
    it, ip, iff = (hdr.index(k) for k in ("ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]", "scanAngle[rad]", "parallaxFactorAlongScan"))
    t = np.array([float(r[it]) for r in rows[1:]]); psi = np.array([float(r[ip]) for r in rows[1:]]); pf = np.array([float(r[iff]) for r in rows[1:]])
    o = np.argsort(t); return t[o], psi[o], pf[o]


def make_real(t, psi, pf):
    tau = (t - J2016) / 365.25
    A = np.column_stack([np.sin(psi), np.cos(psi), np.sin(psi) * tau, np.cos(psi) * tau, pf])
    m2 = t < T2END
    return dict(t=t, psi=psi, A=A, H=np.linalg.pinv(A), A2=A[m2], H2=np.linalg.pinv(A[m2]), m2=m2)


def gost_reals(path, n3, n2, nreal, seed):
    t, psi, pf = read_gost(path)
    w = (t >= T_AST0) & (t < T3END); t, psi, pf = t[w], psi[w], pf[w]
    r = np.random.default_rng(seed); out = []
    i2 = np.where(t < T2END)[0]; i3 = np.where(t >= T2END)[0]
    for _ in range(nreal):
        k2 = min(n2, len(i2)); k3 = min(n3 - k2, len(i3))
        keep = np.sort(np.r_[r.choice(i2, k2, replace=False), r.choice(i3, k3, replace=False)])
        out.append(make_real(t[keep], psi[keep], pf[keep]))
    return out


# target: thin the forecast to the catalogue's numbers of transits (DR3: 59 matched; DR2: 356 good AL obs / 9 CCD = 40)
REALS = gost_reals(f"{GOSTD}/gost_target.csv", 59, 40, 8, SEED + 1)
REALS_CTL = []
for j in range(12):
    t_, _, _ = read_gost(f"{GOSTD}/gost_ctl_{j:02d}.csv"); w_ = (t_ >= T_AST0) & (t_ < T3END)
    n3_, n2_ = int(w_.sum()), int((w_ & (t_ < T2END)).sum())
    REALS_CTL += gost_reals(f"{GOSTD}/gost_ctl_{j:02d}.csv", int(round(59 / 64 * n3_)), int(round(40 / 42 * n2_)), 1, SEED + 100 + j)
OUT["scan"] = dict(target=[[len(R["t"]), int(R["m2"].sum())] for R in REALS], control=[[len(R["t"]), int(R["m2"].sum())] for R in REALS_CTL])
print("scan realisations: target", OUT["scan"]["target"][:2], "... control", OUT["scan"]["control"], flush=True)


# ============================================================================ orbits and Gaia-like fits
def kepler(Mn, e):
    E = Mn + e * np.sin(Mn)
    for _ in range(15):
        E = E - (E - e * np.sin(E) - Mn) / (1 - e * np.cos(E))
    return E


def orbit_xyz(t, P_yr, e, w, Om, inc, ph0, a_rel_mas):
    Mn = 2 * np.pi * (((t[:, None] - J2016) / 365.25) / P_yr[None, :] + ph0[None, :])
    E = kepler(np.mod(Mn, 2 * np.pi), e[None, :])
    X = np.cos(E) - e[None, :]; Y = np.sqrt(1 - e[None, :] ** 2) * np.sin(E)
    cw, sw, cO, sO, ci = np.cos(w), np.sin(w), np.cos(Om), np.sin(Om), np.cos(inc)
    A_ = a_rel_mas * (cw * cO - sw * sO * ci); B_ = a_rel_mas * (cw * sO + sw * cO * ci)
    F_ = a_rel_mas * (-sw * cO - cw * sO * ci); G_ = a_rel_mas * (-sw * sO + cw * cO * ci)
    dra = B_[None, :] * X + G_[None, :] * Y; ddec = A_[None, :] * X + F_[None, :] * Y
    nu = 2 * np.arctan2(np.sqrt(1 + e[None, :]) * np.sin(E / 2), np.sqrt(1 - e[None, :]) * np.cos(E / 2))
    zf = (1 - e[None, :] * np.cos(E)) * np.sin(nu + w[None, :]) * np.sin(inc[None, :])
    return dra, ddec, zf


DEFS = ["n11", "n12", "n_nodr2", "n11_s075", "n11_s125"]


def gaia_eval(P_yr, e, w, Om, inc, ph0, alpha, reals, density=False):
    """Mean over scan realisations of P(D_def | orbit) for each data definition (empirical noise model),
    plus (density=True) the density likelihood of (AEN, dmu vector) x a one-sided DR2-RUWE factor, and the mean
    DR3-DR2 parallax difference."""
    k = len(P_yr); nr = len(reals)
    out = {d: np.zeros(k) for d in DEFS}; Lg = np.zeros(k); dplx = np.zeros(k); m_aen = np.zeros(k)
    for R in reals:
        dra, ddec, _ = orbit_xyz(R["t"], P_yr, e, w, Om, inc, ph0, alpha)
        W = dra * np.sin(R["psi"])[:, None] + ddec * np.cos(R["psi"])[:, None]
        c3 = R["H"] @ W; res = W - R["A"] @ c3
        aen = np.sqrt(np.sum(res ** 2, 0) / (len(R["t"]) - 5))
        c2 = R["H2"] @ W[R["m2"]]; res2 = W[R["m2"]] - R["A2"] @ c2
        r2 = np.sqrt(np.sum(res2 ** 2, 0) / (R["m2"].sum() - 5))
        dv = c3[2:4] - c2[2:4]
        u0 = rr.choice(U0, k); a0 = rr.choice(A0, k)
        aen_n = np.hypot(aen, a0)
        dpm_n = np.hypot(dv[0] + rr.normal(0, SIG_PM_EMP, k), dv[1] + rr.normal(0, SIG_PM_EMP, k))
        inW = (aen_n >= WA[0]) & (aen_n <= WA[1]) & (dpm_n >= WP[0]) & (dpm_n <= WP[1])
        for d, sc, cut in (("n11", 1.0, 1.1), ("n12", 1.0, 1.2), ("n11_s075", 0.75, 1.1), ("n11_s125", 1.25, 1.1)):
            out[d] += (inW & (np.sqrt(u0 ** 2 + (r2 / (SIG2 * sc)) ** 2) < cut)) / nr
        out["n_nodr2"] += inW / nr
        if density:
            u_ = np.sqrt(1 + (r2 / SIG2) ** 2)
            f2 = np.where(u_ <= RUWE2_OBS, 1.0, np.exp(-0.5 * ((u_ - RUWE2_OBS) / RUWE_SCAT) ** 2))
            la = norm.pdf(np.log(np.maximum(aen, 1e-6)), np.log(AEN_OBS), SIG_LNAEN)
            ld = norm.pdf(DPM_OBS[0], dv[0], SIG_DPM[0]) * norm.pdf(DPM_OBS[1], dv[1], SIG_DPM[1])
            Lg += la * ld * f2 / nr
            dplx += (c3[4] - c2[4]) / nr; m_aen += aen / nr
    return out, Lg, dplx, m_aen


def ltte_dchi2(P_yr, e, w, Om, inc, ph0, a_rel_au, frac):
    """chi2(with light-travel-time delay) - chi2(linear ephemeris), ephemeris refitted (negative = better fit)."""
    _, _, zf = orbit_xyz(TC, P_yr, e, w, Om, inc, ph0, np.ones_like(P_yr))
    delay = frac[None, :] * a_rel_au[None, :] * zf * 499.004784 / 86400.0
    Wd = OC[:, None] - delay
    A_ = np.column_stack([np.ones_like(E_TR), E_TR]) / SIG_TC[:, None]; Hh = np.linalg.pinv(A_)
    def chi2(Y):
        Yw = Y / SIG_TC[:, None]; c = Hh @ Yw; return np.sum((Yw - A_ @ c) ** 2, 0)
    return chi2(Wd) - chi2(OC[:, None])[0]


def outer_sep_mas(P_yr, e, w, Om, inc, ph0, a_rel_au):
    dra, ddec, _ = orbit_xyz(np.array([J2016]), P_yr, e, w, Om, inc, ph0, a_rel_au * PLX)
    return np.hypot(dra[0], ddec[0])


def hw_s(mu, e):
    return 0.464 - 0.380 * mu - 0.631 * e + 0.586 * mu * e + 0.150 * e ** 2 - 0.198 * mu * e ** 2


def hw_p(mu, e):
    return 1.60 + 5.10 * e - 2.22 * e ** 2 + 4.12 * mu - 4.27 * e * mu - 5.09 * mu ** 2 + 4.61 * e ** 2 * mu ** 2


def angles(n):
    return rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n), np.arccos(rng.uniform(-1, 1, n)), rng.uniform(0, 1, n)


def S_mk(a):
    """Moe & Kratter (2021) suppression of planet occurrence by a stellar companion at separation a [au] (piecewise in log a)."""
    a = np.asarray(a, float)
    return np.where(a <= 1, 0.0, np.where(a <= 10, 0.15 * np.log10(a), np.where(a <= 200, 0.15 + 0.85 * np.log10(a / 10) / np.log10(20), 1.0)))


I_IN = np.radians(87.65)                          # inclination of the 11.6-d orbit (transit fit)
SEP_RES_MAS, DG_RES = 1000.0, 6.0
CH = 30000


def chunks(n):
    return [slice(i, min(i + CH, n)) for i in range(0, n, CH)]


# ============================================================================ PART 1: outer companions of the F star
N_MS, N_WD = int(os.environ.get("SV3_NMS", "300000")), int(os.environ.get("SV3_NWD", "40000"))
lP = np.r_[rng.uniform(LP_MIN, LP_MAX, N_MS), rng.uniform(LP_MIN, LP_MAX, N_WD)]
lM = rng.uniform(np.log10(0.0124), np.log10(M_F), N_MS)
Mc = np.r_[10 ** lM, np.clip(rng.normal(0.62, 0.05, N_WD), 0.45, 0.85)]
lum = np.r_[np.ones(N_MS, bool), np.zeros(N_WD, bool)]
dens_ms = np.where(Mc[:N_MS] >= M_BD_HI, f_logP(lP[:N_MS]) * p_logq_star(lM - np.log10(M_F)), F_BD_P5 / DLOGP_GL / DLOGM_BD)
wpri = np.r_[dens_ms * (LP_MAX - LP_MIN) * (np.log10(M_F) - np.log10(0.0124)), F_WD * f_logP(lP[N_MS:]) * (LP_MAX - LP_MIN)]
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
Om_in = rng.uniform(0, 2 * np.pi, n)                  # sky node of the 11.6-d orbit: not constrained by the transit
cos_mut = np.cos(I_IN) * np.cos(inc) + np.sin(I_IN) * np.sin(inc) * np.cos(Om - Om_in)
kl_ok = np.abs(cos_mut) > np.cos(np.radians(39.2))
near = lP <= 5.5                                       # wider orbits cannot produce D (|dmu| << 0.5 mas/yr): skipped
PD = {d: np.zeros(n) for d in DEFS}; PDg = {d: np.zeros(n) for d in DEFS}
Lg = np.zeros(n); dplx = np.zeros(n); aen_m = np.zeros(n)
idx = np.where(near)[0]
for s in chunks(len(idx)):
    ii = idx[s]
    o, L_, dp_, am_ = gaia_eval(Pyr[ii], e[ii], w[ii], Om[ii], inc[ii], ph0[ii], alpha[ii], REALS, density=True)
    for d in DEFS:
        PD[d][ii] = o[d]
    Lg[ii], dplx[ii], aen_m[ii] = L_, dp_, am_
    o, _, _, _ = gaia_eval(Pyr[ii], e[ii], w[ii], Om[ii], inc[ii], ph0[ii], alpha[ii], REALS_CTL)
    for d in DEFS:
        PDg[d][ii] = o[d]
print("Gaia evaluation done (%.0f s)" % (time.time() - T_START), flush=True)
dchi = np.concatenate([ltte_dchi2(Pyr[s], e[s], w[s], Om[s], inc[s], ph0[s], a_rel[s], (Mc / Mtot)[s]) for s in chunks(n)])
sep = np.concatenate([outer_sep_mas(Pyr[s], e[s], w[s], Om[s], inc[s], ph0[s], a_rel[s]) for s in chunks(n)])
Lt_u = np.exp(-0.5 * np.clip(dchi, -50, 700)); Lt_c = np.exp(-0.5 * np.clip(dchi, 0, 700))
dG_c = np.where(fG > 0, -2.5 * np.log10(np.maximum(fG, 1e-30)), 99.0)
unres = ~((sep > SEP_RES_MAS) & (dG_c < DG_RES))
S_a = S_mk(a_rel)
# dynamical (physical) delay amplitude of the 11.6-d orbit caused by the companion, leading term (Borkovits et al. 2016):
#   A_dyn = (1 / 2 pi) (m_C / m_ABC) (P_1^2 / P_2) (1 - e_2^2)^(-3/2);  light-travel amplitude A_LTTE = (m_C/m_ABC) a_rel sin i / c
A_dyn_min = (1 / (2 * np.pi)) * (Mc / (Mtot + 0.0)) * (P_B ** 2 / (Pyr * 365.25)) * (1 - e ** 2) ** -1.5 * 1440.0
A_lt_min = (Mc / Mtot) * a_rel * np.sin(inc) * 499.004784 / 60.0
print("timing, separations done (%.0f s)" % (time.time() - T_START), flush=True)

ON = dict(f_tot=float(wpri.mean()), f_tot_le5p5=float((wpri * near).mean()), N_GP=float((wpri * S_a).mean()),
          frac_KL_quiet=float(kl_ok.mean()))
for d in DEFS:
    ON[d] = dict(r_sim_generic=float((wpri * PDg[d] * unres).mean()), r_sim_target_scan=float((wpri * PD[d] * unres).mean()),
                 r_sim_generic_KL=float((wpri * PDg[d] * unres * kl_ok).mean()))
    for tl, Lt in (("", Lt_u), ("_clipped", Lt_c)):
        con = Lt * stab * unres
        ON[d]["I_plain" + tl] = float((wpri * PD[d] * con).mean()); ON[d]["I_GP" + tl] = float((wpri * S_a * PD[d] * con).mean())
        ON[d]["I_plain_KL" + tl] = float((wpri * PD[d] * con * kl_ok).mean()); ON[d]["I_GP_KL" + tl] = float((wpri * S_a * PD[d] * con * kl_ok).mean())
    # per-realisation spread of the generic rate (scan-law sampling noise), from the 12 control positions
for tl, Lt in (("", Lt_u), ("_clipped", Lt_c)):
    con = Lt * stab * unres
    ON["J_plain" + tl] = float((wpri * con).mean()); ON["J_GP" + tl] = float((wpri * S_a * con).mean())
    ON["J_plain_KL" + tl] = float((wpri * con * kl_ok).mean()); ON["J_GP_KL" + tl] = float((wpri * S_a * con * kl_ok).mean())
ON["N_plain_KL"] = float((wpri * kl_ok).mean()); ON["N_GP_KL"] = float((wpri * S_a * kl_ok).mean())
for d in ("n11", "n12"):
    wD = wpri * PD[d] * unres
    ON[f"breakdown_{d}"] = dict(frac_timing_unclipped=float((wD * Lt_u).sum() / wD.sum()), frac_timing_clipped=float((wD * Lt_c).sum() / wD.sum()),
                               frac_stability=float((wD * stab).sum() / wD.sum()), frac_KL_quiet=float((wD * kl_ok).sum() / wD.sum()),
                               min_dchi2=float(dchi[(PD[d] > 0) & stab & unres].min()))


def wq(x, wts, qq=(0.16, 0.5, 0.84)):
    o = np.argsort(x); c = np.cumsum(wts[o]) / wts.sum()
    return [float(np.interp(q, c, x[o])) for q in qq]


cls = np.select([~lum, Mc < M_BD_HI, Mc < 0.2, Mc < 0.6], ["WD", "BD", "VLMS", "M"], "FGK")


def post_summary(pw):
    return dict(mass_Msun=wq(Mc, pw), P_yr=wq(Pyr, pw), a_au=wq(a_rel, pw), n_eff=float(pw.sum() ** 2 / (pw ** 2).sum()),
                class_prob={c: float(pw[cls == c].sum() / pw.sum()) for c in ["BD", "VLMS", "M", "FGK", "WD"]},
                photocentre_alpha_mas=wq(alpha, pw), light_fraction_G=wq(beta, pw),
                ltte_amp_min=wq(np.abs(A_lt_min), pw), dyn_amp_min=wq(A_dyn_min, pw),
                ratio_dyn_ltte=wq(A_dyn_min / np.maximum(np.abs(A_lt_min), 1e-9), pw),
                dplx_mas=wq(dplx, pw), P_abs_dplx_ge_0p089=float(pw[np.abs(dplx) >= 0.089].sum() / pw.sum()),
                frac_P_gt_DR3=float(pw[Pyr > 2.76].sum() / pw.sum()),
                rv_K_F_kms=wq(2 * np.pi * a_rel * 1.496e8 * (Mc / Mtot) * np.sin(inc) / (Pyr * 3.156e7) / np.sqrt(1 - e ** 2), pw))


post_density = wpri * Lg * Lt_u * stab * unres
ON["posterior_density"] = post_summary(post_density)
ON["posterior_density_KL"] = post_summary(post_density * kl_ok)
ON["posterior_n11"] = post_summary(wpri * PD["n11"] * Lt_u * stab * unres)
keep = rng.choice(n, size=5000, p=post_density / post_density.sum())
ON["sample"] = dict(M=Mc[keep].tolist(), P_yr=Pyr[keep].tolist(), a=a_rel[keep].tolist(), cls=cls[keep].tolist())

# ---- DR4-prep dump (added 2026-12-01 by src/dr4 tooling): full orbits of the companion posterior, then stop.
if os.environ.get("SV3_DUMP"):
    _r = np.random.default_rng(SEED + 4242)
    _pw = post_density / post_density.sum()
    _k = _r.choice(n, size=int(os.environ.get("SV3_DUMP_N", "20000")), p=_pw)
    np.savez_compressed(os.environ["SV3_DUMP"], idx=_k, Mc=Mc[_k], Pyr=Pyr[_k], e=e[_k], w=w[_k], Om=Om[_k], inc=inc[_k], ph0=ph0[_k],
                        a_rel=a_rel[_k], alpha=alpha[_k], beta=beta[_k], cls=cls[_k], lum=lum[_k], Lt_u=Lt_u[_k], stab=stab[_k],
                        unres=unres[_k], kl_ok=kl_ok[_k], dplx=dplx[_k], aen_m=aen_m[_k], PD_n11=PD["n11"][_k],
                        J2016=J2016, PLX=PLX, M_F=M_F, seed=SEED, n_pop=n, n_eff=float(post_density.sum() ** 2 / (post_density ** 2).sum()))
    print("DUMP written", os.environ["SV3_DUMP"], "n_eff", float(post_density.sum() ** 2 / (post_density ** 2).sum()), flush=True)
    sys.exit(0)

# ============================================================================ PART 1b: full three-body transit timing (REBOUND)
# The light-travel-only likelihood ignores the companion's direct gravitational perturbation of the 11.6-d orbit.
# Each timing-weighted integral is re-estimated by importance sampling: draws are taken in proportion to the integrand
# WITHOUT the timing factor, the 18 transit times are integrated numerically for each, and a ratio estimator
# (N-body / light-travel-only, same draws) corrects the full-sample integral.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbody_timing import Timing
TIM = Timing(TC, E_TR, OC, SIG_TC, P_B, 87.65)
NNB = dict(I=int(os.environ.get("SV3_NB_I", "1200")), J=int(os.environ.get("SV3_NB_J", "600")),
           P=int(os.environ.get("SV3_NB_P", "1500")), FP=int(os.environ.get("SV3_NB_FP", "700")))


def nb_L(kind, m_a, m_b, m_out, P, e_, w_, Om_, inc_, ph_, Omi):
    dc = np.array([TIM.dchi2(kind, m_a[j], m_b[j], m_out[j], P[j], e_[j], w_[j], Om_[j], inc_[j], ph_[j], Om_in=Omi[j]) for j in range(len(P))])
    bad = ~np.isfinite(dc); dz = np.nan_to_num(dc, nan=700.0)
    return dc, np.where(bad, 0.0, np.exp(-0.5 * np.clip(dz, -50, 700))), np.where(bad, 0.0, np.exp(-0.5 * np.clip(dz, 0, 700))), int(bad.sum())


def ratio(num, den):
    return float(num.sum() / den.sum()) if den.sum() > 0 else float("nan")


NB = {}
t_nb = time.time()
bI = wpri * PD["n_nodr2"] * stab * unres
kI = rng.choice(n, NNB["I"], p=bI / bI.sum())
mbI = rng.choice([0.002, 0.04, 0.11], len(kI))
dcI, LuI, LcI, badI = nb_L("onF", np.full(len(kI), M_F), mbI, Mc[kI], Pyr[kI], e[kI], w[kI], Om[kI], inc[kI], ph0[kI], Om_in[kI])
print("N-body I-sample: %d draws, %d not bracketed, %.0f s" % (len(kI), badI, time.time() - t_nb), flush=True)
NB["I_sample"] = dict(n=len(kI), n_bad=badI, dchi2_nb_pct=np.percentile(np.nan_to_num(dcI, nan=700), [5, 16, 50, 84, 95]).tolist(),
                      dchi2_lt_pct=np.percentile(dchi[kI], [5, 16, 50, 84, 95]).tolist())
for d in DEFS:
    r_ = PD[d][kI] / PD["n_nodr2"][kI]
    for kl, fk in (("", 1.0), ("_KL", kl_ok[kI].astype(float))):
        for X, fx in (("plain", 1.0), ("GP", S_a[kI])):
            f = r_ * fk * fx
            for tl, Ln, Lo in (("", LuI, Lt_u[kI]), ("_clipped", LcI, Lt_c[kI])):
                key = f"I_{X}{kl}{tl}"
                ON[d][key + "_nb"] = ON[d][key] * ratio(f * Ln, f * Lo)
    rn = PD[d][kI] / PD["n_nodr2"][kI]
    NB[f"survival_{d}"] = dict(nbody=ratio(rn * LuI, rn), ltte_only=ratio(rn * Lt_u[kI], rn), nbody_clipped=ratio(rn * LcI, rn))
t_nb = time.time()
bJ = wpri * stab * unres
kJ = rng.choice(n, NNB["J"], p=bJ / bJ.sum())
dcJ, LuJ, LcJ, badJ = nb_L("onF", np.full(len(kJ), M_F), rng.choice([0.002, 0.04, 0.11], len(kJ)), Mc[kJ], Pyr[kJ], e[kJ], w[kJ], Om[kJ], inc[kJ], ph0[kJ], Om_in[kJ])
for kl, fk in (("", 1.0), ("_KL", kl_ok[kJ].astype(float))):
    for X, fx in (("plain", 1.0), ("GP", S_a[kJ])):
        f = fk * fx
        for tl, Ln, Lo in (("", LuJ, Lt_u[kJ]), ("_clipped", LcJ, Lt_c[kJ])):
            key = f"J_{X}{kl}{tl}"
            ON[key + "_nb"] = ON[key] * ratio(f * Ln, f * Lo)
print("N-body J-sample: %d draws, %d not bracketed, %.0f s" % (len(kJ), badJ, time.time() - t_nb), flush=True)
t_nb = time.time()
bP = wpri * Lg * stab * unres
kP = rng.choice(n, NNB["P"], p=bP / bP.sum())
dcP, LuP, LcP, badP = nb_L("onF", np.full(len(kP), M_F), rng.choice([0.002, 0.04, 0.11], len(kP)), Mc[kP], Pyr[kP], e[kP], w[kP], Om[kP], inc[kP], ph0[kP], Om_in[kP])
print("N-body posterior sample: %d draws, %d not bracketed, %.0f s" % (len(kP), badP, time.time() - t_nb), flush=True)


def post_summary_idx(k, pw):
    sub = lambda x: x[k]
    o = dict(mass_Msun=wq(sub(Mc), pw), P_yr=wq(sub(Pyr), pw), a_au=wq(sub(a_rel), pw), n_eff=float(pw.sum() ** 2 / (pw ** 2).sum()),
             class_prob={c: float(pw[sub(cls) == c].sum() / pw.sum()) for c in ["BD", "VLMS", "M", "FGK", "WD"]},
             photocentre_alpha_mas=wq(sub(alpha), pw), light_fraction_G=wq(sub(beta), pw), dplx_mas=wq(sub(dplx), pw),
             P_abs_dplx_ge_0p089=float(pw[np.abs(sub(dplx)) >= 0.089].sum() / pw.sum()), frac_P_gt_DR3=float(pw[sub(Pyr) > 2.76].sum() / pw.sum()),
             rv_K_F_kms=wq(2 * np.pi * sub(a_rel) * 1.496e8 * sub(Mc / Mtot) * np.sin(sub(inc)) / (sub(Pyr) * 3.156e7) / np.sqrt(1 - sub(e) ** 2), pw),
             mass_95=wq(sub(Mc), pw, (0.025, 0.975)), P_95=wq(sub(Pyr), pw, (0.025, 0.975)))
    return o


ON["posterior_nbody"] = post_summary_idx(kP, LuP)
ON["posterior_nbody_KL"] = post_summary_idx(kP, LuP * kl_ok[kP])
ON["posterior_ltte_check"] = post_summary_idx(kP, Lt_u[kP])
NB["posterior_sample"] = dict(n=len(kP), n_bad=badP, dchi2_nb=np.nan_to_num(dcP, nan=999).tolist(), dchi2_lt=dchi[kP].tolist(),
                              M=Mc[kP].tolist(), P_yr=Pyr[kP].tolist(), e=e[kP].tolist(), a=a_rel[kP].tolist())
ON["nbody"] = NB
print("posterior (N-body timing):", json.dumps({k: v for k, v in ON["posterior_nbody"].items()}), flush=True)
print("survival n11:", NB["survival_n11"], flush=True)
OUT["on_F"] = ON
print("PART 1:", json.dumps({k: v for k, v in ON.items() if k != "sample" and not k.startswith("posterior")}, indent=0)[:3000], flush=True)
print("posterior (density):", json.dumps(ON["posterior_density"]), flush=True)


# ============================================================================ PART 2: bound eclipsing binary (SEB) and bound transiting planet (STP)
# ---------------------------------------------------------------- v3.1: light-curve likelihood of a bound eclipsing pair (audit M1)
TEFF_F = 6491.0
SEC = json.load(open(f"{PROJ}/results/secondary_317801367.json")); OCC_SCALE = 1.24
PH_S = np.array(SEC["scan"]["phase"]); D_S = np.array(SEC["scan"]["depth_ppm"]) / 1e6; S_S = np.array(SEC["scan"]["sigma_ppm"]) / 1e6 * OCC_SCALE
D05, S05 = SEC["combined_phase05"]["depth_ppm"] / 1e6, SEC["combined_phase05"]["sigma_ppm"] / 1e6 * OCC_SCALE
K_OBS, K_ERR = 0.1074, 0.0030                  # fitted radius ratio; area-equivalent depth k^2 = 0.01153 +- 0.00064
T14_OBS, T14_ERR = 3.74 / 24, 0.15 / 24         # d
R23_OBS, R23_ERR = 0.57, 0.08                    # T23/T14 implied by the (k, b) posterior (b = 0.69-0.82 -> 0.48-0.65)


def _planck(lam_nm, T):
    lam = lam_nm * 1e-9; return 1 / lam ** 5 / np.expm1(1.4388e-2 / (lam * T))


def _band_ratio(Tc):   # (contrast in TESS) / (contrast in Gaia RP) against the F star, flat bands (as nature_v3)
    lt, lr = np.linspace(600, 1000, 400), np.linspace(630, 1050, 420)
    return (np.trapz(_planck(lt, Tc), lt) / np.trapz(_planck(lt, TEFF_F), lt)) / (np.trapz(_planck(lr, Tc), lr) / np.trapz(_planck(lr, TEFF_F), lr))


_TG = np.linspace(2300, 7000, 48); _BRG = np.array([_band_ratio(T) for T in _TG])


def overlap(r1, r2, d):
    """Area of intersection of two discs of radii r1, r2 at centre distance d."""
    r1, r2, d = np.broadcast_arrays(np.asarray(r1, float), np.asarray(r2, float), np.maximum(np.asarray(d, float), 1e-12))
    out = np.zeros(r1.shape)
    full = d <= np.abs(r1 - r2); part = (d < r1 + r2) & ~full
    out[full] = np.pi * np.minimum(r1, r2)[full] ** 2
    a, b, c = r1[part], r2[part], d[part]
    out[part] = (a ** 2 * np.arccos(np.clip((c ** 2 + a ** 2 - b ** 2) / (2 * c * a), -1, 1)) + b ** 2 * np.arccos(np.clip((c ** 2 + b ** 2 - a ** 2) / (2 * c * b), -1, 1))
                 - 0.5 * np.sqrt(np.clip((-c + a + b) * (c + a - b) * (c - a + b) * (c + a + b), 0, None)))
    return out


def seb_lc(M1, M2, ng=24):
    """Per pair: L_lc = int L(depth, T14, T23/T14 | pair, geometry) d(cos i) p(e, w); L_lcs = same x secondary-eclipse likelihood
    (measured scan depth at the phase of the other conjunction, relative to no eclipse). Uniform discs, circle-overlap areas."""
    R1, R2 = iso_interp("R", M1), iso_interp("R", M2)
    T1, T2 = iso_interp("Teff", M1), iso_interp("Teff", M2)
    F1t = 10 ** (-0.4 * (iso_interp("RP", M1) - M_RP_F)) * np.interp(T1, _TG, _BRG)
    F2t = 10 ** (-0.4 * (iso_interp("RP", M2) - M_RP_F)) * np.interp(T2, _TG, _BRG)
    tot = 1 + F1t + F2t
    a_rs = ((M1 + M2) * (P_B / 365.25) ** 2) ** (1 / 3) * 215.032
    emax = 1 - (P_B / 2.0) ** (-2 / 3)
    n = len(M1); Llc = np.zeros(n); Llcs = np.zeros(n); dsec_w = np.zeros(n)
    elaw = os.environ.get("SV3_ELAW", "tric")   # inner-pair eccentricity law: TRICERATOPS e^-0.4 | uniform | circular | mds17
    eta_m = 0.6 - 0.7 / (np.log10(P_B) - 0.5)     # Moe & Di Stefano (2017) eta(P) for solar-type binaries (-0.64 at 11.6 d)
    for _ in range(ng):
        if elaw == "uniform":
            e = emax * rng.random(n)
        elif elaw == "circular":
            e = np.zeros(n)
        elif elaw == "mds17":
            e = emax * rng.power(eta_m + 1, n)
        else:
            e = emax * rng.power(0.6, n)
        w = rng.uniform(0, 2 * np.pi, n)
        cmax = np.minimum(1.0, (R1 + R2) * (1 + e) / (a_rs * (1 - e ** 2)))
        ci = rng.uniform(0, 1, n) * cmax
        rA, rB = a_rs * (1 - e ** 2) / (1 + e * np.sin(w)), a_rs * (1 - e ** 2) / (1 - e * np.sin(w))
        dA, dB = rA * ci, rB * ci
        depA = overlap(R1, R2, dA) / (np.pi * R1 ** 2) * F1t / tot          # star 1 eclipsed (conjunction A)
        depB = overlap(R1, R2, dB) / (np.pi * R2 ** 2) * F2t / tot          # star 2 eclipsed (conjunction B)
        Ais = depA >= depB
        dpri, dsec = np.where(Ais, depA, depB), np.where(Ais, depB, depA)
        dsep = np.where(Ais, dA, dB)
        vt = 2 * np.pi * a_rs / P_B * np.where(Ais, 1 + e * np.sin(w), 1 - e * np.sin(w)) / np.sqrt(1 - e ** 2)
        t14 = 2 * np.sqrt(np.clip((R1 + R2) ** 2 - dsep ** 2, 0, None)) / vt
        t23 = 2 * np.sqrt(np.clip((R1 - R2) ** 2 - dsep ** 2, 0, None)) / vt
        r23 = np.where(t14 > 0, t23 / np.maximum(t14, 1e-12), 0.0)
        Lp = np.where(dpri > 0, np.exp(-0.5 * ((dpri - K_OBS ** 2) / (2 * K_OBS * K_ERR)) ** 2 - 0.5 * ((t14 - T14_OBS) / T14_ERR) ** 2
                                       - 0.5 * ((r23 - R23_OBS) / R23_ERR) ** 2), 0.0)
        phs = 0.5 + 2 / np.pi * e * np.cos(w) * np.where(Ais, 1.0, -1.0)
        inside = (phs >= PH_S[0]) & (phs <= PH_S[-1])
        dd = np.where(np.abs(phs - 0.5) < 1e-6, D05, np.interp(phs, PH_S, D_S)); ss = np.where(np.abs(phs - 0.5) < 1e-6, S05, np.interp(phs, PH_S, S_S))
        Ls = np.where(inside, np.exp(-((dd - dsec) ** 2 - dd ** 2) / (2 * ss ** 2)), 1.0)
        Llc += Lp * cmax; Llcs += Lp * Ls * cmax; dsec_w += Lp * cmax * dsec
    return Llc / ng, Llcs / ng, np.where(Llc > 0, dsec_w / np.maximum(Llc, 1e-300), np.nan), F1t, F2t


F1_MDS = lambda M: np.where(M >= 1, 0.020 + 0.04 * np.log10(np.maximum(M, 1)) + 0.07 * np.log10(np.maximum(M, 1)) ** 2, 0.020 * (0.65 + 0.35 * M))


def Kq_close(M):   # q > max(0.1, 0.1 Msun / M) companions per q > 0.3 companion, TRICERATOPS close-binary q law (audit rejoint2.py)
    qmin = np.maximum(0.1, 0.1 / M)
    A1 = 0.3 ** 0.8; A2 = 1 + 0.3 / 0.7 * ((1 - 0.3 ** 0.5) / 0.5) / ((1 - 0.95 ** 0.5) / 0.5)
    I1 = (0.3 ** 1.3 - qmin ** 1.3) / 1.3; I23 = A1 * (0.95 ** 0.5 - 0.3 ** 0.5) / 0.5 + A2 * A1 * (1 - 0.95 ** 0.5) / 0.5
    return (I1 + I23) / I23


def pair_prior(nn):
    """(M1, M2) of the bound eclipsing pair from the TRICERATOPS priors: M1 = companion of the F star, M2 = q M1 with the
    close-binary q law of M1 (vectorised by binning M1 in 0.01 Msun)."""
    M1 = sample_q_companion(rng.random(nn), M_F) * M_F
    M2 = np.empty(nn); x = rng.random(nn); kb = np.round(M1, 2)
    for m in np.unique(kb):
        s = kb == m
        M2[s] = sample_q(x[s], float(m)) * M1[s]
    return M1, M2


def seb_terms(nn, pairs=None):
    lP_ = rng.uniform(LP_MIN, LP_MAX, nn); wp = f_logP(lP_) * (LP_MAX - LP_MIN)
    M1, M2 = pair_prior(nn) if pairs is None else pairs
    R1, R2 = iso_interp("R", M1), iso_interp("R", M2)
    Fa, Fb = 10 ** (-0.4 * (iso_interp("RP", M1) - M_RP_F)), 10 ** (-0.4 * (iso_interp("RP", M2) - M_RP_F))
    big = R1 >= R2
    Rl, Rs_, Fl, Fs = np.where(big, R1, R2), np.where(big, R2, R1), np.where(big, Fa, Fb), np.where(big, Fb, Fa)
    feas = np.maximum(Fs, (Rs_ / Rl) ** 2 * Fl) / (1 + Fa + Fb) >= DEPTH_MIN
    Mp = M1 + M2; Py = 10 ** lP_ / 365.25; e_ = rng.uniform(0, 0.8, nn); w_, Om_, inc_, ph_ = angles(nn)
    ar = ((M_F + Mp) * Py ** 2) ** (1 / 3)
    gG = 10 ** (-0.4 * (iso_interp("G", M1) - M_G_F)) + 10 ** (-0.4 * (iso_interp("G", M2) - M_G_F))
    bt = gG / (1 + gG); al = ar * PLX * np.abs(Mp / (M_F + Mp) - bt)
    a_in = (Mp * (P_B / 365.25) ** 2) ** (1 / 3)
    st = ar * (1 - e_) > hw_p(np.minimum(M1, M2) / Mp, 0.0) * a_in
    # light-travel: the pair sits at +(M_F/M) r_rel from the barycentre, hence delay = -(M_F/M) a z / c  (frac < 0)
    Llc, Llcs, dsec = (np.ones(nn), np.ones(nn), np.full(nn, np.nan)) if pairs is not None else seb_lc(M1, M2)[:3]
    if pairs is not None:
        feas = np.ones(nn, bool)          # resampled in proportion to the light-curve likelihood: every draw fits the transit
    return dict(lP=lP_, wp=wp, feas=feas, Py=Py, e=e_, w=w_, Om=Om_, inc=inc_, ph=ph_, ar=ar, al=al, st=st, dG=-2.5 * np.log10(gG),
                frac=-M_F / (M_F + Mp), Mcomp=Mp, m_a=np.where(big, M1, M2), m_b=np.where(big, M2, M1), Om_in=rng.uniform(0, 2 * np.pi, nn),
                Llc=Llc, Llcs=Llcs, dsec=dsec, rate=F1_MDS(M1) * Kq_close(M1), M1=M1, M2=M2)


def stp_terms(nn):
    lP_ = rng.uniform(LP_MIN, LP_MAX, nn); wp = f_logP(lP_) * (LP_MAX - LP_MIN)
    Mc_ = sample_q_companion(rng.random(nn), M_F) * M_F
    Rc, Fc = iso_interp("R", Mc_), 10 ** (-0.4 * (iso_interp("RP", Mc_) - M_RP_F))
    kmax = np.minimum(1.0, 20 * 0.009168 / Rc)
    feas = kmax ** 2 * Fc / (1 + Fc) >= DEPTH_MIN
    Py = 10 ** lP_ / 365.25; e_ = rng.uniform(0, 0.8, nn); w_, Om_, inc_, ph_ = angles(nn)
    ar = ((M_F + Mc_) * Py ** 2) ** (1 / 3)
    gG = 10 ** (-0.4 * (iso_interp("G", Mc_) - M_G_F)); bt = gG / (1 + gG)
    al = ar * PLX * np.abs(Mc_ / (M_F + Mc_) - bt)
    a_pl = (Mc_ * (P_B / 365.25) ** 2) ** (1 / 3)
    st = a_pl < ar * hw_s(M_F / (M_F + Mc_), e_)
    return dict(lP=lP_, wp=wp, feas=feas, Py=Py, e=e_, w=w_, Om=Om_, inc=inc_, ph=ph_, ar=ar, al=al, st=st, dG=-2.5 * np.log10(gG),
                frac=-M_F / (M_F + Mc_), Mcomp=Mc_, m_a=Mc_, m_b=np.full(nn, MJ), Om_in=rng.uniform(0, 2 * np.pi, nn),
                Llc=np.ones(nn), Llcs=np.ones(nn), dsec=np.zeros(nn), rate=np.full(nn, np.nan), M1=Mc_, M2=np.full(nn, MJ))


KEEP = {}


def fp_terms(T, label, lp_min):
    ii = np.where(T["feas"] & (T["lP"] >= lp_min))[0]
    pdx = {d: np.zeros(len(ii)) for d in DEFS}
    nr_ = T["lP"][ii] <= 5.5
    jj = np.where(nr_)[0]
    for s in chunks(len(jj)):
        k_ = ii[jj[s]]
        o, _, _, _ = gaia_eval(T["Py"][k_], T["e"][k_], T["w"][k_], T["Om"][k_], T["inc"][k_], T["ph"][k_], T["al"][k_], REALS)
        for d in DEFS:
            pdx[d][jj[s]] = o[d]
    dch = np.concatenate([ltte_dchi2(T["Py"][ii[s]], T["e"][ii[s]], T["w"][ii[s]], T["Om"][ii[s]], T["inc"][ii[s]], T["ph"][ii[s]], T["ar"][ii[s]],
                                     T["frac"][ii[s]]) for s in chunks(len(ii))])
    sp = np.concatenate([outer_sep_mas(T["Py"][ii[s]], T["e"][ii[s]], T["w"][ii[s]], T["Om"][ii[s]], T["inc"][ii[s]], T["ph"][ii[s]], T["ar"][ii[s]])
                         for s in chunks(len(ii))])
    res_ok = ~((sp > SEP_RES_MAS) & (T["dG"][ii] < DG_RES))
    klx = np.abs(np.cos(I_IN) * np.cos(T["inc"][ii]) + np.sin(I_IN) * np.sin(T["inc"][ii]) * np.cos(T["Om"][ii] - T["Om_in"][ii])) > np.cos(np.radians(39.2))
    W0 = T["wp"][ii]; S = W0.sum()
    o = dict(n_feasible=int(len(ii)), n_drawn=int(len(T["lP"])), lp_min=lp_min,
             feasible_prior_fraction=float(W0.sum() / T["wp"][T["lP"] >= lp_min].sum()),
             comp_mass_feasible=wq(T["Mcomp"][ii], W0))
    WL, WLS = W0 * T["Llc"][ii], W0 * T["Llcs"][ii]
    SL = WL.sum()
    # v3.1: three pair weightings. '' = all depth-feasible pairs (v3); '_lc' = pairs weighted by the light-curve likelihood
    # (the population TRICERATOPS' SEB score integrates over); '_lcs' = '_lc' x secondary-eclipse likelihood, normalised by
    # sum(W0 Llc), so it carries the occultation penalty as a factor (the same likelihood nature_v3 applies to the VLMS class).
    for wt, Wt, St in (("", W0, S), ("_lc", WL, SL), ("_lcs", WLS, SL)):
        for tl, Lt in (("", np.exp(-0.5 * np.clip(dch, -50, 700))), ("_clipped", np.exp(-0.5 * np.clip(dch, 0, 700)))):
            cx = T["st"][ii] * res_ok * Lt
            o["E0" + wt + tl] = float((Wt * cx).sum() / St); o["E0_KL" + wt + tl] = float((Wt * cx * klx).sum() / St)
            for d in DEFS:
                o.setdefault(d, {})
                o[d]["E_orb" + wt + tl] = float((Wt * cx * pdx[d]).sum() / St); o[d]["E_orb_KL" + wt + tl] = float((Wt * cx * klx * pdx[d]).sum() / St)
    o["frac_stable"] = float((W0 * T["st"][ii]).sum() / S); o["frac_resolved"] = float((W0 * ~res_ok).sum() / S)
    fin = bool(np.isfinite(T["rate"][ii]).all())
    o["lc"] = dict(L_sec_factor=float(WLS.sum() / SL) if SL > 0 else None, n_eff_lc=float(SL ** 2 / (WL ** 2).sum()) if SL > 0 else None,
                   n_eff_lcs=float(WLS.sum() ** 2 / (WLS ** 2).sum()) if WLS.sum() > 0 else None,
                   rate_feasible=float(np.average(T["rate"][ii], weights=W0 * T["st"][ii] * res_ok)) if fin else None,
                   rate_lc=float(np.average(T["rate"][ii], weights=WL)) if fin and SL > 0 else None,
                   rate_lcs=float(np.average(T["rate"][ii], weights=WLS)) if fin and WLS.sum() > 0 else None,
                   M1_lc=wq(T["M1"][ii], WL) if SL > 0 else None, M2_lc=wq(T["M2"][ii], WL) if SL > 0 else None,
                   M1_lcs=wq(T["M1"][ii], WLS) if WLS.sum() > 0 else None, M2_lcs=wq(T["M2"][ii], WLS) if WLS.sum() > 0 else None,
                   dsec_ppm_lc=wq(np.nan_to_num(T["dsec"][ii]) * 1e6, WL) if SL > 0 else None)
    print(f"PART 2 {label}:", json.dumps({k: v for k, v in o.items()}), flush=True)
    KEEP[label] = dict(ii=ii, W0=W0, S=S, WL=WL, WLS=WLS, SL=SL, sr=T["st"][ii] * res_ok, kl=klx, pdx=pdx, dch=dch,
                       pars={k: T[k][ii] for k in ("m_a", "m_b", "Py", "e", "w", "Om", "inc", "ph", "Om_in")}, Mcomp=T["Mcomp"][ii])
    return o


NFP = int(os.environ.get("SV3_NFP", "120000"))
OUT["SEB"] = fp_terms(seb_terms(NFP), "SEB", LP_MIN)
# v3.1 (audit M1): integrals over the pairs that reproduce the light curve. A pool of N_POOL prior pairs is scored once with
# seb_lc; pairs are then resampled in proportion to L_lc (or L_lc x L_sec) and given fresh outer orbits. Because the pair's
# light curve and its outer orbit are independent in the prior, this is exact importance resampling.
N_POOL = int(os.environ.get("SV3_NPOOL", "3000000")); NLC = int(os.environ.get("SV3_NLC", "60000"))
t_pool = time.time()
PM1, PM2 = pair_prior(N_POOL)
PLc, PLs, PDs, _, _ = seb_lc(PM1, PM2, ng=12)
PRATE = F1_MDS(PM1) * Kq_close(PM1)
POOL = dict(n=N_POOL, s=time.time() - t_pool, mean_Llc=float(PLc.mean()), mean_Llcs=float(PLs.mean()), sec_factor=float(PLs.sum() / PLc.sum()),
            n_eff_lc=float(PLc.sum() ** 2 / (PLc ** 2).sum()), n_eff_lcs=float(PLs.sum() ** 2 / (PLs ** 2).sum()),
            rate_prior=float(PRATE.mean()), rate_lc=float(np.average(PRATE, weights=PLc)), rate_lcs=float(np.average(PRATE, weights=PLs)),
            M1_lc=wq(PM1, PLc), M2_lc=wq(PM2, PLc), M1_lcs=wq(PM1, PLs), M2_lcs=wq(PM2, PLs),
            dsec_ppm_lc=wq(np.nan_to_num(PDs) * 1e6, PLc), frac_M1_gt_0p9_lc=float(PLc[PM1 > 0.9].sum() / PLc.sum()))
print("SEB pair pool:", json.dumps(POOL), flush=True)
OUT["SEB_pool"] = POOL
for tag, wts_ in (("lc", PLc), ("lcs", PLs)):
    pick = rng.choice(N_POOL, NLC, p=wts_ / wts_.sum())
    OUT["SEB_" + tag] = fp_terms(seb_terms(NLC, pairs=(PM1[pick], PM2[pick])), "SEB_" + tag, LP_MIN)
STP_T = stp_terms(NFP)
OUT["STP_tric_prior"] = fp_terms(STP_T, "STP (TRICERATOPS prior, log P >= 3.4)", 3.4)
OUT["STP_all"] = fp_terms(STP_T, "STP (log P >= 1)", LP_MIN)


def fp_nbody(label, key, kind, nfp, wts=("", "_lc", "_lcs")):
    for wt in wts:
        fp_nbody_w(label, key, kind, nfp, wt)


def fp_nbody_w(label, key, kind, nfp, wt):
    K_ = KEEP[label]; o = OUT[key]; p = K_["pars"]
    Wb = {"": K_["W0"], "_lc": K_["WL"], "_lcs": K_["WLS"]}[wt]
    Lu0 = np.exp(-0.5 * np.clip(K_["dch"], -50, 700)); Lc0 = np.exp(-0.5 * np.clip(K_["dch"], 0, 700))
    info = {}
    for which, b in (("E0", Wb * K_["sr"]), ("E_orb", Wb * K_["sr"] * K_["pdx"]["n_nodr2"])):
        if b.sum() <= 0:       # integral is exactly zero: nothing to correct
            info[which] = "no support"
            for kl in ("", "_KL"):
                for tl in ("", "_clipped"):
                    if which == "E0":
                        o[f"E0{kl}{wt}{tl}_nb"] = o[f"E0{kl}{wt}{tl}"]
                    else:
                        for d in DEFS:
                            o[d][f"E_orb{kl}{wt}{tl}_nb"] = o[d][f"E_orb{kl}{wt}{tl}"]
            continue
        k = rng.choice(len(b), nfp, p=b / b.sum())
        t1 = time.time()
        dc, Lu, Lc, bad = nb_L(kind, p["m_a"][k], p["m_b"][k], np.full(len(k), M_F), p["Py"][k], p["e"][k], p["w"][k], p["Om"][k], p["inc"][k],
                               p["ph"][k], p["Om_in"][k])
        info[which] = dict(n=len(k), n_bad=bad, s=time.time() - t1, survival_nb=float(Lu.mean()), survival_lt=float(Lu0[k].mean()))
        for kl, fk in (("", 1.0), ("_KL", K_["kl"][k].astype(float))):
            for tl, Ln, Lo in (("", Lu, Lu0[k]), ("_clipped", Lc, Lc0[k])):
                if which == "E0":
                    o[f"E0{kl}{wt}{tl}_nb"] = o[f"E0{kl}{wt}{tl}"] * ratio(fk * Ln, fk * Lo)
                else:
                    for d in DEFS:
                        r_ = K_["pdx"][d][k] / K_["pdx"]["n_nodr2"][k]
                        o[d][f"E_orb{kl}{wt}{tl}_nb"] = o[d][f"E_orb{kl}{wt}{tl}"] * ratio(fk * r_ * Ln, fk * r_ * Lo)
    o["nbody" + wt] = info
    print(f"N-body {label} [{wt or 'feasible'}]:", json.dumps(info), "E0 %.3g -> %.3g; E_orb(n11) %.3g -> %.3g" % (
        o["E0" + wt], o["E0" + wt + "_nb"], o["n11"]["E_orb" + wt], o["n11"].get("E_orb" + wt + "_nb", float("nan"))), flush=True)


fp_nbody("SEB", "SEB", "SEB", NNB["FP"], wts=("",))
fp_nbody("SEB_lc", "SEB_lc", "SEB", NNB["FP"], wts=("",))
fp_nbody("SEB_lcs", "SEB_lcs", "SEB", NNB["FP"], wts=("",))
fp_nbody("STP (TRICERATOPS prior, log P >= 3.4)", "STP_tric_prior", "STP", int(NNB["FP"] * 0.7), wts=("",))
S_ = OUT["STP_tric_prior"]   # STP: no pair light curve, so every weighting equals the feasible one
for wt in ("_lc", "_lcs"):
    for base in ("E0", "E0_KL"):
        for tl in ("", "_clipped"):
            S_[f"{base}{wt}{tl}"] = S_[f"{base}{tl}"]; S_[f"{base}{wt}{tl}_nb"] = S_[f"{base}{tl}_nb"]
    for d in DEFS:
        for base in ("E_orb", "E_orb_KL"):
            for tl in ("", "_clipped"):
                S_[d][f"{base}{wt}{tl}"] = S_[d][f"{base}{tl}"]; S_[d][f"{base}{wt}{tl}_nb"] = S_[d][f"{base}{tl}_nb"]
OUT["runtime_s"] = time.time() - T_START
json.dump(OUT, open(f"{PROJ}/results/scenario_v31_317801367_s{SEED}.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("written; runtime %.0f s" % OUT["runtime_s"])
