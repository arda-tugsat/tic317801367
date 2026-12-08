"""Joint probabilities for the transit of TIC 317801367, paper v3.2 (joint_v31 + Mythos v3.1 review + TRICERATOPS dilution fix).

Model as joint_v31 (W_X = s_X C_X P(D,T,S|X)). Changes:
  * TRICERATOPS scores from tric_v32 (deblended light curve, dilution_corrected=True; the v1-v3.1 runs fitted the M-dwarf-
    diluted 8.6e-3 transit as if undiluted). rho_TP evaluated at the radius those runs fit.
  * secondary-eclipse terms from seb_factor_v32 for BOTH classes with a secondary (bound pair: factor F; low-mass star on F:
    occultation ratio O), exact phase, scan depth recovery from raw-data injections, TRICERATOPS' own cuts; every variant
    paired across the two classes (review M-A..M-D).
  * TRICERATOPS' target-eclipse scenarios (EB, EBx2P, PEB, PEBx2P, DEB: the F star eclipsed by a star) were summed into
    'minor' and so counted as NOT on the F star (v3-v3.1). They are eclipses of the F star by a star, i.e. the same
    configuration as the VLMS class (which models it with age-matched isochrones and the occultation scan), so they are
    dropped from the baseline (no double counting) and kept as a variant in which they are added as an extra on-F class.
    Only the background scenarios (BTP, BEB, BEBx2P) remain in 'minor' (not on F).
  * (r_ctl, phi) marginalised with 4000 draws. With K_f = K_q fixed, every population sum is linear in the per-draw scalars
    X = K_d eta, Y = eps, Z = K_d, so sums over draws are exact and cheap, and each draw's evidence is available: the
    posterior of P(real) conditional on (r_ctl, phi) is reported (review M-E).
Writes results/joint_v32_317801367.json
"""
import glob, json, os
import numpy as np
from scipy.special import logsumexp
from scipy.stats import beta as Beta

PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
FILES = sorted(glob.glob(os.environ.get("JV32_SC", f"{PROJ}/results/scenario_v31_317801367_s*.json")))
SCS = [json.load(open(f)) for f in FILES]
NJ = json.load(open(f"{PROJ}/results/nature_v3_317801367.json"))
NZ = np.load(f"{PROJ}/results/nature_v3_draws.npz")
SF = json.load(open(f"{PROJ}/results/secfactor_v32_317801367.json"))
rng = np.random.default_rng(32)
NDRAW = int(os.environ.get("JV32_NDRAW", "4000"))
print("scenario seeds:", [os.path.basename(f) for f in FILES])


def avg_tree(trees):
    t0 = trees[0]
    if isinstance(t0, dict):
        return {k: avg_tree([t[k] for t in trees]) for k in t0 if all(isinstance(t, dict) and k in t for t in trees)}
    if isinstance(t0, (int, float)) and not isinstance(t0, bool):
        if all(t == t0 for t in trees):
            return t0
        return float(np.mean([float(t) for t in trees]))
    if isinstance(t0, list) and t0 and all(isinstance(x, (int, float)) for x in t0) and all(isinstance(t, list) and len(t) == len(t0) for t in trees):
        return np.mean(np.array(trees, float), 0).tolist()
    return t0


SCA = avg_tree(SCS) if len(SCS) > 1 else SCS[0]
KQ = SCA["priors"]["K_q"]

# ---------------------------------------------------------------- TRICERATOPS
KEYS = ["TP", "PTP", "DTP", "STP", "SEB", "SEBx2P", "EB", "EBx2P", "PEB", "PEBx2P", "DEB", "DEBx2P", "BTP", "BEB", "BEBx2P"]
IX = {s: i for i, s in enumerate(KEYS)}


def load_runs(fn):
    d = json.load(open(f"{PROJ}/results/{fn}"))
    r = d["runs"]
    lnz = np.array([[x.get(f"lnZ_{s}") if x.get(f"lnZ_{s}") is not None else -np.inf for s in KEYS] for x in r])
    p = np.array([[x.get(f"p_{s}", 0.0) for s in KEYS] for x in r])
    return d, r, lnz, p


def pooled_scores(lnz):
    z = logsumexp(lnz, axis=0) - np.log(len(lnz)); return np.exp(z - logsumexp(z))


V32, runs32, LNZ, P32 = load_runs("tricA_317801367_v32.json")
_, runs31, LNZ31, P31 = load_runs("tricA_317801367_v31.json")
S_POOL = pooled_scores(LNZ)
TP_RP = float(np.median([r["best_TP"]["R_p"] for r in runs32 if "best_TP" in r]))
fpp_t = lambda p: 1 - (p[..., IX["TP"]] + p[..., IX["PTP"]] + p[..., IX["DTP"]]) / p.sum(-1)
TRIC = dict(n_runs=len(runs32), depth=V32["observed_depth"], flux_err=V32["flux_err"], TP_Rp_median=TP_RP,
            TP_Rp_16_84=np.percentile([r["best_TP"]["R_p"] for r in runs32], [16, 84]).tolist(),
            SEB_best_Ms=np.percentile([r["best_SEB"]["M_s"] for r in runs32 if "best_SEB" in r], [16, 50, 84]).tolist(),
            SEB_best_MEB=np.percentile([r["best_SEB"]["M_EB"] for r in runs32 if "best_SEB" in r], [16, 50, 84]).tolist(),
            FPP_all=[float(np.mean([r["FPP"] for r in runs32])), float(np.std([r["FPP"] for r in runs32]))],
            NFPP=[float(np.mean([r["NFPP"] for r in runs32])), float(np.std([r["NFPP"] for r in runs32]))],
            fpp_target_perrun=dict(mean=float(fpp_t(P32).mean()), sd=float(fpp_t(P32).std()), median=float(np.median(fpp_t(P32))),
                                   p16_84=np.percentile(fpp_t(P32), [16, 84]).tolist()),
            fpp_target_pooled_evidence=float(fpp_t(S_POOL)), fpp_target_v31_pooled=float(fpp_t(pooled_scores(LNZ31))),
            scores_pooled={s: float(S_POOL[IX[s]]) for s in KEYS})
print("TRICERATOPS v3.2:", json.dumps({k: v for k, v in TRIC.items() if k != "scores_pooled"}))

# ---------------------------------------------------------------- conversion factors
from triceratops.priors import lnprior_bound_EB, lnprior_bound_TP  # noqa: E402

M_F, PLX = 1.29, 1.3414 + 0.0379
lm = np.log10(M_F)
F1 = 0.020 + 0.04 * lm + 0.07 * lm ** 2; F2 = 0.039 + 0.07 * lm + 0.01 * lm ** 2; F3 = 0.078 - 0.05 * lm + 0.04 * lm ** 2; AL, DL = 0.018, 0.7


def f_logP(x):
    x = np.asarray(x, float); f = np.zeros_like(x)
    m = (x >= 1) & (x < 2); f[m] = F1 + (F2 - F1 - AL * DL) * (x[m] - 1)
    m = (x >= 2) & (x < 3.4); f[m] = F2 + AL * (x[m] - 2.7)
    m = (x >= 3.4) & (x < 5.5); f[m] = AL * DL + F2 + (F3 - F2 - AL * DL) * (x[m] - 3.4) / 2.1
    m = (x >= 5.5) & (x < 8); f[m] = F3 * np.exp(-0.3 * (x[m] - 5.5))
    return f


LPM = SCA["priors"]["LP_MAX"]
xg = np.linspace(1, LPM, 20001); xg2 = np.linspace(3.4, LPM, 20001)
fc_corr, fc_corr34 = np.trapz(f_logP(xg), xg), np.trapz(f_logP(xg2), xg2)
fc_tric = float(np.exp(lnprior_bound_EB(M_F, PLX, np.array([2.2]))[0])); fc_tric34 = float(np.exp(lnprior_bound_TP(M_F, PLX, np.array([2.2]))[0]))
FN_SEB, FN_STP = fc_corr / fc_tric, fc_corr34 / fc_tric34
RHO0 = NJ["tric_rp_density_per_RE_at_obs"]
RHO_TP = RHO0 * (15.24 / TP_RP) ** 0.5
REB_USED = 0.020 * (0.65 + 0.35 * 0.8) * SCA["priors"]["K_q_close"]
R_EB_F = (0.020 + 0.04 * lm + 0.07 * lm ** 2) * SCA["priors"]["K_q_close"]
OCC_NAT = NJ["VLMS"]["infl1.6_ecc"]["occ_ratio"]
CONV = dict(fcomp_corrected=fc_corr, fcomp_tric=fc_tric, fnorm_SEB=FN_SEB, fnorm_STP=FN_STP, rho_TP=RHO_TP, rho_TP_at_15p24=RHO0,
            rho_ratio=RHO_TP / RHO0, REB_used=REB_USED, occ_nature=OCC_NAT)
print("conversions:", json.dumps(CONV))
W_ALL = {k[:-3]: NZ[k] for k in NZ.files if k.endswith("__w")}; REB_ALL = {k[:-5]: NZ[k] for k in NZ.files if k.endswith("__reb")}
FAM_A = float(W_ALL["familyA"][:, 2].mean() / W_ALL["baseline"][:, 2].mean())


def coeffs(SC, d="n11", timing="_nb", seb="lcs", nature="baseline", cond=None, nss_eta=1.0, sec="baseline", corr=True, Kf=None, secfree=False):
    """Coefficient sums cX, cY, cZ per weight key (population sums for K_d eta = eps = K_d = 1), plus per-rate-draw arrays."""
    ON = SC["on_F"]; Kf = KQ if Kf is None else Kf
    W = W_ALL[nature].copy(); REB = REB_ALL[nature]; nd = len(W)
    sv = SF["variants"][sec]
    occ_nat = NJ["VLMS"][{"vlms_infl0": "infl0_ecc", "vlms_infl5": "infl5_ecc"}.get(nature, "infl1.6_ecc")]["occ_ratio"]
    if secfree:     # ignore the secondary-eclipse data for both classes
        W[:, 2] = W[:, 2] / occ_nat; secf = 1.0; rate = SC["SEB_pool"]["rate_lc"]; sebkey = "SEB_lc"
    else:
        occ_new = SF["vlms_inflation"][nature] if (nature in SF["vlms_inflation"] and sec == "baseline") else sv["VLMS"]["occ_ratio"]
        W[:, 2] = W[:, 2] * occ_new / occ_nat
        secf, rate = sv["SEB"]["factor"], sv["SEB"]["rate_lcs"]
        sebkey = {"lcs": "SEB_lcs", "lc": "SEB_lc", "feasible": "SEB"}[seb]
    if seb == "feasible":
        secf, rate = 1.0, SC["SEB"]["lc"]["rate_feasible"]
    seb_scale = (rate / REB_USED * FN_SEB) if corr else 1.0
    if nature == "familyA":
        seb_scale *= FAM_A
    stp_scale = FN_STP if corr else 1.0
    Cc = W / (RHO_TP if corr else RHO0); Cseb = REB * seb_scale; Cgp = Cc[:, 0]
    Bt = 10 ** rng.uniform(np.log10(0.5), np.log10(2.0), nd)
    I_pl, I_gp = ON[d]["I_plain" + timing], ON[d]["I_GP" + timing]
    J_pl, J_gp = ON["J_plain" + timing], ON["J_GP" + timing]
    N_pl, N_gp, F_TOT = ON["f_tot"], ON["N_GP"], ON["f_tot"]
    SB, STP = SC[sebkey], SC["STP_tric_prior"]
    Es, E0s = SB[d]["E_orb" + timing] * secf, SB["E0" + timing] * secf
    Et, E0t = STP[d]["E_orb" + timing], STP["E0" + timing]
    p0 = max(1 - Kf * F_TOT, 0.0); NG = p0 + Kf * N_gp; NB = p0 + Kf * Bt * N_pl
    kx = 0.0 if cond == "artefact" else 1.0; ky = 0.0 if cond == "real" else 1.0
    A = dict(GP=Cc[:, 0] * Kf * I_gp * nss_eta / NG * kx, BD=Cc[:, 1] * Kf * Bt * I_pl * nss_eta / NB * kx, VL=Cc[:, 2] * Kf * Bt * I_pl * nss_eta / NB * kx)
    B = dict(GP=Cc[:, 0] * (p0 + Kf * J_gp) / NG * ky, BD=Cc[:, 1] * (p0 + Kf * Bt * J_pl) / NB * ky, VL=Cc[:, 2] * (p0 + Kf * Bt * J_pl) / NB * ky)
    gY, gZ = (p0 + Kf * J_pl) / (p0 + Kf * N_pl), Kf * I_pl / (p0 + Kf * N_pl)      # Pgen = gY Y + gZ Z
    c = {}
    for nm in ("GP", "BD", "VL"):
        c["on_o_" + nm] = (A[nm].sum(), 0.0, 0.0); c["on_n_" + nm] = (0.0, B[nm].sum(), 0.0)
    c["seb_o"] = (Cseb.sum() * Kf * Es * nss_eta * kx, 0.0, 0.0); c["seb_n"] = (0.0, Cseb.sum() * Kf * E0s * ky, 0.0)
    c["stp_o"] = (Cgp.sum() * stp_scale * Kf * Et * nss_eta * kx, 0.0, 0.0); c["stp_n"] = (0.0, Cgp.sum() * stp_scale * Kf * E0t * ky, 0.0)
    c["eb"] = (0.0, nd * R_EB_F * gY, nd * R_EB_F * gZ); c["btp"] = (0.0, Cgp.sum() * gY, Cgp.sum() * gZ)
    perA = np.column_stack([A["GP"], A["BD"], A["VL"]]); perB = np.column_stack([B["GP"], B["BD"], B["VL"]])
    sebA, sebB = Cseb * Kf * Es * nss_eta * kx, Cseb * Kf * E0s * ky
    return c, (perA, perB, sebA, sebB)


def U_of(c, X, Y, Z):
    return {k: v[0] * X + v[1] * Y + v[2] * Z for k, v in c.items()}


TGT_EB, BG_EB = ("EB", "EBx2P", "PEB", "PEBx2P", "DEB", "DEBx2P"), ("BEB", "BEBx2P")


def probs(U, s, tgt_eb=False):
    A0 = s[IX["TP"]] + s[IX["DTP"]]; ps = s[IX["SEB"]] + s[IX["SEBx2P"]]
    ebt = sum(s[IX[k]] for k in TGT_EB); ebg = sum(s[IX[k]] for k in BG_EB)
    w = dict(GP=A0 * (U["on_o_GP"] + U["on_n_GP"]), BD=A0 * (U["on_o_BD"] + U["on_n_BD"]), VLMS=A0 * (U["on_o_VL"] + U["on_n_VL"]),
             SEB=ps * (U["seb_o"] + U["seb_n"]), STP=s[IX["STP"]] * (U["stp_o"] + U["stp_n"]), minor=ebg * U["eb"] + s[IX["BTP"]] * U["btp"],
             EBF=(ebt * U["eb"]) if tgt_eb else 0.0 * U["eb"])
    tot = sum(w.values())
    o = {k: v / tot for k, v in w.items()}
    o["onF"] = o["GP"] + o["BD"] + o["VLMS"] + o["EBF"]; o["FPP"] = 1 - o["onF"]
    o["real"] = (A0 * (U["on_o_GP"] + U["on_o_BD"] + U["on_o_VL"]) + ps * U["seb_o"] + s[IX["STP"]] * U["stp_o"]) / tot
    o["_tot"] = tot
    return o


def draws(SC, d, mode, phi=None, n=NDRAW):
    c = SC["control"][d] if d in SC["control"] else SC["control"]["n11"]; r_sim = SC["on_F"][d]["r_sim_generic"]
    if mode == "marg":
        rc = Beta.rvs(c["k"] + 0.5, c["n"] - c["k"] + 0.5, size=n, random_state=rng)
        pm = np.minimum(1.0, KQ * r_sim / rc); ph = pm + (1 - pm) * rng.random(n)
    else:
        rc = np.array([c["rate"]]); pm = np.minimum(1.0, KQ * r_sim / rc)
        ph = pm if phi is None else np.clip(np.full(1, phi), pm, 1.0)
    return rc, ph, r_sim, c


def case(SC=None, d="n11", mode="marg", phi=None, s=None, astrometry=True, nss=False, split="det", tgt_eb=False, **kw):
    SC = SCA if SC is None else SC
    s = S_POOL if s is None else s
    rc, ph, r_sim, cc = draws(SC, d, mode, phi)
    if split == "freq":       # K_f = phi r_ctl / r_sim, K_d = 1 (single fixed draw only)
        Kf = float(ph[0] * rc[0] / r_sim); Kd = np.ones(1); eps = (1 - ph) * rc
    else:
        Kf = None; Kd = ph * rc / (r_sim * KQ); eps = (1 - ph) * rc
    if not astrometry:
        Kd, eps = np.zeros_like(Kd), np.ones_like(eps)
    eta = np.maximum(0.0, 1 - (cc["k_nss"] / cc["k"]) / ph) if nss else np.ones_like(ph)
    cf, (perA, perB, sebA, sebB) = coeffs(SC, d=d, Kf=Kf, **kw)
    X, Y, Z = Kd * eta, eps, Kd
    o = probs(U_of(cf, X.sum(), Y.sum(), Z.sum()), s, tgt_eb)
    A0 = s[IX["TP"]] + s[IX["DTP"]]; ps = s[IX["SEB"]] + s[IX["SEBx2P"]]
    per = A0 * (perA * X.sum() + perB * Y.sum()); tp = per.sum(1) + ps * (sebA * X.sum() + sebB * Y.sum())
    for j, nm in enumerate(("GP", "BD", "VLMS")):
        o["range_" + nm] = np.percentile(per[:, j] / tp, [16, 84]).tolist()
    o["given_onF"] = {k: o[k] / o["onF"] for k in ("GP", "BD", "VLMS")}
    if len(X) > 1:   # per-draw posterior (evidence-weighted) of the conditional probabilities
        pd_ = [probs(U_of(cf, X[i], Y[i], Z[i]), s, tgt_eb) for i in range(len(X))]
        wts = np.array([p["_tot"] for p in pd_]); wts = wts / wts.sum()
        q = lambda v: np.interp([0.16, 0.5, 0.84], np.cumsum(wts[np.argsort(v)]), np.sort(v)).tolist()
        rv = np.array([p["real"] for p in pd_]); gv = np.array([p["GP"] for p in pd_])
        o["real_cond_q"] = q(rv); o["GP_cond_q"] = q(gv); o["real_unweighted"] = float(rv.mean())
        o["phi_post_mean"] = float(np.sum(wts * ph)); o["phi_prior_mean"] = float(ph.mean())
        o["rctl_post_mean"] = float(np.sum(wts * rc)); o["rctl_prior_mean"] = float(rc.mean())
        o["BF_phimin_vs_1"] = None
    o.pop("_tot", None)
    return o


def show(lab, o):
    print("%-48s onF %.3f notF %.3f | real %.2f | GP %.3f BD %.3f VLMS %.3f EBF %.3f | SEB %.3f STP %.4f bg %.4f" % (
        lab, o["onF"], o["FPP"], o["real"], o["GP"], o["BD"], o["VLMS"], o["EBF"], o["SEB"], o["STP"], o["minor"]))


R = {}
base = case(); R["baseline"] = base; show("baseline", base)
print("   P(real) conditional on (r_ctl, phi) 16/50/84:", np.round(base["real_cond_q"], 2).tolist(), "| unweighted", round(base["real_unweighted"], 3),
      "| <phi> prior %.3f post %.3f | <r_ctl> prior %.5f post %.5f" % (base["phi_prior_mean"], base["phi_post_mean"], base["rctl_prior_mean"], base["rctl_post_mean"]))
for d in ("n11_s075", "n11_s125"):
    for S_ in SCS + [SCA]:
        S_["control"][d] = S_["control"]["n11"]
CASES = {
    "phi = phi_min": dict(mode="fix"), "phi = 0.9": dict(mode="fix", phi=0.9), "phi = 1": dict(mode="fix", phi=1.0),
    "D: DR2 RUWE<1.2": dict(d="n12"), "D: DR2 RUWE<1.2, phi_min": dict(d="n12", mode="fix"),
    "D: no DR2 condition": dict(d="n_nodr2"), "D: no DR2 condition, phi_min": dict(d="n_nodr2", mode="fix"),
    "DR2 sigma x0.75": dict(d="n11_s075"), "DR2 sigma x1.25": dict(d="n11_s125"),
    "timing: light travel only": dict(timing=""), "timing: no reward": dict(timing="_clipped_nb"),
    "no DR3 orbital solution required": dict(nss=True), "companion-rate correction as frequency": dict(split="freq", mode="fix", phi=1.0),
    "e: MDS17 eta(P)": dict(sec="e: MDS17 eta(P)"), "e: uniform": dict(sec="e: uniform"), "e: circular": dict(sec="e: circular"),
    "band ratio 1": dict(sec="band ratio 1"), "no depth-recovery correction": dict(sec="no depth-recovery correction"),
    "recovery: worst phase": dict(sec="recovery: worst phase"), "no TRICERATOPS cuts": dict(sec="no TRICERATOPS cuts"),
    "L_s capped at 1": dict(sec="L_s capped at 1"), "secondary factor: second seed": dict(sec="seed 2"),
    "SEB orbit integrals: light-curve pairs": dict(seb="lc"),
    "ignore secondary-eclipse data": dict(secfree=True), "SEB pairs: depth-feasible (v3)": dict(seb="feasible", secfree=True),
    "no rate/normalisation corrections": dict(corr=False),
    "GP rate Santerne 10-17 d": dict(nature="gp_santerne"), "GP rate Fressin": dict(nature="gp_fressin"), "class prior family A (symmetric)": dict(nature="familyA"),
    "no metallicity factor": dict(nature="no_metal"), "[Fe/H] -0.62 (uncalibrated)": dict(nature="feh_m0.62_uncal"),
    "VLMS no inflation": dict(nature="vlms_infl0"), "VLMS 5% inflation": dict(nature="vlms_infl5"),
    "BD radii from ATMO": dict(nature="bd_atmo"), "GP radii: P > 8 d sample": dict(nature="gp_radius_P_gt_8d"),
    "if anomaly is orbital": dict(cond="real"), "if anomaly is an artefact": dict(cond="artefact"), "no astrometry": dict(astrometry=False),
    "TRICERATOPS target-eclipse scenarios added (on F)": dict(tgt_eb=True),
    "TRICERATOPS: per-run probabilities averaged": dict(s=P32.mean(0)), "TRICERATOPS: diluted light curve (v3.1 runs)": dict(s=pooled_scores(LNZ31)),
}
for k, kw in CASES.items():
    R[k] = case(**kw); show(k, R[k])
SEEDS = []
for f, S_ in zip(FILES, SCS):
    o = case(SC=S_); SEEDS.append(dict(file=os.path.basename(f), **{k: o[k] for k in ("onF", "FPP", "real", "GP", "BD", "VLMS", "SEB")})); show("seed " + os.path.basename(f), o)
cfb, _ = coeffs(SCA)
rcb, phb, r_simb, _ = draws(SCA, "n11", "marg")
Xb = (phb * rcb / (r_simb * KQ)).sum(); Yb = ((1 - phb) * rcb).sum()
Ub = U_of(cfb, Xb, Yb, Xb)
bs = []
for _ in range(2000):
    kk = rng.integers(0, len(LNZ), len(LNZ)); bs.append(probs(Ub, pooled_scores(LNZ[kk])))
BOOT = {q: np.percentile([b[q] for b in bs], [16, 50, 84]).tolist() for q in ("onF", "FPP", "real", "GP", "BD", "VLMS", "SEB")}
TRIC["scores_target_eb_sum"] = float(sum(S_POOL[IX[k]] for k in TGT_EB)); TRIC["scores_background_sum"] = float(sum(S_POOL[IX[k]] for k in BG_EB + ("BTP",)))
print("bootstrap over TRICERATOPS runs (16/50/84):", json.dumps({k: np.round(v, 3).tolist() for k, v in BOOT.items()}))
EXCL = {"if anomaly is orbital", "if anomaly is an artefact", "no astrometry", "SEB pairs: depth-feasible (v3)", "no rate/normalisation corrections",
        "TRICERATOPS: diluted light curve (v3.1 runs)", "ignore secondary-eclipse data", "e: circular"}
ALT = [k for k in CASES if k not in EXCL]
RANGE = {q: [min([base[q]] + [R[k][q] for k in ALT]), max([base[q]] + [R[k][q] for k in ALT])] for q in ("onF", "FPP", "real", "GP", "BD", "VLMS", "SEB")}
print("range over alternatives:", json.dumps({k: np.round(v, 3).tolist() for k, v in RANGE.items()}))
OUT = dict(files=[os.path.basename(f) for f in FILES], seeds=SEEDS, tric=TRIC, conversions=CONV, family_A_factor=FAM_A, cases=R, bootstrap_tric=BOOT, range_alternatives=RANGE, alt_cases=ALT,
           excluded_from_range=sorted(EXCL), ndraw=NDRAW,
           calib={d: dict(k=SCA["control"][d]["k"], n=SCA["control"][d]["n"], r_ctl=SCA["control"][d]["rate"],
                          r_ctl_68=Beta.ppf([0.16, 0.84], SCA["control"][d]["k"] + 0.5, SCA["control"][d]["n"] - SCA["control"][d]["k"] + 0.5).tolist(),
                          r_sim=SCA["on_F"][d]["r_sim_generic"], phi_min=min(1, KQ * SCA["on_F"][d]["r_sim_generic"] / SCA["control"][d]["rate"]))
                  for d in ("n11", "n12", "n_nodr2")})
json.dump(OUT, open(os.environ.get("JV32_OUT", f"{PROJ}/results/joint_v32_317801367.json"), "w"), indent=1, default=float)
print("written")
