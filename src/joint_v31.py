"""Joint probabilities for the transit of TIC 317801367, paper v3.1 (fixes from the Mythos v3 methods audit).

Same model as joint_v3.py:  W_X = s_X x C_X x P(D, T, S | X), with these changes
  C1  the orbital fraction phi is marginalised: r_ctl ~ Beta(k + 1/2, n - k + 1/2) from the controls, phi ~ U(phi_min(r_ctl), 1);
      probabilities are ratios of sums over (r_ctl, phi) and over the occurrence-rate draws, i.e. the target's own data weight
      them (evidence-weighted). The edges phi = phi_min and phi = 1 are reported as sensitivity cases.
  M1  SEB integrals over the pairs that reproduce the light curve (scenario_v31 'SEB_lcs': resampled in proportion to the
      light-curve likelihood x the secondary-eclipse likelihood, times the pool's secondary-eclipse factor).
  M2  (a) close-binary rate of the eclipsing pair at its own mass (light-curve weighted mean of F1(M1) K(M1));
      (b) TRICERATOPS' companion frequency inside s_SEB and s_STP replaced by the corrected MDS17 integral;
      (c) rho_TP evaluated at the planet radius TRICERATOPS actually fits (median of the best TP samples, power law R^-0.5).
  M3  TRICERATOPS re-run with the adopted host parameters (tric_v31.py).
  M4  scenario integrals averaged over independent seeds; the seed-to-seed spread is reported.
  M5  the Kozai-Lidov variant is dropped.   M6  'family A' scales the SEB rate by the same factor as the on-F VLMS rate.
  M7  TRICERATOPS runs pooled by averaging evidences exp(lnZ) (per-run normalised probabilities averaged as a variant).
  m1  all occurrence-rate draws are used.
Linear structure: every weight is (TRICERATOPS score) x (population sum), so the population sums are computed once per case
and any pooling of runs / bootstrap costs nothing.  Writes results/joint_v31_317801367.json
"""
import glob, json, os
import numpy as np
from scipy.special import logsumexp
from scipy.stats import beta as Beta

PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
FILES = sorted(glob.glob(os.environ.get("JV31_SC", f"{PROJ}/results/scenario_v31_317801367_s*.json")))
REGRESSION = os.environ.get("JV31_REGRESSION") == "1"
SCS = [json.load(open(f)) for f in FILES]
NJ = json.load(open(f"{PROJ}/results/nature_v3_317801367.json"))
NZ = np.load(f"{PROJ}/results/nature_v3_draws.npz")
rng = np.random.default_rng(311)
print("scenario seeds:", [os.path.basename(f) for f in FILES])


def avg_tree(trees):
    """Average numeric leaves of identically structured dicts (lists of numbers averaged element-wise)."""
    t0 = trees[0]
    if isinstance(t0, dict):
        return {k: avg_tree([t[k] for t in trees]) for k in t0 if all(isinstance(t, dict) and k in t for t in trees)}
    if isinstance(t0, (int, float)) and not isinstance(t0, bool):
        if all(t == t0 for t in trees):      # identical in every seed (counts, inputs): keep the value and its type
            return t0
        return float(np.mean([float(t) for t in trees]))
    return t0


SCA = avg_tree(SCS) if len(SCS) > 1 else SCS[0]
KQ = SCA["priors"]["K_q"]

# ---------------------------------------------------------------- TRICERATOPS
KEYS = ["TP", "PTP", "DTP", "STP", "SEB", "SEBx2P", "EB", "EBx2P", "PEB", "PEBx2P", "DEB", "BTP", "BEB", "BEBx2P"]
V31 = json.load(open(f"{PROJ}/results/tricA_317801367_v31.json"))
runs31 = V31["runs"]
LNZ = np.array([[r.get(f"lnZ_{s}") if r.get(f"lnZ_{s}") is not None else -np.inf for s in KEYS] for r in runs31])
P31 = np.array([[r.get(f"p_{s}", 0.0) for s in KEYS] for r in runs31])
runs_v3 = json.load(open(f"{PROJ}/results/tricA_317801367.json"))["runs"] + json.load(open(f"{PROJ}/results/tricA_317801367_more.json"))["runs"]
P3 = np.array([[r.get(f"p_{s}", 0.0) for s in KEYS] for r in runs_v3])
IX = {s: i for i, s in enumerate(KEYS)}


def pooled_scores(lnz):
    z = logsumexp(lnz, axis=0) - np.log(len(lnz)); return np.exp(z - logsumexp(z))


S_POOL = pooled_scores(LNZ)
TP_RP = float(np.median([r["best_TP"]["R_p"] for r in runs31 if "best_TP" in r]))
fpp_t = lambda p: 1 - (p[..., IX["TP"]] + p[..., IX["PTP"]] + p[..., IX["DTP"]]) / p.sum(-1)
TRIC = dict(n_runs=len(runs31), host_tic=V31["host_tic"], host_adopted=V31["host_adopted"], TP_Rp_median=TP_RP,
            FPP_all=[float(np.mean([r["FPP"] for r in runs31])), float(np.std([r["FPP"] for r in runs31]))],
            NFPP=[float(np.mean([r["NFPP"] for r in runs31])), float(np.std([r["NFPP"] for r in runs31]))],
            fpp_target_perrun=dict(mean=float(fpp_t(P31).mean()), sd=float(fpp_t(P31).std()), median=float(np.median(fpp_t(P31))),
                                   p16_84=np.percentile(fpp_t(P31), [16, 84]).tolist()),
            fpp_target_pooled_evidence=float(fpp_t(S_POOL)), fpp_target_v3_runs=float(fpp_t(P3).mean()),
            scores_pooled={s: float(S_POOL[IX[s]]) for s in KEYS})
print("TRICERATOPS v3.1:", json.dumps(TRIC))

# ---------------------------------------------------------------- conversion factors (M2)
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
RHO_TP = NJ["tric_rp_density_per_RE_at_obs"] * (15.24 / TP_RP) ** 0.5
REB_USED = 0.020 * (0.65 + 0.35 * 0.8) * SCA["priors"]["K_q_close"]       # nature_v3 R_EB_COMP before metallicity / scatter
R_EB_F = (0.020 + 0.04 * lm + 0.07 * lm ** 2) * SCA["priors"]["K_q_close"]
CONV = dict(fcomp_corrected=fc_corr, fcomp_tric=fc_tric, fnorm_SEB=FN_SEB, fcomp_corrected_34=fc_corr34, fcomp_tric_34=fc_tric34, fnorm_STP=FN_STP,
            rho_TP=RHO_TP, rho_TP_at_15p24=NJ["tric_rp_density_per_RE_at_obs"], REB_used=REB_USED,
            pool={k: SCA["SEB_pool"][k] for k in ("sec_factor", "rate_prior", "rate_lc", "rate_lcs", "n_eff_lc", "n_eff_lcs", "M1_lcs", "M2_lcs", "dsec_ppm_lc")}
            if "SEB_pool" in SCA else None)
print("conversions:", json.dumps(CONV))
EL = json.load(open(f"{PROJ}/results/seb_elaw_variants_317801367.json"))
W_ALL = {k[:-3]: NZ[k] for k in NZ.files if k.endswith("__w")}; REB_ALL = {k[:-5]: NZ[k] for k in NZ.files if k.endswith("__reb")}
FAM_A = float(W_ALL["familyA"][:, 2].mean() / W_ALL["baseline"][:, 2].mean())


def components(SC, d="n11", phis=None, rctls=None, timing="_nb", seb="lcs", nature="baseline", astrometry=True, nss=False,
               cond=None, split="det", corr=True, elaw=None):
    """Population sums U (per unit TRICERATOPS score) for each hypothesis, summed over (r_ctl, phi) draws and rate draws.
    Returns dict of scalars plus per-rate-draw arrays for the prior-driven spread."""
    ON = SC["on_F"]; c = SC["control"][d] if d in SC["control"] else SC["control"]["n11"]
    r_sim = ON[d]["r_sim_generic"]
    if rctls is None:
        rctls = np.array([c["rate"]])
    phis_ = []
    for i, rc in enumerate(rctls):
        pm = min(1.0, KQ * r_sim / rc)
        phis_.append(pm if phis is None else (phis[i] if np.ndim(phis) else max(min(phis, 1.0), pm)))
    W = W_ALL[nature]; REB = REB_ALL[nature]; nd = len(W)
    Bt = 10 ** rng.uniform(np.log10(0.5), np.log10(2.0), nd)
    sebkey = {"lcs": "SEB_lcs", "lc": "SEB_lc", "feasible": "SEB"}[seb]
    SB, STP = SC[sebkey], SC["STP_tric_prior"]
    secf = SC["SEB_pool"]["sec_factor"] if seb == "lcs" else 1.0
    if elaw is not None:   # other inner-pair eccentricity law: rescale the secondary-eclipse factor (seb_elaw_variants.py)
        secf *= EL[elaw]["sec_factor"] / EL["tric"]["sec_factor"]
    if corr:
        rate = {"lcs": SC["SEB_pool"]["rate_lcs"], "lc": SC["SEB_pool"]["rate_lc"], "feasible": SC["SEB"]["lc"]["rate_feasible"]}[seb]
        seb_scale = rate / REB_USED * FN_SEB
    else:
        seb_scale = 1.0
    if nature == "familyA":
        seb_scale *= FAM_A
    stp_scale = FN_STP if corr else 1.0
    Cc = W / (RHO_TP if corr else NJ["tric_rp_density_per_RE_at_obs"])
    Cseb = REB * seb_scale; Cgp = Cc[:, 0]
    I_pl, I_gp = ON[d]["I_plain" + timing], ON[d]["I_GP" + timing]
    J_pl, J_gp = ON["J_plain" + timing], ON["J_GP" + timing]
    N_pl, N_gp, F_TOT = ON["f_tot"], ON["N_GP"], ON["f_tot"]
    Es, E0s = SB[d]["E_orb" + timing] * secf, SB["E0" + timing] * secf
    Et, E0t = STP[d]["E_orb" + timing], STP["E0" + timing]
    U = {k: 0.0 for k in ("on_o_GP", "on_o_BD", "on_o_VL", "on_n_GP", "on_n_BD", "on_n_VL", "seb_o", "seb_n", "stp_o", "stp_n", "eb", "btp")}
    per = np.zeros((nd, 3)); perfp_seb = np.zeros(nd)
    for rc, ph in zip(rctls, phis_):
        KfKd = ph * rc / r_sim
        Kf, Kd = (KQ, KfKd / KQ) if split == "det" else (KfKd, 1.0)
        eps = (1 - ph) * rc
        if not astrometry:
            eps, Kd = 1.0, 0.0
        eta = max(0.0, 1 - (c["k_nss"] / c["k"]) / ph) if nss else 1.0
        p0 = max(1 - Kf * F_TOT, 0.0)
        NG = p0 + Kf * N_gp; NB = p0 + Kf * Bt * N_pl
        Pgp_o, Pgp_n = Kf * Kd * I_gp * eta / NG, (p0 * eps + Kf * eps * J_gp) / NG
        Pst_o, Pst_n = Kf * Kd * Bt * I_pl * eta / NB, (p0 * eps + Kf * Bt * eps * J_pl) / NB
        o_s, n_s = Kf * Kd * Es * eta, Kf * eps * E0s
        o_t, n_t = Kf * Kd * Et * eta, Kf * eps * E0t
        if cond == "real":
            Pgp_n = Pst_n = 0 * Pst_n; n_s = n_t = 0.0
        if cond == "artefact":
            Pgp_o = Pst_o = 0 * Pst_o; o_s = o_t = 0.0
        Pgen = (p0 * eps + Kf * (eps * J_pl + Kd * I_pl)) / (p0 + Kf * N_pl)
        on_o = np.column_stack([Cc[:, 0] * Pgp_o, Cc[:, 1] * Pst_o, Cc[:, 2] * Pst_o])
        on_n = np.column_stack([Cc[:, 0] * Pgp_n, Cc[:, 1] * Pst_n, Cc[:, 2] * Pst_n])
        for j, nm in enumerate(("GP", "BD", "VL")):
            U["on_o_" + nm] += on_o[:, j].sum(); U["on_n_" + nm] += on_n[:, j].sum()
        U["seb_o"] += (Cseb * o_s).sum(); U["seb_n"] += (Cseb * n_s).sum()
        U["stp_o"] += (Cgp * o_t * stp_scale).sum(); U["stp_n"] += (Cgp * n_t * stp_scale).sum()
        U["eb"] += nd * R_EB_F * Pgen; U["btp"] += (Cgp * Pgen).sum()
        per += on_o + on_n; perfp_seb += Cseb * (o_s + n_s)
    return U, per, perfp_seb


def probs(U, s, per=None, perfp=None):
    """Probabilities for TRICERATOPS scores s (vector over KEYS)."""
    A0 = s[IX["TP"]] + s[IX["DTP"]]
    ps = s[IX["SEB"]] + s[IX["SEBx2P"]]                        # FN_SEB is already inside U via seb_scale
    ebl = sum(s[IX[k]] for k in ("EB", "EBx2P", "PEB", "PEBx2P", "DEB", "BEB", "BEBx2P"))
    w = dict(GP=A0 * (U["on_o_GP"] + U["on_n_GP"]), BD=A0 * (U["on_o_BD"] + U["on_n_BD"]), VLMS=A0 * (U["on_o_VL"] + U["on_n_VL"]),
             SEB=ps * (U["seb_o"] + U["seb_n"]), STP=s[IX["STP"]] * (U["stp_o"] + U["stp_n"]), minor=ebl * U["eb"] + s[IX["BTP"]] * U["btp"])
    tot = sum(w.values())
    o = {k: float(v / tot) for k, v in w.items()}
    o["onF"] = o["GP"] + o["BD"] + o["VLMS"]; o["FPP"] = 1 - o["onF"]
    o["real"] = float((A0 * (U["on_o_GP"] + U["on_o_BD"] + U["on_o_VL"]) + ps * U["seb_o"] + s[IX["STP"]] * U["stp_o"]) / tot)
    o["given_onF"] = {k: o[k] / o["onF"] for k in ("GP", "BD", "VLMS")}
    if per is not None:
        tp = A0 * per.sum(1) + ps * perfp   # per rate draw (STP/minor negligible in the spread)
        o["range_GP"] = np.percentile(A0 * per[:, 0] / tp, [16, 84]).tolist(); o["range_VLMS"] = np.percentile(A0 * per[:, 2] / tp, [16, 84]).tolist()
        o["range_BD"] = np.percentile(A0 * per[:, 1] / tp, [16, 84]).tolist()
    return o


def marg_draws(SC, d, n=300):
    c = SC["control"][d] if d in SC["control"] else SC["control"]["n11"]; r_sim = SC["on_F"][d]["r_sim_generic"]
    rc = Beta.rvs(c["k"] + 0.5, c["n"] - c["k"] + 0.5, size=n, random_state=rng)
    pm = np.minimum(1.0, KQ * r_sim / rc)
    return rc, pm + (1 - pm) * rng.random(n)


def case(SC=SCA, d="n11", mode="marg", phi=None, rctl=None, s=None, **kw):
    if mode == "marg":
        rc, ph = marg_draws(SC, d)
    else:
        rc = np.array([SC["control"].get(d, SC["control"]["n11"])["rate"] if rctl is None else rctl]); ph = None if phi is None else phi
    U, per, pfp = components(SC, d=d, phis=ph, rctls=rc, **kw)
    o = probs(U, S_POOL if s is None else s, per, pfp)
    o["phi_mean"] = float(np.mean(ph)) if ph is not None and np.ndim(ph) else (None if ph is None else float(ph))
    return o, U


R = {}
if REGRESSION:   # v3 configuration: phi = phi_min, depth-feasible SEB pairs, no M2 corrections, per-run normalisation averaged
    for lab, S_ in (("v3 scenario, v3 TRICERATOPS runs", P3), ("v3 scenario, v3.1 TRICERATOPS runs", P31)):
        rc = np.array([SCA["control"]["n11"]["rate"]])
        U, per, pfp = components(SCA, phis=None, rctls=rc, seb="feasible", corr=False)
        rr = [probs(U, s) for s in S_]
        print(lab, {k: round(float(np.mean([r[k] for r in rr])), 4) for k in ("onF", "FPP", "real", "GP", "BD", "VLMS", "SEB", "STP")})
    raise SystemExit
base, Ub = case()
R["baseline"] = base


def show(lab, o):
    print("%-44s onF %.3f FPP %.3f | real %.2f | GP %.3f BD %.3f VLMS %.3f | SEB %.3f STP %.4f minor %.4f" % (
        lab, o["onF"], o["FPP"], o["real"], o["GP"], o["BD"], o["VLMS"], o["SEB"], o["STP"], o["minor"]))


show("baseline (phi, r_ctl marginalised)", base)
CASES = {
    "phi = phi_min (v3 convention)": dict(mode="fix"), "phi = 0.9": dict(mode="fix", phi=0.9), "phi = 1": dict(mode="fix", phi=1.0),
    "D: DR2 RUWE<1.2": dict(d="n12"), "D: no DR2 condition": dict(d="n_nodr2"),
    "D: DR2 RUWE<1.2, phi_min": dict(d="n12", mode="fix"), "D: no DR2 condition, phi_min": dict(d="n_nodr2", mode="fix"),
    "DR2 sigma x0.75": dict(d="n11_s075"), "DR2 sigma x1.25": dict(d="n11_s125"),
    "timing: light travel only": dict(timing=""), "timing: no reward": dict(timing="_clipped_nb"),
    "no DR3 orbital solution required": dict(nss=True), "companion-rate correction as frequency": dict(split="freq", mode="fix", phi=1.0),
    "SEB pairs: light curve only (no secondary eclipse)": dict(seb="lc"), "SEB pairs: depth-feasible (v3)": dict(seb="feasible"),
    "SEB eccentricities: MDS17 eta(P)": dict(elaw="mds17"), "SEB eccentricities: uniform": dict(elaw="uniform"), "SEB orbits circular": dict(elaw="circular"),
    "no M2 corrections": dict(corr=False),
    "GP rate Santerne 10-17 d": dict(nature="gp_santerne"), "GP rate Fressin": dict(nature="gp_fressin"), "class prior family A (symmetric)": dict(nature="familyA"),
    "no metallicity factor": dict(nature="no_metal"), "[Fe/H] -0.62 (uncalibrated)": dict(nature="feh_m0.62_uncal"),
    "VLMS no inflation": dict(nature="vlms_infl0"), "VLMS 5% inflation": dict(nature="vlms_infl5"), "VLMS circular orbit": dict(nature="vlms_circular"),
    "BD radii from ATMO": dict(nature="bd_atmo"), "GP radii: P > 8 d sample": dict(nature="gp_radius_P_gt_8d"),
    "if anomaly is orbital": dict(cond="real"), "if anomaly is an artefact": dict(cond="artefact"), "no astrometry": dict(astrometry=False),
    "TRICERATOPS: per-run probabilities averaged": dict(s=P31.mean(0)), "TRICERATOPS: v3 runs (TIC host parameters)": dict(s=P3.mean(0)),
}
for d in ("n11_s075", "n11_s125"):
    for S_ in SCS + [SCA]:
        S_["control"][d] = S_["control"]["n11"]
for k, kw in CASES.items():
    R[k], _ = case(**kw); show(k, R[k])
# seed-to-seed Monte Carlo spread (M4)
SEEDS = []
for f, S_ in zip(FILES, SCS):
    o, _ = case(SC=S_); SEEDS.append(dict(file=os.path.basename(f), **{k: o[k] for k in ("onF", "FPP", "real", "GP", "BD", "VLMS", "SEB")})); show("seed " + os.path.basename(f), o)
# TRICERATOPS run-to-run uncertainty of the pooled evidence: bootstrap over runs
bs = []
for _ in range(1000):
    k = rng.integers(0, len(LNZ), len(LNZ)); bs.append(probs(Ub, pooled_scores(LNZ[k])))
BOOT = {q: np.percentile([b[q] for b in bs], [16, 50, 84]).tolist() for q in ("onF", "FPP", "real", "GP", "BD", "VLMS", "SEB")}
print("bootstrap over TRICERATOPS runs (16/50/84):", json.dumps(BOOT))
ALT = [k for k in CASES if not k.startswith("if anomaly") and k not in ("no astrometry", "SEB pairs: depth-feasible (v3)", "no M2 corrections",
                                                                          "TRICERATOPS: v3 runs (TIC host parameters)", "SEB pairs: light curve only (no secondary eclipse)",
                                                                          "SEB orbits circular")]
RANGE = {q: [min([base[q]] + [R[k][q] for k in ALT]), max([base[q]] + [R[k][q] for k in ALT])] for q in ("onF", "FPP", "real", "GP", "BD", "VLMS", "SEB")}
print("range over alternatives:", json.dumps(RANGE))
OUT = dict(elaw=EL, seeds=SEEDS, tric=TRIC, conversions=CONV, family_A_factor=FAM_A, cases=R, bootstrap_tric=BOOT, range_alternatives=RANGE, alt_cases=ALT,
           calib={d: dict(k=SCA["control"][d]["k"], n=SCA["control"][d]["n"], r_ctl=SCA["control"][d]["rate"],
                          r_ctl_68=Beta.ppf([0.16, 0.84], SCA["control"][d]["k"] + 0.5, SCA["control"][d]["n"] - SCA["control"][d]["k"] + 0.5).tolist(),
                          r_sim=SCA["on_F"][d]["r_sim_generic"], phi_min=min(1, KQ * SCA["on_F"][d]["r_sim_generic"] / SCA["control"][d]["rate"]))
                  for d in ("n11", "n12", "n_nodr2")})
json.dump(OUT, open(f"{PROJ}/results/joint_v31_317801367.json", "w"), indent=1, default=float)
print("written")
