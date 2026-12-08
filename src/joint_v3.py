"""One joint, internally consistent update of every hypothesis for the transit of TIC 317801367 (paper v3).

Hypotheses: the transit is on the F star and the object is a giant planet (GP), brown dwarf (BD) or very-low-mass star
(VLMS) - each with or without an outer companion; or a bound eclipsing binary (SEB, SEBx2P); or a planet transiting a
bound companion (STP); or one of TRICERATOPS' minor on-target false positives (EB, PEB, DEB, BTP, BEB ...).

Weight of hypothesis X:   W_X = s_X  x  C_X  x  P(D, T, S | X)
  s_X  TRICERATOPS scenario score on the target (light-curve shape, dilution, companion geometry). TRICERATOPS sets the
       occurrence of planets and of short-period binaries both to 1 (priors.lnprior_Mstar_* return 0), so
  C_X  converts the score into a probability: realistic occurrence density / TRICERATOPS' implied density.
       on-F class c: w_c (nature_v3: rate per dex x radius likelihood per R_E x occultation x metallicity) / rho_TP,
       rho_TP = density of TRICERATOPS' planet-radius prior at 15.2 R_E; SEB: close-binary rate of the companion per dex
       (x the same metallicity factor); EB-like minor scenarios: close-binary rate of the F star; STP, BTP: as GP.
  P(D, T, S | X)   astrometric outcome D, 18 transit times T, stability + Gaia resolution S (scenario_v3 integrals):
       non-orbital anomalies occur at rate eps for every star; orbital ones through Kf Kd x simulated probability.
       Control stars are generic stars:  r_ctl(D) = eps + Kf Kd r_sim(D);  phi = Kf Kd r_sim / r_ctl (orbital fraction),
       phi >= phi_min = K_q r_sim / r_ctl because Kf >= K_q (q > 0.1 correction of the TRICERATOPS companion law), Kd >= 1.
       on-F, class c, companion conditional normalised to 1:
         P = [ (1 - Kf f_tot) eps + Kf ( eps J_c + Kd I_c ) ] / [ 1 - Kf f_tot + Kf N_c ]
         GP: J, I, N carry the Moe & Kratter (2021) suppression S(a); BD, VLMS: carry a tertiary factor B_t (0.5-2, log-uniform).
       SEB / STP:  Kf x [ Kd E_orb + eps E_0 ]   (the companion exists by construction; Kf also scales its prior)
Probabilities are pooled over the rate draws (= marginalised over the uncertain occurrence rates); the 16-84 % spread of
the per-draw values is reported as the prior-driven range; the scatter over TRICERATOPS runs is reported separately.
Writes results/joint_v3_317801367.json
"""
import json, os
import numpy as np
from scipy.stats import beta as Beta

PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
SC = json.load(open(f"{PROJ}/results/scenario_v3_317801367.json"))
NJ = json.load(open(f"{PROJ}/results/nature_v3_317801367.json"))
NZ = np.load(f"{PROJ}/results/nature_v3_draws.npz")
rng = np.random.default_rng(31)
RHO_TP = NJ["tric_rp_density_per_RE_at_obs"]
KQ = SC["priors"]["K_q"]
ON, SEB, STP = SC["on_F"], SC["SEB"], SC["STP_tric_prior"]
F_TOT = ON["f_tot"]
# close-binary rate of the F star itself (for EB-like minor scenarios on the target): MDS17 F1 at M = 1.29 Msun, x K_q(close)
lm = np.log10(1.29); R_EB_F = (0.020 + 0.04 * lm + 0.07 * lm ** 2) * SC["priors"]["K_q_close"]

runs = json.load(open(f"{PROJ}/results/tricA_317801367.json"))["runs"]
if os.path.exists(f"{PROJ}/results/tricA_317801367_more.json"):
    runs = runs + json.load(open(f"{PROJ}/results/tricA_317801367_more.json"))["runs"]
KEYS = ["p_TP", "p_PTP", "p_DTP", "p_STP", "p_SEB", "p_SEBx2P", "p_EB", "p_EBx2P", "p_PEB", "p_PEBx2P", "p_DEB", "p_BTP", "p_BEB", "p_BEBx2P"]
RUNS = np.array([[r.get(k, 0.0) for k in KEYS] for r in runs]); IX = {k: i for i, k in enumerate(KEYS)}
fpp_tric = 1 - (RUNS[:, IX["p_TP"]] + RUNS[:, IX["p_PTP"]] + RUNS[:, IX["p_DTP"]]) / RUNS.sum(1)
OUT = dict(n_tric_runs=len(runs), tric_fpp_target=dict(mean=float(fpp_tric.mean()), std=float(fpp_tric.std()), sem=float(fpp_tric.std() / np.sqrt(len(runs))),
                                                       median=float(np.median(fpp_tric)), min=float(fpp_tric.min()), max=float(fpp_tric.max())),
           rho_TP=RHO_TP, K_q=KQ, f_tot=F_TOT, R_EB_F=R_EB_F)
print("TRICERATOPS runs:", len(runs), "on-target FPP mean %.3f sd %.3f sem %.3f median %.3f range %.3f-%.3f" % (
    fpp_tric.mean(), fpp_tric.std(), fpp_tric.std() / np.sqrt(len(runs)), np.median(fpp_tric), fpp_tric.min(), fpp_tric.max()))


def model(d="n11", phi=None, split="det", timing="_nb", kl=False, nss=False, nature="baseline", norm=True, tric_correct=True,
          rctl=None, astrometry=True, cond=None, nd=3000):
    """Returns pooled probabilities and spreads. cond: None | 'real' (anomaly orbital) | 'artefact'."""
    c = SC["control"][d]; r_ctl = c["rate"] if rctl is None else rctl
    r_sim = ON[d]["r_sim_generic"]          # calibration always on generic stars (controls are not orientation-selected)
    phi_min = min(1.0, KQ * r_sim / r_ctl)
    ph = phi_min if phi is None else min(max(phi, phi_min), 1.0)
    KfKd = ph * r_ctl / r_sim
    Kf, Kd = (KQ, KfKd / KQ) if split == "det" else (KfKd, 1.0)
    eps = (1 - ph) * r_ctl
    if not astrometry:
        eps, Kd = 1.0, 0.0
    eta = 1.0
    if nss:   # P(no DR3 non-single-star solution | orbital anomaly) from the controls (all NSS solutions assumed orbital)
        eta = max(0.0, 1 - (c["k_nss"] / c["k"]) / ph)
    sfx = "_KL" if kl else ""
    I_pl, I_gp = ON[d]["I_plain" + sfx + timing], ON[d]["I_GP" + sfx + timing]
    J_pl, J_gp = ON["J_plain" + sfx + timing], ON["J_GP" + sfx + timing]
    N_pl, N_gp = (ON["N_plain_KL"], ON["N_GP_KL"]) if kl else (F_TOT, ON["N_GP"])
    Es, E0s = SEB[d]["E_orb" + sfx + timing], SEB["E0" + sfx + timing]
    Et, E0t = STP[d]["E_orb" + sfx + timing], STP["E0" + sfx + timing]
    W = NZ[f"{nature}__w"]; REB = NZ[f"{nature}__reb"]
    sel = rng.choice(len(W), nd, replace=False); W, REB = W[sel], REB[sel]
    Bt = 10 ** rng.uniform(np.log10(0.5), np.log10(2.0), nd)
    p0 = max(1 - Kf * F_TOT, 0.0)
    if norm:
        NG = p0 + Kf * N_gp; NB = p0 + Kf * Bt * N_pl
        Pgp_o, Pgp_n = Kf * Kd * I_gp * eta / NG, (p0 * eps + Kf * eps * J_gp) / NG
        Pst_o, Pst_n = Kf * Kd * Bt * I_pl * eta / NB, (p0 * eps + Kf * Bt * eps * J_pl) / NB
    else:     # TRICERATOPS convention (referee's baseline): weight 1 for 'no companion', companion terms un-normalised,
              # planet suppression written as S(a)/(1 - F) with F = 0.43 (Moe & Kratter 2021)
        Pgp_o = Kf * Kd * I_gp * eta / 0.57 * np.ones(nd)
        Pgp_n = (eps + Kf * eps * J_gp / 0.57) * np.ones(nd)
        Pst_o, Pst_n = Kf * Kd * Bt * I_pl * eta, eps * (1 + Kf * Bt * J_pl)
    if cond == "real":
        Pgp_n, Pst_n = 0 * Pgp_n, 0 * Pst_n
    if cond == "artefact":
        Pgp_o, Pst_o = 0 * Pgp_o, 0 * Pst_o
    Cc = W / RHO_TP if tric_correct else W / W.sum(1, keepdims=True)
    Cseb = REB if tric_correct else np.ones(nd)
    Cgp = Cc[:, 0]
    res = []
    for r in RUNS:
        A0 = r[IX["p_TP"]] + r[IX["p_DTP"]]
        Won_o = A0 * np.column_stack([Cc[:, 0] * Pgp_o, Cc[:, 1] * Pst_o, Cc[:, 2] * Pst_o])
        Won_n = A0 * np.column_stack([Cc[:, 0] * Pgp_n, Cc[:, 1] * Pst_n, Cc[:, 2] * Pst_n])
        ps = r[IX["p_SEB"]] + r[IX["p_SEBx2P"]]
        o_s, n_s = Kf * Kd * Es * eta, Kf * eps * E0s
        o_t, n_t = Kf * Kd * Et * eta, Kf * eps * E0t
        if cond == "real":
            n_s = n_t = 0.0
        if cond == "artefact":
            o_s = o_t = 0.0
        Wseb_o, Wseb_n = ps * Cseb * o_s, ps * Cseb * n_s
        Wstp = r[IX["p_STP"]] * (Cgp if tric_correct else 1.0) * (o_t + n_t)
        # minor on-target false positives (no bound companion involved): astrometry enters through eps + generic companions
        Pgen = (p0 * eps + Kf * (eps * J_pl + Kd * I_pl)) / (p0 + Kf * N_pl) if norm else eps * (1 + Kf * J_pl) + Kf * Kd * I_pl
        ebl = sum(r[IX[k]] for k in ("p_EB", "p_EBx2P", "p_PEB", "p_PEBx2P", "p_DEB", "p_BEB", "p_BEBx2P"))
        Wmin = (ebl * (R_EB_F if tric_correct else 1.0) + r[IX["p_BTP"]] * (Cgp if tric_correct else 1.0)) * Pgen
        Won = Won_o + Won_n
        tot = Won.sum(1) + Wseb_o + Wseb_n + Wstp + Wmin
        res.append(dict(cls=Won.sum(0) / tot.sum(), seb=(Wseb_o + Wseb_n).sum() / tot.sum(), stp=np.sum(Wstp * np.ones(nd)) / tot.sum(),
                        minor=np.sum(Wmin * np.ones(nd)) / tot.sum(),
                        real=(Won_o.sum(1) + Wseb_o + Kf * Kd * Et * eta * r[IX["p_STP"]] * (Cgp if tric_correct else 1.0)).sum() / tot.sum(),
                        real_given_onF=Won_o.sum() / Won.sum(),
                        perdraw=Won / tot[:, None], perdraw_fp=(Wseb_o + Wseb_n + Wstp + Wmin) / tot))
    cls = np.array([x["cls"] for x in res]); fp = np.array([x["seb"] + x["stp"] + x["minor"] for x in res])
    pd_ = np.vstack([x["perdraw"] for x in res]); pdfp = np.concatenate([x["perdraw_fp"] for x in res])
    o = dict(phi=ph, phi_min=phi_min, Kf=Kf, Kd=Kd, eps=eps, eta=eta,
             P_GP=float(cls[:, 0].mean()), P_BD=float(cls[:, 1].mean()), P_VLMS=float(cls[:, 2].mean()),
             P_SEB=float(np.mean([x["seb"] for x in res])), P_STP=float(np.mean([x["stp"] for x in res])), P_minor=float(np.mean([x["minor"] for x in res])),
             FPP=float(fp.mean()), FPP_run_sd=float(fp.std()), FPP_run_sem=float(fp.std() / np.sqrt(len(res))),
             P_onF=float(1 - fp.mean()), P_real=float(np.mean([x["real"] for x in res])), P_real_given_onF=float(np.mean([x["real_given_onF"] for x in res])),
             range_GP=np.percentile(pd_[:, 0], [16, 84]).tolist(), range_BD=np.percentile(pd_[:, 1], [16, 84]).tolist(),
             range_VLMS=np.percentile(pd_[:, 2], [16, 84]).tolist(), range_FP=np.percentile(pdfp, [16, 84]).tolist(),
             given_onF=dict(GP=float(cls[:, 0].mean() / cls.sum(1).mean()), BD=float(cls[:, 1].mean() / cls.sum(1).mean()), VLMS=float(cls[:, 2].mean() / cls.sum(1).mean())))
    return o


def show(lab, o):
    print("%-46s phi %.2f (min %.2f) Kf %.2f Kd %.2f | P(onF) %.3f FPP %.3f +- %.3f (sem %.3f) | P(real) %.2f | GP %.3f BD %.3f VLMS %.3f | SEB %.3f STP %.4f minor %.4f | "
          "GP rng %s VLMS rng %s" % (lab, o["phi"], o["phi_min"], o["Kf"], o["Kd"], o["P_onF"], o["FPP"], o["FPP_run_sd"], o["FPP_run_sem"], o["P_real"],
                                     o["P_GP"], o["P_BD"], o["P_VLMS"], o["P_SEB"], o["P_STP"], o["P_minor"], np.round(o["range_GP"], 3).tolist(),
                                     np.round(o["range_VLMS"], 3).tolist()))


R = {}
for d in ("n11", "n12", "n_nodr2"):
    c = SC["control"][d]; r_sim = ON[d]["r_sim_generic"]
    lo, hi = Beta.ppf([0.16, 0.84], c["k"] + 0.5, c["n"] - c["k"] + 0.5)
    R[f"calib_{d}"] = dict(k=c["k"], n=c["n"], r_ctl=c["rate"], r_ctl_68=[float(lo), float(hi)], r_sim=r_sim, expected_Kq_only=KQ * r_sim * c["n"],
                           phi_min=min(1, KQ * r_sim / c["rate"]), phi_min_68=[min(1, KQ * r_sim / hi), min(1, KQ * r_sim / lo)])
    print(f"D={d}: controls {c['k']}/{c['n']} (68% {lo:.4f}-{hi:.4f}); r_sim {r_sim:.5f}; expected with K_q only {KQ*r_sim*c['n']:.1f}; phi_min {R[f'calib_{d}']['phi_min']:.2f}")
CASES = {"baseline": {}, "phi=0.9": dict(phi=0.9), "phi=1": dict(phi=1.0),
         "r_ctl 16%": dict(rctl=R["calib_n11"]["r_ctl_68"][0]), "r_ctl 84%": dict(rctl=R["calib_n11"]["r_ctl_68"][1]),
         "D: DR2 RUWE<1.2": dict(d="n12"), "D: no DR2 condition": dict(d="n_nodr2"),
         "DR2 sigma x0.75": dict(d="n11_s075"), "DR2 sigma x1.25": dict(d="n11_s125"),
         "timing clipped (no reward)": dict(timing="_clipped_nb"), "timing: light travel only": dict(timing=""),
         "KL-quiet orientations": dict(kl=True), "no NSS solution (eta)": dict(nss=True),
         "Kx as frequency, phi=1": dict(phi=1.0, split="freq"), "TRICERATOPS 'weight 1' convention": dict(norm=False),
         "no TRICERATOPS prior correction": dict(tric_correct=False),
         "GP rate Santerne 10-17 d": dict(nature="gp_santerne"), "GP rate Fressin": dict(nature="gp_fressin"), "class prior family A": dict(nature="familyA"),
         "no metallicity factor": dict(nature="no_metal"), "[Fe/H] -0.62 (uncalibrated)": dict(nature="feh_m0.62_uncal"),
         "VLMS no inflation": dict(nature="vlms_infl0"), "VLMS 5% inflation": dict(nature="vlms_infl5"), "VLMS circular orbit": dict(nature="vlms_circular"),
         "BD radii from ATMO": dict(nature="bd_atmo"), "GP radii: P > 8 d sample only": dict(nature="gp_radius_P_gt_8d"),
         "if anomaly is orbital": dict(cond="real"), "if anomaly is an artefact": dict(cond="artefact"),
         "no astrometry (T, S only)": dict(astrometry=False)}
for d in ("n11_s075", "n11_s125"):
    SC["control"][d] = SC["control"]["n11"]
for k, kw in CASES.items():
    o = model(**kw); R[k] = o; show(k, o)
OUT["cases"] = R
json.dump(OUT, open(f"{PROJ}/results/joint_v3_317801367.json", "w"), indent=1, default=float)
print("written")
