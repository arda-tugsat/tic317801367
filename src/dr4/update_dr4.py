"""Bayes update of the paper-v3.2 class probabilities with Gaia DR4 likelihoods (pre-registered 2026-12-01).

Prior (results/joint_v32_317801367.json, baseline):  P(companion real) = 0.647 and the class of b conditional on it
    real:      GP 0.0632  BD 0.1626  VLMS 0.7435  SEB 0.0293
    artefact:  GP 0.3725  BD 0.1074  VLMS 0.4905  SEB 0.0272
Likelihoods
  astrometry (outer companion): detected -> P(det|real) = P_DET_REAL, P(det|artefact) = P_DET_ART (an artefact that
      fooled DR3 may recur; 0.05 nominal, 0.01-0.20 sensitivity); not detected -> complements.
  RV of b at the TESS ephemeris: Gaussian in K_hat with sigma_K, marginalised over the class mass prior
      GP log-uniform 0.3-13 MJ; BD log-uniform 13-80 MJ; VLMS uniform 0.085-0.14 Msun; SEB K = 0 (F star does not move
      at 11.6 d when the eclipses are on a companion pair).
  11.6-d photocentre wobble: 2-D Gaussian on the fitted (p, q) with covariance, marginalised over the node angle and
      the class mass prior (amplitude a* = a_b * plx * M_b / (M_F + M_b)).
  Gaia transit photometry: reported, not used (all classes in the list put the dip inside Gaia's PSF of the F star).
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PRIOR_REAL = 0.6474
COND = {"real": dict(GP=0.0632, BD=0.1626, VLMS=0.7435, SEB=0.0293),
        "artefact": dict(GP=0.3725, BD=0.1074, VLMS=0.4905, SEB=0.0272)}
P_DET_REAL = 0.99          # replaced by results/dr4_predictions_(v2_)nominal.json when present
P_DET_ART = 0.05
# An acceleration/jerk-only detection (no resolved Keplerian) says nothing about where the companion is: the class
# conditionals below were computed for a 0.38 Msun companion at ~4 au. Flag it in the output rather than pretend.
HORIZON_CAVEAT = ("COND['real'] (GP 0.063 / BD 0.163 / VLMS 0.744) was derived for a 0.38 Msun companion at ~4 au; an "
                  "acceleration-only detection allows much wider, heavier companions, for which the giant-planet fraction rises")
MJ = 9.5459e-4
A_B_AU, M_F, PLX = 0.1093, 1.29, 1 / 0.725


def mass_grid(cls, n=400):
    if cls == "GP":
        return np.exp(np.linspace(np.log(0.3 * MJ), np.log(13 * MJ), n))
    if cls == "BD":
        return np.exp(np.linspace(np.log(13 * MJ), np.log(80 * MJ), n))
    if cls == "VLMS":
        return np.linspace(0.085, 0.14, n)
    return np.zeros(1)


def L_rv(K_hat, sK, cls):
    from rvfit import K_of_mass
    M = mass_grid(cls)
    K = K_of_mass(M) if cls != "SEB" else np.zeros(1)
    return float(np.mean(np.exp(-0.5 * ((K_hat - K) / sK) ** 2)))


def L_wob(pq, cov, cls, nO=180):
    M = mass_grid(cls, 120)
    a = A_B_AU * PLX * M / (M_F + M) * 1e3 if cls != "SEB" else np.zeros(1)   # uas
    O = np.linspace(0, 2 * np.pi, nO, endpoint=False)
    Ci = np.linalg.inv(cov)
    mu = a[:, None, None] * np.stack([np.sin(O), np.cos(O)], -1)[None]       # (nM, nO, 2)
    r = np.asarray(pq)[None, None, :] - mu
    chi = np.einsum("...i,ij,...j->...", r, Ci, r)
    return float(np.mean(np.exp(-0.5 * chi)))


def posterior(lik_real, lik_art, lik_cls):
    """lik_real/lik_art: astrometric likelihoods; lik_cls: dict class -> likelihood from b-specific data."""
    joint = {}
    for h, ph in (("real", PRIOR_REAL), ("artefact", 1 - PRIOR_REAL)):
        la = lik_real if h == "real" else lik_art
        for c, pc in COND[h].items():
            joint[(h, c)] = ph * pc * la * lik_cls.get(c, 1.0)
    Z = sum(joint.values())
    joint = {k: v / Z for k, v in joint.items()}
    out = dict(P_real=sum(v for (h, c), v in joint.items() if h == "real"))
    for c in ("GP", "BD", "VLMS", "SEB"):
        out[c] = sum(v for (h, cc), v in joint.items() if cc == c)
    out["outcomes"] = {"triple star (F + 0.11 Msun at 11.6 d + outer)": joint[("real", "VLMS")],
                       "binary star (F + 0.11 Msun, no outer)": joint[("artefact", "VLMS")],
                       "giant planet + outer companion": joint[("real", "GP")],
                       "giant planet, no outer": joint[("artefact", "GP")],
                       "brown dwarf + outer companion": joint[("real", "BD")],
                       "brown dwarf, no outer": joint[("artefact", "BD")],
                       "eclipses not on F (bound EB)": joint[("real", "SEB")] + joint[("artefact", "SEB")]}
    return out


def update(A, B, C, D, p_det_art=P_DET_ART):
    p_det_real = P_DET_REAL
    for f in ("dr4_predictions_v2_nominal.json", "dr4_predictions_nominal.json"):
        try:
            pr = json.load(open(f"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/results/{f}"))
            raw = pr["h1"]["P_det"] if "h1" in pr else max(min(pr["H1"]["P_det_jerk"], pr["H1"].get("P_det_kep", 1.0), 0.999), 0.5)
            # a finite simulation can return exactly 1.0; the Bayesian update must not turn that into a hard zero for
            # the "real" hypothesis when nothing is detected, so clip to 0.99 (and never below the 0.5 floor)
            p_det_real = float(np.clip(raw, 0.5, 0.99))
            src = f
            break
        except Exception:
            src = None
    res = dict(prior=posterior(1.0, 1.0, {}), assumptions=dict(P_det_real=p_det_real, P_det_artefact=p_det_art,
                                                              source=src, horizon_caveat=HORIZON_CAVEAT))
    det = None
    if isinstance(B, dict) and "verdict" in B:
        det = bool(B["verdict"]["companion_detected"])
        res["detection_branch"] = B["verdict"].get("best_model")
        if B["verdict"].get("best_model") in ("accel", "jerk"):
            res["detection_branch_note"] = "companion detected through its acceleration, not a resolved orbit: mass and period unconstrained"
    lr, la = (1.0, 1.0) if det is None else ((p_det_real, p_det_art) if det else (1 - p_det_real, 1 - p_det_art))
    res["astrometry_only"] = posterior(lr, la, {})
    lc = {}
    if isinstance(C, dict) and "control_jitter" in C:
        r = C["control_jitter"]
        for c in ("GP", "BD", "VLMS", "SEB"):
            lc[c] = L_rv(r["K"], r["sigma_K"], c)
        res["rv_likelihoods"] = lc
        res["rv_only"] = posterior(1.0, 1.0, lc)
    if isinstance(B, dict) and "bwobble_pq" in B:
        lw = {c: L_wob(B["bwobble_pq"]["pq"], np.array(B["bwobble_pq"]["cov"]), c) for c in ("GP", "BD", "VLMS", "SEB")}
        res["wobble_likelihoods"] = lw
        # NOT included in `all` (2026-12-01, referee review): the 2-D Gaussian uses CCD-level formal errors, which under
        # correlated per-transit noise are ~6x too small; in the pessimistic simulation a planet-truth wobble produced
        # BF(star:planet) > 10 in 34 % of draws. It is reported, and combined only in the explicitly labelled variant.
        res["all_with_wobble"] = posterior(lr, la, {c: lc.get(c, 1.0) * lw[c] for c in lw})
    else:
        lw = None
    res["all"] = posterior(lr, la, lc)
    # sensitivity to the artefact-recurrence probability
    res["sensitivity_P_det_artefact"] = {str(x): posterior(*(((p_det_real, x) if det else (1 - p_det_real, 1 - x)) if det is not None else (1.0, 1.0)), lc)["P_real"]
                                         for x in (0.01, 0.05, 0.1, 0.2)}
    return res


if __name__ == "__main__":
    # self-test: prior reproduces the paper's marginals; star-like K moves VLMS up, zero K moves it down
    pr = posterior(1, 1, {})
    print("prior", {k: round(v, 3) for k, v in pr.items() if k != "outcomes"})
    for K in (8.4, 0.0):
        lc = {c: L_rv(K, 2.16, c) for c in ("GP", "BD", "VLMS", "SEB")}
        po = posterior(1, 1, lc)
        print(f"K_hat={K} +- 2.16:", {k: round(v, 3) for k, v in po.items() if k != "outcomes"})
    print("detected (0.99 vs 0.05):", round(posterior(0.99, 0.05, {})["P_real"], 4), " not detected:", round(posterior(0.01, 0.95, {})["P_real"], 4))
