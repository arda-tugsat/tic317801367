"""Density term of the H0/H1 likelihood with the mass of the transiting body included (final version of the paper).

A transit fitted with a circular orbit gives a/R*; with Kepler's third law that is a density
    rho_fit = 3 pi (a/R*)^3 / (G P^2) = 3 (M_A + m) / (4 pi R_A^3),
so the fitted value measures (M_A + m)/R_A^3, not M_A/R_A^3. night3_alternatives.py (joint_like) compares rho_fit with
1.41 M_A/R_A^3 and leaves out m. This script recomputes the joint likelihood of K, k and rho under H0 and H1 both ways, with
common random numbers, and returns the factor by which the fix changes the likelihood ratio P(data|H1)/P(data|H0).
The first number (without m) must reproduce the stored value of results/dr4_night3_alternatives.json (1.043 corrected
parallax, 1.721 uncorrected) to Monte Carlo precision; that validates the reimplementation.

Run: python -I src/final/density_q_fix.py   ->  results/final_density_q_fix.json
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "dr4"))
import night2_system as S
import night3_alternatives as A

PROJ = "C:/Users/tugsat/Documents/Claude/projects/exoplanet-hunt"
alt = json.load(open(f"{PROJ}/results/dr4_night3_alternatives.json"))
chk = json.load(open(f"{PROJ}/results/dr4_night2_advisor_checks.json"))["A_K_outer_fixed"]
K_OBS, SK_OBS = chk["gaia_pipeline"]["corr_1.349"]["K_fixed"]
sysj = json.load(open(f"{PROJ}/results/dr4_night2_system.json"))
fit = json.load(open(f"{PROJ}/paper/data/fitF_317801367.json"))
k_obs, sk_obs = fit["k"][1], (fit["k"][2] - fit["k"][0]) / 2
rho = fit["rho_star_fit"]; slo, shi = np.log10(rho[1] / rho[0]), np.log10(rho[2] / rho[1])
t2 = S.bhac15("BHAC15_iso.2mass", 3.0); o2 = np.argsort(t2[:, 0])
R_model = lambda m: np.interp(m, t2[o2, 0], t2[o2, 4])
RINFL = (1.03, 0.05)
N = 2_000_000


def joint(M_A, R_A, beta_RP, rho_factor, include_m, rng_seed):
    rng = np.random.default_rng(rng_seed)
    lr0 = np.log10(rho[1] * rho_factor)
    m = np.exp(rng.uniform(np.log(0.075), np.log(0.30), N)); MA = rng.normal(M_A, 0.08 * M_A / 1.25, N); RA = R_A * rng.normal(1.0, 0.05, N)
    dilK = np.clip(1 - beta_RP * rng.normal(1.0, 0.15, N), 0.05, 1.0) if beta_RP > 0 else 1.0
    kp = RINFL[0] * R_model(m) * rng.normal(1.0, RINFL[1], N) / RA * np.sqrt(1 - beta_RP)
    Kp = dilK * A.K1(MA, m)
    lrp = np.log10(1.41 * (MA + (m if include_m else 0.0)) / RA ** 3); z = lrp - lr0; sr = np.where(z < 0, slo, shi)
    LK = np.exp(-0.5 * ((K_OBS - Kp) / SK_OBS) ** 2); Lk = np.exp(-0.5 * ((k_obs - kp) / sk_obs) ** 2); Lr = np.exp(-0.5 * (z / sr) ** 2)
    w = LK * Lk
    return dict(all=float(np.mean(w * Lr)), rho=float(np.mean(Lr)), rho_pred_median=float(np.median(1.41 * (MA + (m if include_m else 0.0)) / RA ** 3)),
                rho_pred_K_weighted=float(np.sum(w * 1.41 * (MA + (m if include_m else 0.0)) / RA ** 3) / np.sum(w)))


out = dict(K_obs=[K_OBS, SK_OBS], rho_fit=rho, N=N, branches={})
for plab in ("corr", "raw"):
    B = alt["v3"][plab]; r = B["bright_root_light_conserving"]; tl = B["third_light_H1"]
    R_F = sysj["host"][plab]["R_star"][2]
    res = {}
    for inc in (False, True):
        J0 = joint(1.25, R_F, 0.0, 1.0, inc, 101); J1 = joint(r["M_A"], r["R_A"], r["beta_RP"], tl["rho_factor"], inc, 202)
        res["with_m" if inc else "without_m"] = dict(H0=J0, H1=J1, LR=J1["all"] / J0["all"], LR_rho_alone=J1["rho"] / J0["rho"])
    f = res["with_m"]["LR"] / res["without_m"]["LR"]
    res["stored_LR"] = B["LR_data_H1"]["K_k_rho"]; res["factor_on_LR"] = f; res["LR_fixed_from_stored"] = B["LR_data_H1"]["K_k_rho"] * f
    out["branches"][plab] = res
    print(f"{plab}: stored LR {res['stored_LR']:.3f} | reimplemented without m {res['without_m']['LR']:.3f} | with m {res['with_m']['LR']:.3f} "
          f"| factor {f:.3f} -> LR {res['LR_fixed_from_stored']:.3f}")
    print(f"   rho predicted (K,k-weighted): H0 {res['without_m']['H0']['rho_pred_K_weighted']:.3f} -> {res['with_m']['H0']['rho_pred_K_weighted']:.3f}; "
          f"H1 {res['without_m']['H1']['rho_pred_K_weighted']:.3f} -> {res['with_m']['H1']['rho_pred_K_weighted']:.3f}; fitted {rho[1]:.3f} (H1 third light x{tl['rho_factor']:.3f})")
json.dump(out, open(f"{PROJ}/results/final_density_q_fix.json", "w"), indent=1)
