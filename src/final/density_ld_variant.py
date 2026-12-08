"""Two checks of the K / radius-ratio / density likelihood ratios after the density fix (density_q_fix.py).

(1) Limb darkening free. The adopted H1/H0 factor (results/final_alternatives_qfix.json; 1.00 for the corrected parallax) uses the
    transit fit with fixed limb darkening (results/fitF_317801367.json). Here it is recomputed with the k and density posteriors of
    the fits with free limb darkening (results/final_fitF_ld_<mode>_long.json). Under H1 the density is first refitted with the
    third light of B, as in the adopted analysis (night3_alternatives.third_light_refit, a limb-darkened refit of the transit
    shape), with the limb darkening of that fit.
(2) The light-conserving solution of H2 (eclipses on the fainter of two bright stars; results/dr4_night3_alternatives.json,
    H2_light_conserving): its joint factor of K, k and density, with and without the mass of the transiting body in the density.
The density prediction includes the mass of the transiting body in every case. Validation: the code reproduces the factor of
density_q_fix.py for the fixed-limb-darkening fit (identical seeds and draws), and, without the mass, the stored H2 factor
(0.205) to Monte Carlo precision.
Output: results/final_density_ld_variant.json
Run through the path redirector:  python -I -B src/final/copyenv.py src/final/density_ld_variant.py
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "dr4"))
import night2_system as S
import night3_alternatives as A

PROJ = "C:/Users/tugsat/Documents/Claude/projects/exoplanet-hunt"
alt0 = json.load(open(f"{PROJ}/results/dr4_night3_alternatives.json"))
alt = json.load(open(f"{PROJ}/results/final_alternatives_qfix.json"))
qfix = json.load(open(f"{PROJ}/results/final_density_q_fix.json"))
chk = json.load(open(f"{PROJ}/results/dr4_night2_advisor_checks.json"))["A_K_outer_fixed"]
K_OBS, SK_OBS = chk["gaia_pipeline"]["corr_1.349"]["K_fixed"]
sysj = json.load(open(f"{PROJ}/results/dr4_night2_system.json"))
t2 = S.bhac15("BHAC15_iso.2mass", 3.0); o2 = np.argsort(t2[:, 0])
R_model = lambda m: np.interp(m, t2[o2, 0], t2[o2, 4])
RINFL = (1.03, 0.05)
N = 2_000_000


def joint(fit, M_A, R_A, beta_RP, rho_factor, seed, include_m=True):
    k_obs, sk_obs = fit["k"][1], (fit["k"][2] - fit["k"][0]) / 2
    rho = fit["rho_star_fit"]; slo, shi = np.log10(rho[1] / rho[0]), np.log10(rho[2] / rho[1])
    rng = np.random.default_rng(seed)
    lr0 = np.log10(rho[1] * rho_factor)
    m = np.exp(rng.uniform(np.log(0.075), np.log(0.30), N)); MA = rng.normal(M_A, 0.08 * M_A / 1.25, N); RA = R_A * rng.normal(1.0, 0.05, N)
    dilK = np.clip(1 - beta_RP * rng.normal(1.0, 0.15, N), 0.05, 1.0) if beta_RP > 0 else 1.0
    kp = RINFL[0] * R_model(m) * rng.normal(1.0, RINFL[1], N) / RA * np.sqrt(1 - beta_RP)
    Kp = dilK * A.K1(MA, m)
    z = np.log10(1.41 * (MA + (m if include_m else 0.0)) / RA ** 3) - lr0; sr = np.where(z < 0, slo, shi)
    LK = np.exp(-0.5 * ((K_OBS - Kp) / SK_OBS) ** 2); Lk = np.exp(-0.5 * ((k_obs - kp) / sk_obs) ** 2); Lr = np.exp(-0.5 * (z / sr) ** 2)
    return float(np.mean(LK * Lk * Lr)), float(np.mean(LK * Lk))


out = dict(N=N, branches={})
fits = {"fixed": json.load(open(f"{PROJ}/results/fitF_317801367.json"))}
for mode in ("free", "prior"):
    fits[mode] = json.load(open(f"{PROJ}/results/final_fitF_ld_{mode}_long.json"))
for br in ("corr", "raw"):
    B = alt["v3"][br]; r = B["bright_root_light_conserving"]; R_F = sysj["host"][br]["R_star"][2]
    res = {}
    for name, fit in fits.items():
        ld = (0.22, 0.31) if name == "fixed" else (fit["u1"][1], fit["u2"][1])
        tl = A.third_light_refit(fit["k"][1], fit["b"][1], fit["aR"][1], r["beta_RP"], ld=ld)
        tlf = B["third_light_H1"]["rho_factor"] if name == "fixed" else tl[3]
        J0, J0kk = joint(fit, 1.25, R_F, 0.0, 1.0, 101); J1, J1kk = joint(fit, r["M_A"], r["R_A"], r["beta_RP"], tlf, 202)
        res[name] = dict(ld=list(ld), third_light_rho_factor=tlf, third_light_rho_factor_recomputed=tl[3], rho_fit_under_H1=fit["rho_star_fit"][1] * tlf,
                         LR=J1 / J0, LR_K_k_only=J1kk / J0kk)
    ref = qfix["branches"][br]["with_m"]["LR"]
    assert abs(res["fixed"]["LR"] / ref - 1) < 1e-9, (res["fixed"]["LR"], ref)          # identical draws: identical result
    p0 = B["cmd_sensitivity"]["variants"]["adopted"]["P_H1"]; odds0 = p0 / (1 - p0)
    for name in ("free", "prior"):
        f = res[name]["LR"] / res["fixed"]["LR"]; o = odds0 * f
        res[name].update(factor_vs_fixed=f, LR_K_k_rho=B["LR_data_H1"]["K_k_rho"] * f, P_H1_adopted_choices=o / (1 + o))
    out["branches"][br] = res
    print(br, json.dumps({n: {k_: (round(v_, 4) if isinstance(v_, float) else v_) for k_, v_ in d.items()} for n, d in res.items()}))

# ---- (2) the light-conserving H2 solution, fixed limb darkening, corrected parallax
h = alt0["H2_light_conserving"]["roots"][0]; tl2 = h["third_light"]; fit = fits["fixed"]
R_F = sysj["host"]["corr"]["R_star"][2]
beta2 = 1 - h["beta_RP_pair"]
J0n, _ = joint(fit, 1.25, R_F, 0.0, 1.0, 303, include_m=False); J2n, _ = joint(fit, h["m1"], h["R1"], beta2, tl2["rho_factor"], 404, include_m=False)
J0m, _ = joint(fit, 1.25, R_F, 0.0, 1.0, 303, include_m=True); J2m, _ = joint(fit, h["m1"], h["R1"], beta2, tl2["rho_factor"], 404, include_m=True)
LRn, LRm = J2n / J0n, J2m / J0m
assert abs(LRn / h["LR_data"] - 1) < 0.05, (LRn, h["LR_data"])                            # reproduces the stored 0.205 to MC precision
f2 = LRm / LRn; LR2 = h["LR_data"] * f2
o2 = h["prior_odds"] * h["LR_timing"] * LR2
out["H2_light_conserving"] = dict(LR_stored=h["LR_data"], LR_without_m_recomputed=LRn, LR_with_m_recomputed=LRm, factor=f2, LR_fixed=LR2,
                                  P_without_colour_before=h["P_without_colour"], P_without_colour=o2 / (1 + o2), LR_K_alone=h["LR_K_alone"])
print("H2 light-conserving:", json.dumps({k_: round(v_, 5) for k_, v_ in out["H2_light_conserving"].items()}))
json.dump(out, open(f"{PROJ}/results/final_density_ld_variant.json", "w"), indent=1)
