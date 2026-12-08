"""Apply the density fix of density_q_fix.py to every bright-B (H1) probability stored by night3_alternatives.py.

The odds of H1 against H0 are a product: prior x timing x LR(K, k, density) x colour. The fix changes only LR(K, k, density),
by the factor f of results/final_density_q_fix.json (one per parallax branch), so every stored odds is multiplied by f and every
probability is recomputed from its odds. Fields changed per branch (v3/corr and v3/raw):
  LR_data_H1.K_k_rho, LR_data_H1.rho_alone, joint_H0.rho_pred, joint_H1.rho_pred,
  P_H1[*].odds / P_H1 / without_colour, cmd_sensitivity.other_factors, cmd_sensitivity.variants[*].P_H1 / P_H1_bias_subtracted.
Nothing else is touched (H2 and H3 use the likelihood of K alone; the light-conserving H2 variant is not printed in the final
paper). Input and output: results/dr4_night3_alternatives.json -> results/final_alternatives_qfix.json
"""
import copy, json

PROJ = "C:/Users/tugsat/Documents/Claude/projects/exoplanet-hunt"
alt = json.load(open(f"{PROJ}/results/dr4_night3_alternatives.json"))
fix = json.load(open(f"{PROJ}/results/final_density_q_fix.json"))
sysj = json.load(open(f"{PROJ}/results/dr4_night2_system.json"))
M_AB = float(json.load(open(f"{PROJ}/results/dr4_night3_masses.json"))["M_Ab"][2])
out = copy.deepcopy(alt)
scale_p = lambda p, f: (f * p / (1 - p)) / (1 + f * p / (1 - p))
log = {}
for br in ("corr", "raw"):
    B = out["v3"][br]; fx = fix["branches"][br]; f = fx["factor_on_LR"]
    B["LR_data_H1"]["K_k_rho"] *= f
    B["LR_data_H1"]["rho_alone"] *= fx["with_m"]["LR_rho_alone"] / fx["without_m"]["LR_rho_alone"]
    R_F = sysj["host"][br]["R_star"][2]; r = B["bright_root_light_conserving"]
    B["joint_H0"]["rho_pred"] = 1.41 * (1.25 + M_AB) / R_F ** 3
    B["joint_H1"]["rho_pred"] = 1.41 * (r["M_A"] + r["m_b"]) / r["R_A"] ** 3
    for v in B["P_H1"].values():
        v["odds"] *= f; v["P_H1"] = v["odds"] / (1 + v["odds"]); v["without_colour"] = scale_p(v["without_colour"], f)
    cs = B["cmd_sensitivity"]; cs["other_factors"] *= f
    for v in cs["variants"].values():
        for key in ("P_H1", "P_H1_bias_subtracted"):
            if key in v and v[key] is not None:
                v[key] = scale_p(v[key], f)
    log[br] = dict(factor=f, LR_K_k_rho=B["LR_data_H1"]["K_k_rho"], rho_pred_H0=B["joint_H0"]["rho_pred"], rho_pred_H1=B["joint_H1"]["rho_pred"],
                   P_H1_adopted=cs["variants"]["adopted"]["P_H1"], P_H1_adopted_before=alt["v3"][br]["cmd_sensitivity"]["variants"]["adopted"]["P_H1"])
out["qfix"] = dict(note=__doc__.strip().split("\n")[0], M_Ab=M_AB, branches=log)
json.dump(out, open(f"{PROJ}/results/final_alternatives_qfix.json", "w"), indent=1, default=float)
for br, l in log.items():
    print(br, {k: round(v, 5) for k, v in l.items()})
