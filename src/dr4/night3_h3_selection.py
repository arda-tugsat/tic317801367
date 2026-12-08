"""EXPLORATORY (2026-12-04, after the fourth referee round; NOT pre-registered).

H3 of night3_alternatives.py (the eclipses are on a bound pair on a wider orbit) draws its pairs from the masses that the light
curve and the secondary-eclipse scan selected in the first analysis: a primary of 1.08 +- 0.11 Msun (M1_lcs of
src/seb_factor_v32.py) with an M dwarf of 0.20 +- 0.025 Msun. That selection used the uncorrected recovery of the scan
(night3_occ_flatten.py). With the corrected recovery the scan excludes fewer pairs with a visible secondary eclipse, and the
selected primaries are lighter and fainter. Found by the science referee of the fourth round.

This script repeats the H3 block of night3_alternatives.py (lines 388-415, copied; own random numbers) for both selections:
  first      1.08 +- 0.11 and 0.20 +- 0.025 Msun, as in night3_alternatives.py; must reproduce its stored H3 numbers;
  corrected  the primary from M1_lcs of the corrected run of night3_secfactor_recovery.py (median, half the 16-84 % range);
             the M dwarf shifted by the change of the median of M2_lcs, same width.
and gives the probabilities of H2 and H3 with the corrected pre-DR4 odds of a bound pair, for both selections.
Output: results/dr4_night3_h3_selection.json
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night3_alternatives as ALT
import night3_cmd as CMD

PROJ, LIVE, PLX = ALT.PROJ, ALT.LIVE, ALT.PLX
M_F = 1.25
EXN = "neighbours: F and G stars within 1 deg and 75 pc in distance"


def main():
    chk = json.load(open(f"{PROJ}/results/dr4_night2_advisor_checks.json"))["A_K_outer_fixed"]; K_OBS, SK_OBS = chk["gaia_pipeline"]["corr_1.349"]["K_fixed"]
    syn = json.load(open(f"{PROJ}/results/dr4_night2_synthesis.json")); acc = json.load(open(f"{PROJ}/results/dr4_night2_accel.json")); wid = json.load(open(f"{PROJ}/results/dr4_night2_gaia_width.json"))
    alt = json.load(open(f"{PROJ}/results/dr4_night3_alternatives.json")); SF = json.load(open(f"{PROJ}/results/dr4_night3_secfactor_recovery.json")); assert SF["version"] == 2
    Mi, Gi, RPi = ALT.iso()
    flux = lambda m, band="G": 10 ** (-0.4 * np.interp(m, Mi, Gi if band == "G" else RPi))          # ALT.flux without reading the isochrone at every call
    assert abs(flux(1.0) - ALT.flux(1.0)) < 1e-15 and abs(flux(0.3, "RP") - ALT.flux(0.3, "RP")) < 1e-15
    dens = lambda Kp: float(np.mean(np.exp(-0.5 * ((K_OBS - Kp) / SK_OBS) ** 2)))

    def block(m1_med, m1_sig, m2_med, m2_sig, seed, n=400000):
        rng = np.random.default_rng(seed)
        mr = np.array(syn["mass_from_radius_alone"]["corr (741 pc)"], float); m_b = rng.normal(mr[len(mr) // 2], (mr[-2] - mr[1]) / 2, n)
        L0K = dens(ALT.K1(rng.normal(1.25, 0.08, n), np.clip(m_b, 0.05, 0.3)))
        m1p = np.clip(rng.normal(m1_med, m1_sig, n), 0.7, 1.39); m2p = np.clip(rng.normal(m2_med, m2_sig, n), 0.1, 0.4)
        bRPp = flux(m1p, "RP") / (flux(M_F, "RP") + flux(m1p, "RP")); K_blend = bRPp * ALT.K1(m1p, m2p); L3K = dens(K_blend)
        MGF = syn["abs_G_of_F_star"]; Dpc = 1000.0 / PLX
        a = 10 ** rng.normal(np.log10(55.0), 1.52, n); keep = (a > 7) & (a < 20000); a = a[keep]; m1 = m1p[keep]; mtot = m1 + m2p[keep]
        s_ = a * np.sqrt(1 - rng.uniform(-1, 1, len(a)) ** 2); sm = s_ / Dpc * 1000.0
        dG = -2.5 * np.log10(flux(m1) / flux(M_F)); f = 10 ** (-0.4 * dG)
        ra, ma = np.array(acc["mass_limit_95"]["r_au"]), np.array(acc["mass_limit_95"]["m4_Msun"])
        d_acc = (a <= ra.max()) & (mtot > np.interp(a, ra, ma)); d_wid = (sm >= 15) & (sm <= 90) & (f / (1 + f) ** 2 * sm ** 2 > wid["fs2_limit_mas2_99p7"])
        Lm = syn["fourth_star_image_limits"]; rho_ = np.array([x["rho_mas"] for x in Lm]); dgl = np.array([x["delta_G"] for x in Lm]); oo = np.argsort(rho_)
        d_img = (sm >= rho_.min()) & (sm <= rho_.max()) & (dG < np.interp(sm, rho_[oo], dgl[oo])); d_cat = (sm > 2000)
        det = d_acc | d_wid | d_img | d_cat; f_esc = float(1 - det.mean()); bet3 = float(np.median(f / (1 + f)))
        C3 = CMD.likelihood_ratio(bet3, PLX); _c = CMD.likelihood_ratio(bet3, PLX, correlated=True)
        lrc = {kk: max(C3["LR_by_prior"][kk], _c["LR_by_prior"][kk]) for kk in C3["LR_by_prior"]}
        return dict(selection=dict(m1=[m1_med, m1_sig], m2=[m2_med, m2_sig]), n=int(len(a)), escape_fraction=f_esc, delta_G_of_pair=[float(x) for x in np.percentile(dG, [16, 50, 84])],
                    K_pred=[float(np.mean(K_blend)), float(np.std(K_blend))], LR_amplitude=L3K / L0K, beta_G=bet3, LR_colour=lrc, LR_colour_at_AG_0=max(C3["LR_at_AG_0"], _c["LR_at_AG_0"]))

    f0, fc = SF["runs"]["first_analysis"], SF["runs"]["corrected"]
    first = block(1.08, 0.11, 0.20, 0.025, seed=21)
    H3s = alt["H3"]
    print("first selection:", json.dumps({k: v for k, v in first.items() if k != "LR_colour"})); print("stored H3:      ", json.dumps({k: H3s[k] for k in ("n", "escape_fraction", "delta_G_of_pair", "K_pred", "LR_amplitude")}))
    assert abs(first["escape_fraction"] / H3s["escape_fraction"] - 1) < 0.06 and abs(first["LR_amplitude"] / H3s["LR_amplitude"] - 1) < 0.02 and abs(first["K_pred"][0] - H3s["K_pred"][0]) < 0.03 and abs(first["LR_colour"][EXN] / H3s["cmd"]["LR_by_prior"][EXN] - 1) < 0.05
    m1c = [fc["M1_lcs"][1], (fc["M1_lcs"][2] - fc["M1_lcs"][0]) / 2]; m2c = [0.20 + fc["M2_lcs"][1] - f0["M2_lcs"][1], 0.025]
    assert abs(f0["M1_lcs"][1] - 1.08) < 0.005 and abs((f0["M1_lcs"][2] - f0["M1_lcs"][0]) / 2 - 0.11) < 0.005, f0["M1_lcs"]          # the numbers typed into night3_alternatives.py are those of the first analysis
    corr = block(m1c[0], m1c[1], m2c[0], m2c[1], seed=22)
    print("corrected selection:", json.dumps({k: v for k, v in corr.items() if k != "LR_colour"}))
    # probabilities, as in night3_alternatives.py lines 468-474
    H2 = alt["H2"]; pri0, pric = SF["prior_first_analysis"], SF["prior_with_corrected_recovery"]

    def probs(pri, h3):
        w2 = pri["SEB"] * H2["LR_timing"] * H2["LR_amplitude"]; w3 = pri["SEB"] * h3["escape_fraction"] * h3["LR_amplitude"]; ps = pri["VLMS"]
        w2c = w2 * H2["cmd"]["LR_by_prior"][EXN]; w3c = w3 * h3["LR_colour"][EXN]
        return dict(without_colour=dict(P_H2=w2 / (ps + w2 + w3), P_H3=w3 / (ps + w2 + w3), P_on_F=ps / (ps + w2 + w3)), with_colour_neighbours=dict(P_H2=w2c / (ps + w2c + w3c), P_H3=w3c / (ps + w2c + w3c), P_on_F=ps / (ps + w2c + w3c)))

    stored_h3 = dict(escape_fraction=H3s["escape_fraction"], LR_amplitude=H3s["LR_amplitude"], LR_colour=H3s["cmd"]["LR_by_prior"])
    P = dict(first_priors_stored_H3=probs(pri0, stored_h3), corrected_priors_stored_H3=probs(pric, stored_h3), corrected_priors_first_selection=probs(pric, first), corrected_priors_corrected_selection=probs(pric, corr))
    st = alt["P_eclipses_on_F"][EXN]["without_colour"]; assert abs(P["first_priors_stored_H3"]["without_colour"]["P_H3"] - st["P_H3"]) < 1e-12 and abs(P["first_priors_stored_H3"]["without_colour"]["P_H2"] - st["P_H2"]) < 1e-12
    for k, v in P.items():
        w = v["without_colour"]; print(f"{k:40s} H2 {100 * w['P_H2']:.4f} %  H3 {100 * w['P_H3']:.4f} %  on F {100 * w['P_on_F']:.3f} %")
    json.dump(dict(first_selection=first, corrected_selection=corr, stored_H3={k: H3s[k] for k in ("n", "escape_fraction", "delta_G_of_pair", "K_pred", "LR_amplitude")}, M1_lcs=dict(first=f0["M1_lcs"], corrected=fc["M1_lcs"]),
                   M2_lcs=dict(first=f0["M2_lcs"], corrected=fc["M2_lcs"]), pairflux_lcs=dict(first=f0["pairflux_lcs"], corrected=fc["pairflux_lcs"]), n_eff_lcs=dict(first=f0["n_eff_lcs"], corrected=fc["n_eff_lcs"]), probabilities=P),
              open(f"{PROJ}/results/dr4_night3_h3_selection.json", "w"), indent=1)


if __name__ == "__main__":
    main()
