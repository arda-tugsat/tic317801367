"""EXPLORATORY (2026-12-04; NOT pre-registered): what IS the 11.62-day companion? Velocity and radius together.

Three classes, as in the paper: giant planet (0.3-13 M_Jup), brown dwarf (13 M_Jup - 0.075 Msun), star (0.075-0.20 Msun).
Prior: the paper's v3.2 class probabilities for "transit on the F star" (planet 0.173, brown dwarf 0.143, star 0.655),
log-uniform in mass inside each class. Two independent measurements:
  K    the F star's velocity semi-amplitude at the TESS period and phase (several versions, see below);
  R_b  the companion's radius = (Rp/R*) x R*, with R* from Gaia DR4 (two parallax zero points).
Radius model: stars and brown dwarfs follow BHAC15 at the system's age (1-8 Gyr, weights below) with a radius-inflation
allowance of +3 +- 5 %; planets have radii 1.15 +- 0.20 R_Jup (warm Jupiters at ~1100 K).
Also: the fourth-star limits of night2_gaia_image.py and night2_accel.py converted to masses.
Output: results/dr4_night2_synthesis.json

v2 (2026-12-04, after the science referee's report on paper v4): v1 used the radius twice. The class priors above are the
v3.2 POSTERIORS, and those already contain the likelihood of the measured radius for each class (src/nature_v3.py:
w_c = R_c x L_R,c x L_occ,c x F_Fe,c). Multiplying them by a radius likelihood again counted the radius twice. v2 divides the
old radius likelihood out of the prior (PRIOR_R1) wherever the new radius likelihood is applied; the velocity-only numbers
keep the v3.2 prior as it is. This is a first-order correction, because the v3.2 values are averages over draws.
v1 code and output: night2_synthesis_v1_radius_counted_twice.py, dr4_night2_synthesis_v1_radius_counted_twice.json

v3 (2026-12-04, second referee round): the "velocity only" numbers of v2 still contained the radius, through the v3.2 prior.
v3 adds K_only_radius_free_prior: the prior with the old radius likelihood divided out, times the velocity likelihood, and
nothing else. The v2 entry K_only is kept under its name. v2 code and output: *_v2_K_only_with_radius_in_prior.*
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_system as S

PROJ = S.PROJ
MJ = S.MJ
RJ = 0.10276          # Rsun; IAU nominal equatorial radius of Jupiter (71,492 km), the paper's convention. Was 0.10045 (mean radius) until 01:58
AGES = {1.0: 0.15, 2.0: 0.25, 3.0: 0.30, 5.0: 0.25, 8.0: 0.05}
# v4 (2026-12-04, second referee round): "python night2_synthesis.py radius_sys" repeats everything with a further fractional
# uncertainty of the radius, read from results/dr4_night3_refit_modulation.json (the depth of the transit depends on how the
# neighbour's spot signal is treated; first from dr4_night3_depth_check.json, 3.1 %, then with the dilution, 6.2 %), and writes dr4_night2_synthesis_radius_sys.json. Without the argument nothing changes.
# v5 (2026-12-04, fourth referee round): the arguments are flags and can be combined. Without any argument nothing changes, and
# "radius_sys" alone gives the output of v4.
#   radius_shift  the radius itself larger by the largest departure of k among the refits (k_systematic_fraction): in which direction do
#                 the class limits move? -> ..._radius_shift.json
#   prior_corr    the pre-DR4 class probabilities with the corrected calibration of the secondary-eclipse scan
#                 (results/dr4_night3_secfactor_recovery.json) in place of the frozen ones -> ..._prior_corr.json
FLAGS = set(sys.argv[1:]); assert FLAGS <= {"radius_sys", "radius_shift", "prior_corr"}, FLAGS
R_SYS = 0.0; R_SHIFT = 0.0; OUT_TAG = ""
if "radius_sys" in FLAGS:
    R_SYS = float(json.load(open(f"{S.PROJ}/results/dr4_night3_refit_modulation.json"))["summary"]["k_uncertainty_total"]); OUT_TAG += "_radius_sys"   # largest departure of k among the refits with the modulation in the model and the depth check, and the precision of the dilution test, in quadrature (third referee round)
if "radius_shift" in FLAGS:
    R_SHIFT = float(json.load(open(f"{S.PROJ}/results/dr4_night3_refit_modulation.json"))["summary"]["k_systematic_fraction"]); OUT_TAG += "_radius_shift"
PRIOR = {"planet": (0.3 * MJ, 13 * MJ, 0.1726), "brown dwarf": (13 * MJ, 0.075, 0.1434), "star": (0.075, 0.20, 0.6554)}
if "prior_corr" in FLAGS:
    _pc = json.load(open(f"{S.PROJ}/results/dr4_night3_secfactor_recovery.json")); assert _pc.get("version") == 2; _pc = _pc["prior_with_corrected_recovery"]
    PRIOR = {"planet": (0.3 * MJ, 13 * MJ, _pc["GP"]), "brown dwarf": (13 * MJ, 0.075, _pc["BD"]), "star": (0.075, 0.20, _pc["VLMS"])}; OUT_TAG += "_prior_corr"
_nat = json.load(open(f"{PROJ}/results/nature_v3_317801367.json"))
L_R_OLD = {"planet": _nat["samples"]["GP"]["L"], "brown dwarf": _nat["samples"]["BD"]["L"], "star": _nat["VLMS"]["infl1.6_ecc"]["L_R"]}   # radius likelihoods inside the v3.2 posteriors
_w = {c: PRIOR[c][2] / L_R_OLD[c] for c in PRIOR}
PRIOR_R1 = {c: (PRIOR[c][0], PRIOR[c][1], _w[c] / sum(_w.values())) for c in PRIOR}          # prior for calculations that apply the radius themselves


def K_of(m, M1, inc):
    return (2 * np.pi * S.G_SI / (S.P_IN * S.DAY)) ** (1 / 3) * m * S.MSUN * np.sin(inc) / ((M1 + m) * S.MSUN) ** (2 / 3) / 1e3


def age_sensitivity(Ks, Rs, rng, N=120000):
    """Does "b is not a brown dwarf" survive if the system is YOUNG? (young brown dwarfs are still large)

    The main calculation assumes ages of 1-8 Gyr. Here the age is drawn from three priors that reach down to 50 Myr and
    the radius of a star / brown dwarf is interpolated in BHAC15 over (log age, mass):
      "gaia_flame"   split log-normal, median 2.95 Gyr, 16-84 % = 1.48-4.97 Gyr (Gaia DR4 FLAME age of the F star)
      "uniform"      uniform in age, 0.05-6 Gyr (constant star formation, no information from the star itself)
      "log_uniform"  log-uniform, 0.05-6 Gyr (deliberately hostile: a third of the weight below 0.25 Gyr)
    """
    ages = [0.05, 0.08, 0.1, 0.12, 0.2, 0.3, 0.4, 0.5, 0.625, 0.8, 1.0, 2.0, 3.0, 4.0, 5.0, 8.0]
    mgrid = np.exp(np.linspace(np.log(0.012), np.log(0.30), 240))
    Rg = np.array([np.interp(mgrid, t[:, 0], t[:, 4]) for t in (S.bhac15("BHAC15_iso.2mass", a) for a in ages)])
    la = np.log(ages); lm = np.log(mgrid)

    def R_of(m, age):
        x = np.interp(np.log(age), la, np.arange(len(ages))); i = np.clip(np.floor(x).astype(int), 0, len(ages) - 2); fx = x - i
        y = np.interp(np.log(m), lm, np.arange(len(mgrid))); j = np.clip(np.floor(y).astype(int), 0, len(mgrid) - 2); fy = y - j
        return (Rg[i, j] * (1 - fx) * (1 - fy) + Rg[i + 1, j] * fx * (1 - fy) + Rg[i, j + 1] * (1 - fx) * fy + Rg[i + 1, j + 1] * fx * fy)

    def draw_age(kind, n):
        if kind == "gaia_flame":
            z = rng.normal(0, 1, n)
            return np.clip(2.95 * np.exp(np.where(z < 0, 0.690, 0.522) * z), 0.05, 8.0)
        if kind == "uniform":
            return rng.uniform(0.05, 6.0, n)
        return np.exp(rng.uniform(np.log(0.05), np.log(6.0), n))

    res = {}
    print("\nage sensitivity of the class probabilities (planet / brown dwarf / star), K + radius:")
    for kind in ("gaia_flame", "uniform", "log_uniform"):
        rows = {}
        for klab, (K0, sK) in Ks.items():
            for rlab, rq in Rs.items():
                R0 = rq[2] * (1.0 + R_SHIFT); sR = float(np.hypot((rq[3] - rq[1]) / 2, R_SYS * rq[2]))
                for like in ("gauss", "student_t4"):
                    w = {}; young = {}
                    for c, (lo, hi, p0) in PRIOR_R1.items():
                        m = np.exp(rng.uniform(np.log(lo), np.log(hi), N))
                        M1 = rng.normal(1.25, 0.08, N); ii = np.radians(rng.normal(87.65, 0.45, N))
                        z = (K0 - K_of(m, M1, ii)) / sK
                        LK = np.exp(-0.5 * z ** 2) if like == "gauss" else (1 + z ** 2 / 4) ** (-2.5)
                        age = draw_age(kind, N)
                        if c == "planet":
                            Rm = np.full(N, 1.15 * RJ); sig = np.hypot(sR, 0.20 * RJ)
                        else:
                            Rm = 1.03 * R_of(m, age); sig = np.hypot(sR, 0.05 * Rm)
                        L = LK * np.exp(-0.5 * ((R0 - Rm) / sig) ** 2) / sig
                        w[c] = p0 * float(np.mean(L)); young[c] = p0 * float(np.mean(L * (age < 0.3)))
                    tot = sum(w.values())
                    rows[f"K={klab} | R={rlab} | {like}"] = dict(**{c: w[c] / tot for c in w}, P_age_lt_0p3_and_bd=young["brown dwarf"] / tot, P_age_lt_0p3=sum(young.values()) / tot)
        bd = np.array([v["brown dwarf"] for v in rows.values()]); pl = np.array([v["planet"] for v in rows.values()]); yg = np.array([v["P_age_lt_0p3"] for v in rows.values()])
        prior_young = float(np.mean(draw_age(kind, 400000) < 0.3))
        res[kind] = dict(rows=rows, brown_dwarf=[float(bd.min()), float(np.median(bd)), float(bd.max())], planet=[float(pl.min()), float(np.median(pl)), float(pl.max())],
                         prior_P_age_lt_0p3=prior_young, posterior_P_age_lt_0p3=[float(yg.min()), float(np.median(yg)), float(yg.max())])
        print(f"  age prior {kind:12s} (prior P(age < 0.3 Gyr) = {prior_young:.3f}): brown dwarf min/median/max = {bd.min():.2e} / {np.median(bd):.2e} / {bd.max():.2e};  "
              f"planet {pl.min():.1e} / {np.median(pl):.1e} / {pl.max():.1e};  posterior P(age < 0.3 Gyr) median {np.median(yg):.4f}")
    print("  BHAC15 radius (Rsun) of 0.060 / 0.075 / 0.090 / 0.115 Msun at 0.1, 0.2, 0.5, 1, 3 Gyr:")
    for a in (0.1, 0.2, 0.5, 1.0, 3.0):
        print(f"     {a:4.1f} Gyr: " + " / ".join(f"{float(R_of(np.array([m_]), np.array([a]))[0]):.3f}" for m_ in (0.060, 0.075, 0.090, 0.115)))
    return res


def main():
    rng = np.random.default_rng(5)
    sysj = json.load(open(f"{PROJ}/results/dr4_night2_system.json"))
    spec = json.load(open(f"{PROJ}/results/dr4_night2_rvs_spectra.json"))
    iso = {a: S.bhac15("BHAC15_iso.2mass", a) for a in AGES}
    Ks = dict(sysj["inputs"]["K_kms"])
    Ks["spectra_CaT_template"] = spec["real"]["B_parametric_CaT"]["K_joint"]
    Ks["spectra_leave_one_out"] = spec["real"]["A_leave_one_out"]["K_joint"]
    # added after the referee's report: the outer orbit FIXED at its astrometric amplitude and the RV-chosen node (lowest BIC
    # of the three trend models in every RV set; night2_advisor_checks.py)
    chk = json.load(open(f"{PROJ}/results/dr4_night2_advisor_checks.json"))["A_K_outer_fixed"]
    for lab, key in (("outer_fixed/gaia_pipeline", "gaia_pipeline"), ("outer_fixed/spectra_CaT", "spectra_CaT_template"), ("outer_fixed/spectra_leave_one_out", "spectra_leave_one_out")):
        Ks[lab] = chk[key]["corr_1.349"]["K_fixed"]
    Rs = {"corr (741 pc)": sysj["inner"]["joint"]["R_b_Rsun[corr]"], "raw (779 pc)": sysj["inner"]["joint"]["R_b_Rsun[raw]"]}
    out = dict(K_inputs=Ks, R_b_inputs={k: dict(median=v[2], sigma=(v[3] - v[1]) / 2) for k, v in Rs.items()}, ages=AGES, prior={c: v[2] for c, v in PRIOR.items()}, prior_radius_divided_out={c: v[2] for c, v in PRIOR_R1.items()}, radius_likelihood_in_v32={c: float(v) for c, v in L_R_OLD.items()}, classes={}, mass={})
    N = 60000
    for klab, (K0, sK) in Ks.items():
        for rlab, rq in Rs.items():
            R0 = rq[2] * (1.0 + R_SHIFT); sR = float(np.hypot((rq[3] - rq[1]) / 2, R_SYS * rq[2]))
            for like in ("gauss", "student_t4"):
                wK, wKR, wK0, post_m = {}, {}, {}, []
                for c, (lo, hi, p0) in PRIOR.items():
                    m = np.exp(rng.uniform(np.log(lo), np.log(hi), N))
                    M1 = rng.normal(1.25, 0.08, N); ii = np.radians(rng.normal(87.65, 0.45, N))
                    z = (K0 - K_of(m, M1, ii)) / sK
                    LK = np.exp(-0.5 * z ** 2) if like == "gauss" else (1 + z ** 2 / 4) ** (-2.5)
                    if c == "planet":
                        Rm = np.full(N, 1.15 * RJ); sig = np.hypot(sR, 0.20 * RJ)
                    else:
                        age = rng.choice(list(AGES), N, p=list(AGES.values()))
                        Rm = np.empty(N)
                        for a in AGES:
                            k = age == a
                            Rm[k] = np.interp(m[k], iso[a][:, 0], iso[a][:, 4])
                        Rm = 1.03 * Rm; sig = np.hypot(sR, 0.05 * Rm)
                    LR = np.exp(-0.5 * ((R0 - Rm) / sig) ** 2) / sig
                    p0r = PRIOR_R1[c][2]
                    wK[c] = p0 * float(np.mean(LK)); wKR[c] = p0r * float(np.mean(LK * LR)); wK0[c] = p0r * float(np.mean(LK))
                    post_m.append((m, p0r * LK * LR / N))
                tK, tKR = sum(wK.values()), sum(wKR.values())
                key = f"K={klab} | R={rlab} | {like}"
                out["classes"][key] = dict(K_only={c: wK[c] / tK for c in wK}, K_and_radius={c: wKR[c] / tKR for c in wKR}, K_only_radius_free_prior={c: wK0[c] / sum(wK0.values()) for c in wK0})
                mm = np.concatenate([x[0] for x in post_m]); ww = np.concatenate([x[1] for x in post_m]); o = np.argsort(mm); cs = np.cumsum(ww[o]) / ww.sum()
                out["mass"][key] = [float(np.interp(q_, cs, mm[o])) for q_ in (0.025, 0.16, 0.5, 0.84, 0.975)]
    # compact table
    print("class probabilities for the 11.62-d companion  (planet / brown dwarf / star)")
    for key, v in out["classes"].items():
        a, b = v["K_only"], v["K_and_radius"]
        print(f"  {key:66s} K only: {a['planet']:.1e} / {a['brown dwarf']:.4f} / {a['star']:.4f}   K + radius: {b['planet']:.1e} / {b['brown dwarf']:.5f} / {b['star']:.5f}   mass {out['mass'][key][2]:.3f} ({out['mass'][key][1]:.3f}-{out['mass'][key][3]:.3f})")
    bd = [v["K_and_radius"]["brown dwarf"] for v in out["classes"].values()]; pl = [v["K_and_radius"]["planet"] for v in out["classes"].values()]
    bdK = [v["K_only"]["brown dwarf"] for v in out["classes"].values()]; plK = [v["K_only"]["planet"] for v in out["classes"].values()]
    med = [out["mass"][k][2] for k in out["mass"]]
    bd0 = [v["K_only_radius_free_prior"]["brown dwarf"] for v in out["classes"].values()]; pl0 = [v["K_only_radius_free_prior"]["planet"] for v in out["classes"].values()]
    out["summary_radius_free_prior_K_only"] = dict(P_brown_dwarf=[float(min(bd0)), float(np.median(bd0)), float(max(bd0))], P_planet=[float(min(pl0)), float(np.median(pl0)), float(max(pl0))])
    out["summary"] = dict(P_brown_dwarf_K_and_R=[float(min(bd)), float(np.median(bd)), float(max(bd))], P_planet_K_and_R=[float(min(pl)), float(np.median(pl)), float(max(pl))],
                          P_brown_dwarf_K_only=[float(min(bdK)), float(np.median(bdK)), float(max(bdK))], P_planet_K_only=[float(min(plK)), float(np.median(plK)), float(max(plK))],
                          mass_median_range=[float(min(med)), float(max(med))])
    print(f"summary (min / median / max over all {len(out['classes'])} combinations):", json.dumps(out["summary"]))

    # ---- radius alone: which mass does the measured radius pick? (age-weighted BHAC15, 3 % +- 5 % inflation)
    mg = np.linspace(0.05, 0.25, 801); rad = {}
    for rlab, rq in Rs.items():
        R0 = rq[2] * (1.0 + R_SHIFT); sR = float(np.hypot((rq[3] - rq[1]) / 2, R_SYS * rq[2]))
        L = np.zeros_like(mg)
        for a, w in AGES.items():
            Rm = 1.03 * np.interp(mg, iso[a][:, 0], iso[a][:, 4]); sig = np.hypot(sR, 0.05 * Rm)
            L += w * np.exp(-0.5 * ((R0 - Rm) / sig) ** 2) / sig
        cs = np.cumsum(L / mg); cs /= cs[-1]                    # log-uniform mass prior
        rad[rlab] = [float(np.interp(q_, cs, mg)) for q_ in (0.025, 0.16, 0.5, 0.84, 0.975)]
        print(f"mass from the radius alone [{rlab}]: {rad[rlab][2]:.3f} ({rad[rlab][1]:.3f}-{rad[rlab][3]:.3f}) Msun; radius of a 0.075-Msun object at 1/3/8 Gyr: "
              + ", ".join(f"{np.interp(0.075, iso[a][:, 0], iso[a][:, 4]):.3f}" for a in (1.0, 3.0, 8.0)) + f" Rsun vs measured {R0:.3f} +- {sR:.3f}")
    out["mass_from_radius_alone"] = rad

    # ---- fourth-star limits -> masses (BHAC15, 3 Gyr, Gaia G)
    isoG = S.bhac15("BHAC15_iso.GAIA", 3.0)
    MG = isoG[:, -3]; Mm = isoG[:, 0]; o = np.argsort(MG)
    MG_F = 13.088947 - 5 * np.log10(741.0 / 10) - 0.2427
    img = json.load(open(f"{PROJ}/results/dr4_night2_gaia_image.json"))
    lim = []
    for lab in ("AF", "SM"):
        L = img[lab]["limit_5sigma"]
        for rho, dg in zip(L["rho_mas"], L["delta_G_mag_conservative"]):
            lim.append(dict(source=lab, rho_mas=rho, sep_au=rho * 0.741, delta_G=dg, mass_limit_Msun=float(np.interp(MG_F + dg, MG[o], Mm[o]))))
    out["fourth_star_image_limits"] = lim; out["abs_G_of_F_star"] = float(MG_F)
    print(f"\nfourth star, from Gaia's raw images (M_G of the F star = {MG_F:.2f}; BHAC15 3 Gyr):")
    for r_ in (120, 180, 255, 300, 345, 495, 645):
        k = min((x for x in lim if x["source"] == "AF"), key=lambda x: abs(x["rho_mas"] - r_))
        print(f"   {k['rho_mas']:5.0f} mas = {k['sep_au']:5.0f} au: brighter than dG {k['delta_G']:.1f} excluded -> stars above {k['mass_limit_Msun']:.2f} Msun")
    for r_ in (750, 800, 900, 1000, 1250, 1500, 2000):
        k = min((x for x in lim if x["source"] == "SM"), key=lambda x: abs(x["rho_mas"] - r_))
        print(f"   {k['rho_mas']:5.0f} mas = {k['sep_au']:5.0f} au: brighter than dG {k['delta_G']:.1f} excluded -> stars above {k['mass_limit_Msun']:.2f} Msun")
    acc = json.load(open(f"{PROJ}/results/dr4_night2_accel.json"))
    out["fourth_body_acceleration_limits"] = acc["mass_limit_95"]
    out["age_sensitivity"] = age_sensitivity(Ks, Rs, rng)
    out["radius_systematic_fraction"] = R_SYS; out["radius_shift_fraction"] = R_SHIFT; out["flags"] = sorted(FLAGS)
    json.dump(out, open(f"{PROJ}/results/dr4_night2_synthesis{OUT_TAG}.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
