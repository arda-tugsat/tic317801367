"""EXPLORATORY (2026-12-04, after the third referee round; version 2 after the fourth; NOT pre-registered).

Sensitivity of the first analysis to the depth recovery of its secondary-eclipse scan. night3_occ_flatten.py shows that the
injection test of the first analysis (src/occ_injection.py) left out the first flattening of the four 2-min sectors, so that
its recovery fractions are too high. This script runs the UNCHANGED code of src/seb_factor_v32.py (read as text and executed;
the file itself and its output results/secfactor_v32_317801367.json are not touched): with the recovery of the first
analysis (must reproduce the stored baseline) and with the recovery multiplied by the measured ratios.
The class probabilities of the first analysis are then rescaled and renormalised.

Version 2 (fourth referee round):
  - src/joint_v32.py (lines 129-134) takes THREE numbers from this calculation: the factor of the missing secondary eclipse
    for bound pairs, the rate of such pairs averaged with the weights that contain that factor (rate_lcs), and the
    occultation ratio of a small star on the F star. Version 1 rescaled with the first and the third only. The weight of a
    bound pair is proportional to factor x rate_lcs, that of a small star to the occultation ratio.
  - the correction is a mean over the four phases of the injection test; the calculation is repeated with the correction of
    each phase alone, which gives the spread.
  - the masses of the pairs that the light curve and the scan select (M1_lcs, M2_lcs) are stored for night3_h3_selection.py.
Version 1 (code and output): *_v1_factor_only.*
Output: results/dr4_night3_secfactor_recovery.json
"""
import json, os, sys
import numpy as np
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
SRC = open(f"{PROJ}/src/seb_factor_v32.py", encoding="utf-8").read()
OCCF = json.load(open(f"{PROJ}/results/dr4_night3_occ_flatten.json")); OLD = json.load(open(f"{PROJ}/results/secfactor_v32_317801367.json"))
head = SRC[:SRC.index("OUT = dict(npool=N")]
head = head.replace('HERE = os.path.dirname(os.path.abspath(__file__))', f'HERE = "{PROJ}/src"')
assert "REC_MIN = np.array" in head
PHASES = [str(p) for p in OCCF["phases"]]
res = {}
for tag in ["first_analysis", "corrected"] + [f"phase_{p}" for p in PHASES]:
    g = {"__name__": "secfactor_sens", "__file__": f"{PROJ}/src/seb_factor_v32.py"}
    exec(compile(head, "seb_factor_v32.py", "exec"), g)
    if tag != "first_analysis":
        rat = np.array([OCCF["summary"][f"r{r}"]["ratio_all_mean"] if tag == "corrected" else OCCF["summary"][f"r{r}"]["by_phase"][tag[6:]]["all_sectors"] for r in g["RR"]])
        g["REC_MEAN"] = g["REC_MEAN"] * rat; g["REC_MIN"] = g["REC_MIN"] * rat
    sv = g["seb_variant"](); vv = g["vlms_variant"]()
    res[tag] = dict(recovery=[float(x) for x in g["REC_MEAN"]], SEB_factor=float(sv["factor"]), SEB_rate_lcs=float(sv["rate_lcs"]), VLMS_occ_ratio=float(vv["occ_ratio"]),
                    M1_lcs=sv["M1_lcs"], M2_lcs=sv["M2_lcs"], pairflux_lcs=sv["pairflux_lcs"], n_eff_lcs=sv["n_eff_lcs"])
    print(tag, json.dumps(res[tag]), flush=True)
b = OLD["variants"]["baseline"]; f0 = res["first_analysis"]
assert abs(f0["SEB_factor"] - b["SEB"]["factor"]) < 1e-9 and abs(f0["VLMS_occ_ratio"] - b["VLMS"]["occ_ratio"]) < 1e-9 and abs(f0["SEB_rate_lcs"] - b["SEB"]["rate_lcs"]) < 1e-12, (f0, b["SEB"]["factor"], b["SEB"]["rate_lcs"], b["VLMS"]["occ_ratio"])
rep = json.load(open("C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live/report/report.json")); pr = rep["E"]["prior"]
p = {k: float(pr[k]) for k in ("VLMS", "GP", "BD", "SEB")}; s0 = sum(p.values())


def rescale(r, with_rate=True):
    fs = r["SEB_factor"] / f0["SEB_factor"] * (r["SEB_rate_lcs"] / f0["SEB_rate_lcs"] if with_rate else 1.0); fv = r["VLMS_occ_ratio"] / f0["VLMS_occ_ratio"]
    q = dict(p); q["SEB"] *= fs; q["VLMS"] *= fv; s1 = sum(q.values()); q = {k: v * s0 / s1 for k, v in q.items()}
    return dict(ratio_SEB=float(fs), ratio_VLMS=float(fv), prior=q, prior_odds_pair_over_star=q["SEB"] / q["VLMS"])


c = rescale(res["corrected"]); ph = {t: rescale(res[t]) for t in res if t.startswith("phase_")}
out = dict(version=2, runs=res, ratio_SEB=c["ratio_SEB"], ratio_VLMS=c["ratio_VLMS"], ratio_SEB_rate=float(res["corrected"]["SEB_rate_lcs"] / f0["SEB_rate_lcs"]),
           prior_first_analysis=p, prior_with_corrected_recovery=c["prior"],
           prior_odds_pair_over_star=dict(first=p["SEB"] / p["VLMS"], corrected=c["prior_odds_pair_over_star"]),
           version_1_factor_only=rescale(res["corrected"], with_rate=False), by_phase=ph,
           spread_over_phases=dict(SEB_factor=[min(res[t]["SEB_factor"] for t in ph), max(res[t]["SEB_factor"] for t in ph)], prior_SEB=[min(v["prior"]["SEB"] for v in ph.values()), max(v["prior"]["SEB"] for v in ph.values())],
                                   prior_VLMS=[min(v["prior"]["VLMS"] for v in ph.values()), max(v["prior"]["VLMS"] for v in ph.values())],
                                   prior_odds=[min(v["prior_odds_pair_over_star"] for v in ph.values()), max(v["prior_odds_pair_over_star"] for v in ph.values())]),
           other_variants_first_analysis={k: dict(SEB=v["SEB"]["factor"], VLMS=v["VLMS"]["occ_ratio"]) for k, v in OLD["variants"].items()})
print(json.dumps({k: v for k, v in out.items() if k not in ("other_variants_first_analysis", "runs")}, indent=1))
json.dump(out, open(f"{PROJ}/results/dr4_night3_secfactor_recovery.json", "w"), indent=1)
