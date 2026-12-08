"""EXPLORATORY (2026-12-04, after the third referee round; NOT pre-registered).

Sensitivity of the first analysis to the depth recovery of its secondary-eclipse scan. night3_occ_flatten.py shows that the
injection test of the first analysis (src/occ_injection.py) left out the first flattening of the four 2-min sectors, so that
its recovery fractions are too high. This script runs the UNCHANGED code of src/seb_factor_v32.py (read as text and executed;
the file itself and its output results/secfactor_v32_317801367.json are not touched) twice: with the recovery of the first
analysis (must reproduce the stored baseline) and with the recovery multiplied by the measured ratios.
The class probabilities of the first analysis are then rescaled: p_i -> p_i x (factor_new / factor_old) for the two classes
with a visible secondary eclipse (bound eclipsing pair; low-mass star on the F star), and renormalised.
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
res = {}
for tag in ("first_analysis", "corrected"):
    g = {"__name__": "secfactor_sens", "__file__": f"{PROJ}/src/seb_factor_v32.py"}
    exec(compile(head, "seb_factor_v32.py", "exec"), g)
    if tag == "corrected":
        rat = np.array([OCCF["summary"][f"r{r}"]["ratio_all_mean"] for r in g["RR"]]); g["REC_MEAN"] = g["REC_MEAN"] * rat; g["REC_MIN"] = g["REC_MIN"] * rat
    sv = g["seb_variant"](); vv = g["vlms_variant"]()
    res[tag] = dict(recovery=[float(x) for x in g["REC_MEAN"]], SEB_factor=float(sv["factor"]), VLMS_occ_ratio=float(vv["occ_ratio"]))
    print(tag, res[tag], flush=True)
b = OLD["variants"]["baseline"]
assert abs(res["first_analysis"]["SEB_factor"] - b["SEB"]["factor"]) < 1e-9 and abs(res["first_analysis"]["VLMS_occ_ratio"] - b["VLMS"]["occ_ratio"]) < 1e-9, (res["first_analysis"], b["SEB"]["factor"], b["VLMS"]["occ_ratio"])
rep = json.load(open("C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live/report/report.json")); pr = rep["E"]["prior"]
p = {k: float(pr[k]) for k in ("VLMS", "GP", "BD", "SEB")}; s0 = sum(p.values())
fs = res["corrected"]["SEB_factor"] / res["first_analysis"]["SEB_factor"]; fv = res["corrected"]["VLMS_occ_ratio"] / res["first_analysis"]["VLMS_occ_ratio"]
q = dict(p); q["SEB"] *= fs; q["VLMS"] *= fv; s1 = sum(q.values()); q = {k: v * s0 / s1 for k, v in q.items()}
out = dict(runs=res, ratio_SEB=float(fs), ratio_VLMS=float(fv), prior_first_analysis=p, prior_with_corrected_recovery=q, prior_odds_pair_over_star=dict(first=p["SEB"] / p["VLMS"], corrected=q["SEB"] / q["VLMS"]),
           other_variants_first_analysis={k: dict(SEB=v["SEB"]["factor"], VLMS=v["VLMS"]["occ_ratio"]) for k, v in OLD["variants"].items()})
print(json.dumps({k: v for k, v in out.items() if k != "other_variants_first_analysis"}, indent=1))
json.dump(out, open(f"{PROJ}/results/dr4_night3_secfactor_recovery.json", "w"), indent=1)
