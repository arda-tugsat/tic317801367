"""Control of night3_class_quad.py: the Monte Carlo means of night3_class_mc.py and night3_class_mc_interp.py against the integrals,
as a distribution (Student t with seeds - 1 degrees of freedom) and as absolute differences. -> results/dr4_night3_class_quad_mc_check.json"""
import glob, json, sys
import numpy as np
from scipy import stats
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
Q = json.load(open(PROJ + "/results/dr4_night3_class_quad.json")); CL = ("planet", "brown dwarf", "star")
def cmp(tag, variant):
    q = Q["sets"][tag][variant]; out = []
    pat = f"/results/class_mc/dr4_night3_synthesis{tag}_seed2?_N2000000.json" if variant.startswith("mass_lin") else f"/results/class_mc_loginterp/dr4_night3_synthesis{tag}_log_seed*_N2000000.json"
    runs = [json.load(open(f)) for f in sorted(glob.glob(PROJ + pat))]
    for k in q["rows"]:
        for r in q["rows"][k]:
            for c in CL:
                v = np.array([x["age_sensitivity"][k]["rows"][r][c] for x in runs]); se = v.std(ddof=1) / len(v) ** .5
                if se > 0: out.append(((v.mean() - q["rows"][k][r][c]) / se, v.mean() - q["rows"][k][r][c], q["rows"][k][r][c], k, r, c))
    return out, len(runs)
res = {}
for tag in Q["sets"]:
    for variant in ("mass_lin__age_log", "mass_log__age_log"):
        o, S_ = cmp(tag, variant); z = np.array([x[0] for x in o]); d = np.array([x[1] for x in o]); val = np.array([x[2] for x in o])
        ks = stats.kstest(z, "t", args=(S_ - 1,)); big = sorted(o, key=lambda x: -abs(x[0]))[:2]
        res[tag + "|" + variant] = dict(seeds=S_, n=len(z), ks_p=float(ks.pvalue), n_above_6=int((abs(z) > 6).sum()), expected_above_6=float(len(z) * 2 * stats.t.sf(6, S_ - 1)), max_abs_diff_points=float(100 * abs(d).max()), max_rel=float(abs(d / val).max()))
        print(f"{tag:26s} {variant:18s} seeds {S_}: n {len(z)}; KS against Student t({S_ - 1}): p = {ks.pvalue:.2f}; |z| > 6: {int((abs(z) > 6).sum())} (expected {len(z) * 2 * stats.t.sf(6, S_ - 1):.2f}); largest |diff| {100 * abs(d).max():.5f} points; largest relative {abs(d / val).max():.1e}")
        for b in big: print(f"      z {b[0]:+.1f}  diff {100 * b[1]:+.6f} points  value {100 * b[2]:.6f} %  {b[3]} | {b[4]} | {b[5]}")
json.dump(res, open(PROJ + "/results/dr4_night3_class_quad_mc_check.json", "w"), indent=1)
