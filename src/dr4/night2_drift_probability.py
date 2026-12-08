"""EXPLORATORY (2026-12-04; NOT pre-registered): how likely is the duration drift, given the geometry and the data?

Prior: the inner orbit transits now and the two orbital planes differ by at least 14 deg, so the node difference dOmega is
uniform (isotropic orientations), restricted to Kozai-stable mutual inclinations (< 39.2 or > 140.8 deg). Each dOmega
implies a drift db/dt (secular formula, checked against REBOUND). Likelihood: the measured trend under several
reductions and error models. Output: results/dr4_night2_drift_probability.json
"""
import sys, os, json, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/src/dr4")
import numpy as np
from scipy import stats
import night2_precession as N
PROJ = N.PROJ
new = json.load(open(PROJ + "/results/dr4_night2_tdv.json")); rows = new["rows"]; dTdb = new["dT14_db_min"]
secs = sorted({r_["sector"] for r_ in rows})
ym = np.array([np.mean([r_["year"] for r_ in rows if r_["sector"] == s]) for s in secs]); tm = np.array([np.mean([r_["T14_corr_h"] for r_ in rows if r_["sector"] == s]) for s in secs]); nn = np.array([sum(r_["sector"] == s for r_ in rows) for s in secs])
within = np.sqrt(np.sum([(r_["T14_corr_h"] - tm[secs.index(r_["sector"])]) ** 2 for r_ in rows]) / (len(rows) - len(secs))) * 60
out = dict(within_sector_sd_min=float(within), sector_means_h=dict(zip(map(str, secs), tm.tolist())), sector_floor={})
for floor in (0.0, 5.0, 8.0, 12.0):
    e = np.hypot(within / np.sqrt(nn), floor) / 60
    x0 = np.average(ym, weights=1 / e ** 2); A = np.column_stack([np.ones_like(ym), ym - x0]) / e[:, None]; C = np.linalg.inv(A.T @ A); b = C @ (A.T @ (tm / e))
    chi2 = float(np.sum(((tm - b[0] - b[1] * (ym - x0)) / e) ** 2))
    out["sector_floor"][str(floor)] = dict(slope=float(b[1] * 60), sigma=float(np.sqrt(C[1, 1]) * 60), z=float(b[1] / np.sqrt(C[1, 1])), chi2=chi2)
    print(f"sector-mean regression (no injections; error = within-sector scatter {within:.1f} min + per-sector floor {floor:4.1f} min): slope {b[1]*60:+.2f} +- {np.sqrt(C[1,1])*60:.2f} min/yr (z {b[1]/np.sqrt(C[1,1]):.1f}); chi2 {chi2:.1f}/6")
sp = stats.spearmanr([r_["year"] for r_ in rows], [r_["T14_corr_h"] for r_ in rows]); print("Spearman rank (18 transits): rho %.3f p %.2e" % (sp.statistic, sp.pvalue))
sp8 = stats.spearmanr(ym, tm); print("Spearman rank (8 sector means): rho %.3f p %.2e" % (sp8.statistic, sp8.pvalue))
out["spearman"] = dict(rho18=float(sp.statistic), p18=float(sp.pvalue), rho8=float(sp8.statistic), p8=float(sp8.pvalue))

# ---- geometric prior on db/dt and the posterior probability of three hypotheses
el = N.system_elements()
dOs, ims, bds = [], [], []
for i_in in (87.65, 92.35):
    dO = np.linspace(0, 360, 7201)[:-1]
    n1 = np.array([np.sin(np.radians(i_in)) * np.sin(np.radians(dO)), -np.sin(np.radians(i_in)) * np.cos(np.radians(dO)), np.full_like(dO, np.cos(np.radians(i_in)))]).T
    n2 = np.array([0.0, -np.sin(np.radians(el["i_out"])), np.cos(np.radians(el["i_out"]))])
    sign = 1.0 if np.cos(np.radians(i_in)) > 0 else -1.0
    dOs.append(dO); ims.append(np.degrees(np.arccos(np.clip(n1 @ n2, -1, 1)))); bds.append(np.array([N.AR0 * N.secular_dcosi(d, i_in, el)[0] * sign for d in dO]))
imut = np.concatenate(ims); bd = np.concatenate(bds)
stable = (imut < 39.2) | (imut > 140.8)
slope = bd * dTdb                                  # min/yr
# third prior (added after the advisors' reports): orientations of 39-70 deg are NOT destroyed by Kozai cycles (e_max 0.36-0.92,
# night2_advisor_checks.py), only those within ~20 deg of perpendicular are; keep everything outside 70-110 deg
survives = (imut < 70) | (imut > 110)
priors = {"isotropic": stable.astype(float), "aligned-favouring": stable * (np.exp(-0.5 * (imut / 20.0) ** 2) + 0.1 * np.exp(-0.5 * ((180 - imut) / 20.0) ** 2)),
          "isotropic, all surviving": survives.astype(float)}
THR = 0.003 * abs(dTdb)                            # 0.8 min/yr: below this the drift could not be seen in 8 years of TESS
cases = {"my reduction, v2 errors": (new["trend_all"]["slope_min_per_yr"], new["trend_all"]["sigma_min_per_yr"]),
         "my reduction, 2-min sectors only": (new["trend_2min"]["slope_min_per_yr"], new["trend_2min"]["sigma_min_per_yr"]),
         "referee: raw aperture": (2.99, 0.88), "referee: raw grown aperture (most hostile)": (2.52, 0.95),
         "sector means, 8-min sector floor": (out["sector_floor"]["8.0"]["slope"], out["sector_floor"]["8.0"]["sigma"]),
         "sector means, 12-min sector floor": (out["sector_floor"]["12.0"]["slope"], out["sector_floor"]["12.0"]["sigma"])}
# added 01:25: the uniform raw-pixel reduction with the joint fit calibrated on fake transit trains (night2_tdv_uniform.py).
# Its db/dt and null scatter are converted to min/yr with the same dT14/db as the prior draws (dTdb).
try:
    _u = json.load(open(f"{PROJ}/results/dr4_night2_tdv_uniform.json"))["modes"]
    for _m, _lab in (("harm", "uniform raw pixels, joint fit, spots fitted with the transit"), ("pre", "uniform raw pixels, joint fit, spot model subtracted first")):
        _b, _s = _u[_m]["bdot_calibrated"]
        cases[_lab] = (float(_b * dTdb), float(_s * abs(dTdb)))
except FileNotFoundError:
    pass
out["threshold_min_per_yr"] = float(THR); out["posterior"] = {}
print(f"\nprior (Kozai-stable node angles only): P(lengthening > {THR:.1f} min/yr) / P(|drift| < {THR:.1f}) / P(shortening > {THR:.1f})")
for pl, w in priors.items():
    w = w / w.sum()
    pr = (w[slope > THR].sum(), w[np.abs(slope) <= THR].sum(), w[slope < -THR].sum())
    print(f"  {pl:24s}: {pr[0]:.3f} / {pr[1]:.3f} / {pr[2]:.3f};  median |slope| {np.median(np.abs(slope[w > 0])):.1f} min/yr")
    for cl, (mu, sd) in cases.items():
        L = np.exp(-0.5 * ((mu - slope) / sd) ** 2); post = w * L; post /= post.sum()
        po = (post[slope > THR].sum(), post[np.abs(slope) <= THR].sum(), post[slope < -THR].sum())
        cs = np.cumsum(post[np.argsort(slope)]); ss = np.sort(slope); qq = [float(np.interp(x, cs, ss)) for x in (0.025, 0.16, 0.5, 0.84, 0.975)]
        im_p = imut[imut < 90]; pw = post[imut < 90]; o = np.argsort(im_p); ci = np.cumsum(pw[o]) / pw.sum(); iq = [float(np.interp(x, ci, im_p[o])) for x in (0.025, 0.16, 0.5, 0.84, 0.975)]
        out["posterior"][f"{pl} | {cl}"] = dict(obs=[mu, sd], P_lengthening=float(po[0]), P_undetectable=float(po[1]), P_shortening=float(po[2]), slope_q=qq, i_mut_prograde_q=iq)
        print(f"     {cl:44s} obs {mu:+.2f} +- {sd:.2f}: P(lengthening) {po[0]:.4f}  P(too small to see) {po[1]:.4f}  P(shortening) {po[2]:.1e};  slope 2.5/16/50/84/97.5 = " + " ".join(f"{x:+.2f}" for x in qq) + ";  i_mut " + " ".join(f"{x:.1f}" for x in iq))
# robust statement that does not depend on the trend being real: an upper limit
for cl in ("my reduction, v2 errors", "referee: raw grown aperture (most hostile)"):
    mu, sd = cases[cl]
    up = mu + 3 * sd
    ok = stable & (np.abs(slope) <= up)
    print(f"upper limit |dT14/dt| < {up:.1f} min/yr (3 sigma, {cl}): allowed share of the stable prior {ok.sum() / stable.sum():.3f}; mutual inclination of the allowed prograde solutions {imut[ok & (imut < 90)].min():.1f}-{imut[ok & (imut < 90)].max():.1f} deg; retrograde {imut[ok & (imut > 90)].min():.1f}-{imut[ok & (imut > 90)].max():.1f}")
    out.setdefault("upper_limit", {})[cl] = dict(limit_min_per_yr=float(up), share=float(ok.sum() / stable.sum()), i_mut_prograde=[float(imut[ok & (imut < 90)].min()), float(imut[ok & (imut < 90)].max())], i_mut_retrograde=[float(imut[ok & (imut > 90)].min()), float(imut[ok & (imut > 90)].max())])
json.dump(out, open(PROJ + "/results/dr4_night2_drift_probability.json", "w"), indent=1)
