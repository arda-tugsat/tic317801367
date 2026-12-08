"""EXPLORATORY (2026-12-04; NOT pre-registered): how much room is left for a FOURTH star?

Completeness of tonight's three searches (acceleration of the triple, elongation of Gaia's image, second peak in Gaia's raw
images) plus Gaia's own source list beyond 2 arcsec, for a population of hypothetical companions:
  separation  log-normal, median 55 au, sigma 1.52 dex (Raghavan et al. 2010 period distribution for solar-type stars,
              converted with 1.9 Msun), kept between 7 au (outside the unstable zone) and 20,000 au;
  mass        flat in mass ratio to the F star, 0.08-1.25 Msun; main-sequence brightness from BHAC15 (3 Gyr);
  geometry    circular orbit, random orientation and phase.
The prior that such a star exists at all is NOT computed here; two values are carried (0.15 and 0.25).
Output: results/dr4_night2_fourth_prior.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_system as S
PROJ = S.PROJ
R = lambda f: json.load(open(f"{PROJ}/results/{f}"))
acc, wid, syn = R("dr4_night2_accel.json"), R("dr4_night2_gaia_width.json"), R("dr4_night2_synthesis.json")
iso = S.bhac15("BHAC15_iso.GAIA", 3.0); m_iso, G_iso = iso[:, 0], iso[:, -3]; o = np.argsort(m_iso); MGF = syn["abs_G_of_F_star"]; D = 741.0
dG_of = lambda m: np.interp(m, m_iso[o], G_iso[o]) - MGF
rng = np.random.default_rng(11); n = 400000
a = 10 ** rng.normal(np.log10(55.0), 1.52, n); keep = (a > 7) & (a < 20000); a = a[keep]
m = rng.uniform(0.08, 1.25, len(a)); s = a * np.sqrt(1 - rng.uniform(-1, 1, len(a)) ** 2); dG = dG_of(m)
# 1 acceleration (mass limit versus true separation; valid inside the tabulated range)
ra, ma = np.array(acc["mass_limit_95"]["r_au"]), np.array(acc["mass_limit_95"]["m4_Msun"])
d_acc = (a <= ra.max()) & (m > np.interp(a, ra, ma))
# 2 elongation of the image: flux ratio above the limit, projected separation 15-80 mas
sm = s / D * 1000.0; f = 10 ** (-0.4 * dG); lim_fs2 = wid["fs2_limit_mas2_99p7"]
d_wid = (sm >= 15) & (sm <= 90) & (f / (1 + f) ** 2 * sm ** 2 > lim_fs2)
# 3 second peak in the raw images
Lm = syn["fourth_star_image_limits"]; rho = np.array([x["rho_mas"] for x in Lm]); dgl = np.array([x["delta_G"] for x in Lm]); oo = np.argsort(rho)
d_img = (sm >= rho.min()) & (sm <= rho.max()) & (dG < np.interp(sm, rho[oo], dgl[oo]))
# 4 Gaia's own source list: a separate source brighter than G = 20 beyond 2 arcsec (none with the target's parallax within 30 arcsec)
Gapp = MGF + dG + 5 * np.log10(D / 10) + 0.24
d_cat = (sm > 2000) & (sm <= 30000) & (Gapp < 20.0)
det = d_acc | d_wid | d_img | d_cat
out = dict(n=int(len(a)), completeness=float(det.mean()), by_method=dict(acceleration=float(d_acc.mean()), elongation=float(d_wid.mean()), raw_images=float(d_img.mean()), catalogue=float(d_cat.mean())), bands=[])
print(f"hypothetical fourth stars: {len(a)}; found by at least one search: {100 * det.mean():.1f} %  (acceleration {100 * d_acc.mean():.1f}, elongation {100 * d_wid.mean():.1f}, raw images {100 * d_img.mean():.1f}, Gaia source list {100 * d_cat.mean():.1f})")
for lo, hi in ((7, 20), (20, 67), (67, 200), (200, 1500), (1500, 20000)):
    k = (a >= lo) & (a < hi)
    row = dict(a_lo=lo, a_hi=hi, share_of_prior=float(k.mean()), completeness=float(det[k].mean()), completeness_m_gt_0p3=float(det[k & (m > 0.3)].mean()), completeness_m_lt_0p3=float(det[k & (m <= 0.3)].mean()),
               share_of_hidden=float((k & ~det).sum() / (~det).sum()))
    out["bands"].append(row)
    print(f"   {lo:5d}-{hi:5d} au: {100 * row['share_of_prior']:4.1f} % of the prior; found {100 * row['completeness']:4.1f} % (heavier than 0.3 Msun: {100 * row['completeness_m_gt_0p3']:4.1f} %, lighter: {100 * row['completeness_m_lt_0p3']:4.1f} %); {100 * row['share_of_hidden']:4.1f} % of all hidden ones sit here")
mh = m[~det]; print(f"hidden ones: median mass {np.median(mh):.2f} Msun, 16-84 % {np.percentile(mh, 16):.2f}-{np.percentile(mh, 84):.2f}; median separation {np.median(a[~det]):.0f} au")
for prior in (0.15, 0.25):
    post = prior * (1 - det.mean()) / (prior * (1 - det.mean()) + 1 - prior)
    out[f"P_hidden_fourth_star_prior_{prior}"] = float(post); print(f"prior that a fourth star exists {prior:.2f} -> probability one exists and was missed: {100 * post:.1f} %")
json.dump(out, open(f"{PROJ}/results/dr4_night2_fourth_prior.json", "w"), indent=1)
