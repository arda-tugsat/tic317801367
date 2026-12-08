"""EXPLORATORY (2026-12-04, NOT pre-registered). How much extinction lies in front of TIC 317801367?
The answer must not come from the star's own GSP-Phot fit, which assumes a single star. Here: the GSP-Phot extinctions of OTHER
stars within 1 degree of the target, as a function of their distance (Gaia DR3 gaia_source). GSP-Phot extinctions are biased
high at low extinction (they cannot be negative), so the rise between the nearest stars and those at the target's distance is
the quantity of interest, next to the raw medians.
Output: results/dr4_night3_extinction.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/src/dr4")
import live_tools as T
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
RA, DEC, RAD = 89.19579, -17.24894, 1.0
q = ("SELECT source_id, ra, dec, parallax, parallax_over_error, phot_g_mean_mag, bp_rp, ruwe, teff_gspphot, ag_gspphot, ebpminrp_gspphot, azero_gspphot "
     f"FROM gaiadr3.gaia_source WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {RA}, {DEC}, {RAD})) "
     "AND parallax_over_error > 10 AND ruwe < 1.4 AND phot_g_mean_mag < 15.5 AND ag_gspphot IS NOT NULL")
fn = os.path.join(T.LIVE, "neighbours_extinction.ecsv")
if not os.path.exists(fn) or "refetch" in sys.argv:
    t, url = T.tap_retry(q, "neighbours_extinction", tries=6, base=6.0, timeout=170)
    t.write(fn, overwrite=True); print(f"{len(t)} neighbours ({url})")
from astropy.table import Table
t = Table.read(fn)
d = 1000.0 / np.array(t["parallax"], float); ag = np.array(t["ag_gspphot"], float); e = np.array(t["ebpminrp_gspphot"], float); teff = np.array(t["teff_gspphot"], float)
sid = np.array(t["source_id"]).astype(np.int64); me = sid == 2991678303464551808
print("target in the sample:", int(me.sum()), "A_G", ag[me], "E", e[me], "d", d[me])
keep = ~me
out = dict(query=q, n=int(keep.sum()), radius_deg=RAD, target=dict(A_G=float(ag[me][0]) if me.any() else None, E=float(e[me][0]) if me.any() else None), bins=[])
def summ(k):
    v = ag[k]; ee = e[k]; n = int(k.sum())
    if n < 5: return None
    bs = np.random.default_rng(1).choice(v, (2000, n)); med = np.median(bs, axis=1)
    return dict(n=n, A_G_median=float(np.median(v)), A_G_median_err=float(np.std(med)), A_G_q16=float(np.percentile(v, 16)), A_G_q84=float(np.percentile(v, 84)), E_median=float(np.median(ee)), ratio_E_over_AG=float(np.median(ee[v > 0.05] / v[v > 0.05])) if (v > 0.05).sum() > 3 else None)
for lab, sel in (("all temperatures", np.ones(len(d), bool)), ("F and G stars, 5500-7000 K", (teff > 5500) & (teff < 7000))):
    print("---", lab)
    for lo, hi in ((0, 150), (150, 300), (300, 450), (450, 600), (600, 750), (750, 900), (900, 1200), (1200, 2000), (600, 900)):
        k = keep & sel & (d >= lo) & (d < hi); s = summ(k)
        if s is None: continue
        s.update(sample=lab, d_lo=lo, d_hi=hi); out["bins"].append(s)
        print(f"  {lo:5d}-{hi:5d} pc: n = {s['n']:4d}  A_G median {s['A_G_median']:.3f} +- {s['A_G_median_err']:.3f}  (16-84 %: {s['A_G_q16']:.3f}-{s['A_G_q84']:.3f})  E(BP-RP) {s['E_median']:.3f}")
def get(lab, lo, hi):
    return [b_ for b_ in out["bins"] if b_["sample"] == lab and b_["d_lo"] == lo and b_["d_hi"] == hi][0]
for lab in ("all temperatures", "F and G stars, 5500-7000 K"):
    near, far = get(lab, 0, 150), get(lab, 600, 900)
    rise = far["A_G_median"] - near["A_G_median"]; err = float(np.hypot(far["A_G_median_err"], near["A_G_median_err"]))
    out[f"rise 600-900 pc minus 0-150 pc | {lab}"] = dict(rise=rise, err=err, near=near["A_G_median"], far=far["A_G_median"])
    print(f"{lab}: A_G rises by {rise:.3f} +- {err:.3f} between < 150 pc ({near['A_G_median']:.3f}) and 600-900 pc ({far['A_G_median']:.3f})")
# the values that night3_cmd.py uses as the prior on the extinction of the target: F and G neighbours, with their distances
fg = keep & (teff > 5500) & (teff < 7000) & (d > 300) & (d < 1300)
out["FG_neighbours"] = dict(d_pc=[float(x) for x in d[fg]], A_G=[float(x) for x in ag[fg]], E=[float(x) for x in e[fg]])
for lab, d0 in (("corr", 1000.0 / (1.2844182881697660 + 0.0651093)), ("raw", 1000.0 / 1.2844182881697660)):
    k = fg & (np.abs(d - d0) < 75.0); v = ag[k]
    bs = np.median(np.random.default_rng(2).choice(v, (2000, len(v))), axis=1)
    out[f"at_the_star/{lab}"] = dict(d_pc=float(d0), window_pc=75.0, n=int(k.sum()), A_G_median=float(np.median(v)), A_G_median_err=float(np.std(bs)), A_G_q16=float(np.percentile(v, 16)), A_G_q84=float(np.percentile(v, 84)),
                                     frac_above_0p24=float(np.mean(v > 0.24)), frac_below_0p05=float(np.mean(v < 0.05)))
    print(f"[{lab}] {d0:.0f} pc: {k.sum()} F and G neighbours within 75 pc in distance: A_G median {np.median(v):.3f} +- {np.std(bs):.3f} (16-84 %: {np.percentile(v, 16):.3f}-{np.percentile(v, 84):.3f}); {100 * np.mean(v > 0.24):.0f} % above the star's own 0.24")
nearFG = keep & (teff > 5500) & (teff < 7000) & (d > 150) & (d < 450)
out["near_field_FG_150_450pc"] = dict(n=int(nearFG.sum()), A_G_median=float(np.median(ag[nearFG])))
json.dump(out, open(f"{PROJ}/results/dr4_night3_extinction.json", "w"), indent=1)
