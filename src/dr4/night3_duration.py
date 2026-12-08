"""EXPLORATORY (2026-12-04, after the referees' reports on paper v4; NOT pre-registered).

Numbers of the duration-trend section, all from the uniform raw-pixel reduction (results/dr4_night2_tdv_uniform.json), the one
the paper reports. The paper's first v4 text mixed in three numbers from the earlier reduction that it lists as faulty (the two
sector means and one of the upper limits) and called a 3-sigma limit a 95 % limit (numbers referee). This script replaces them.
Output: results/dr4_night3_duration.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N
PROJ = N.PROJ
uni = json.load(open(f"{PROJ}/results/dr4_night2_tdv_uniform.json"))["modes"]; dTdb = json.load(open(f"{PROJ}/results/dr4_night2_tdv.json"))["dT14_db_min"]
out = dict(dT14_db_min=dTdb, modes={})
# geometry: drift of the duration as a function of the unknown node difference (as in night2_drift_probability.py)
el = N.system_elements(); ims, bds = [], []
for i_in in (87.65, 92.35):
    dO = np.linspace(0, 360, 7201)[:-1]
    n1 = np.array([np.sin(np.radians(i_in)) * np.sin(np.radians(dO)), -np.sin(np.radians(i_in)) * np.cos(np.radians(dO)), np.full_like(dO, np.cos(np.radians(i_in)))]).T
    n2 = np.array([0.0, -np.sin(np.radians(el["i_out"])), np.cos(np.radians(el["i_out"]))]); sign = 1.0 if np.cos(np.radians(i_in)) > 0 else -1.0
    ims.append(np.degrees(np.arccos(np.clip(n1 @ n2, -1, 1)))); bds.append(np.array([N.AR0 * N.secular_dcosi(d, i_in, el)[0] * sign for d in dO]))
imut = np.concatenate(ims); slope_geo = np.concatenate(bds) * dTdb; stable = (imut < 39.2) | (imut > 140.8)
for mode, U in uni.items():
    sd = U["single"]["sector_bias_sd_min"]; rows = U["rows"]
    T = np.array([r["T14_h"] - sd[str(r["sector"])][0] / 60 for r in rows]); sec = np.array([r["sector"] for r in rows]); yr = np.array([r["year"] for r in rows])
    early, late = np.isin(sec, (6, 33)), np.isin(sec, (107, 108, 109, 110))
    s_ = U["single"]; nl = U["null"]; b_real = U["real"]["bdot"]; bc = U["bdot_calibrated"]
    n_eff = nl["n_effective"]; frac_sd = 1 / np.sqrt(2 * (n_eff - 1))
    slope_j = bc[0] * dTdb; sig_j = bc[1] * abs(dTdb)
    lim = {}
    for lab, kq in (("95", 1.645), ("99.7", 2.75)):
        up = slope_j + kq * sig_j; ok = stable & (np.abs(slope_geo) <= up)
        lim[lab] = dict(limit_min_per_yr=float(up), i_mut_prograde=[float(imut[ok & (imut < 90)].min()), float(imut[ok & (imut < 90)].max())], i_mut_retrograde=[float(imut[ok & (imut > 90)].min()), float(imut[ok & (imut > 90)].max())])
    out["modes"][mode] = dict(
        mean_early_h=float(T[early].mean()), mean_late_h=float(T[late].mean()), n_early=int(early.sum()), n_late=int(late.sum()), years_early=[float(yr[early].min()), float(yr[early].max())], years_late=[float(yr[late].min()), float(yr[late].max())],
        raw_mean_early_h=float(np.mean([r["T14_h"] for r, e in zip(rows, early) if e])), raw_mean_late_h=float(np.mean([r["T14_h"] for r, e in zip(rows, late) if e])),
        single_slope=dict(formal=[s_["slope_min_per_yr"], s_["sigma"]], calibrated=[s_["slope_min_per_yr"] - s_["null_slope_mean"], s_["null_slope_sd"]], z=(s_["slope_min_per_yr"] - s_["null_slope_mean"]) / s_["null_slope_sd"]),
        joint=dict(bdot=bc, slope_min_per_yr=[float(slope_j), float(sig_j)], z=abs(U["z_joint"]), z_without_subtracting_train_mean=abs(b_real) / nl["bdot_sd"],
                   z_range_from_scatter_uncertainty=[abs(U["z_joint"]) / (1 + frac_sd), abs(U["z_joint"]) / (1 - frac_sd)], scatter_fractional_uncertainty=float(frac_sd)),
        n_trains=nl["n"], n_effective=n_eff, rank_floor_independent=1 / (n_eff + 1), upper_limit=lim)
    o = out["modes"][mode]
    print(f"[{mode}] bias-corrected means: {o['mean_early_h']:.2f} h (n={o['n_early']}, {o['years_early'][0]:.1f}-{o['years_early'][1]:.1f}) -> {o['mean_late_h']:.2f} h (n={o['n_late']}, {o['years_late'][0]:.1f}-{o['years_late'][1]:.1f}); "
          f"single-transit slope formal {s_['slope_min_per_yr']:+.2f} +- {s_['sigma']:.2f}, calibrated {o['single_slope']['calibrated'][0]:+.2f} +- {o['single_slope']['calibrated'][1]:.2f} (z {o['single_slope']['z']:.1f}); "
          f"joint fit {slope_j:+.1f} +- {sig_j:.1f} min/yr (z {o['joint']['z']:.1f}; {o['joint']['z_without_subtracting_train_mean']:.1f} without the train mean; {o['joint']['z_range_from_scatter_uncertainty'][0]:.1f}-{o['joint']['z_range_from_scatter_uncertainty'][1]:.1f} for the {100 * frac_sd:.0f} % uncertainty of the scatter); "
          f"rank floor {o['rank_floor_independent']:.3f}; 95 % upper limit {lim['95']['limit_min_per_yr']:.1f} min/yr -> i_mut <= {lim['95']['i_mut_prograde'][1]:.1f} (prograde), {lim['95']['i_mut_retrograde'][0]:.1f}-{lim['95']['i_mut_retrograde'][1]:.1f} (retrograde)")
json.dump(out, open(f"{PROJ}/results/dr4_night3_duration.json", "w"), indent=1, default=float)
