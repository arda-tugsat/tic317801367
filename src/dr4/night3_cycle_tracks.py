"""EXPLORATORY (2026-12-04, third referee round; NOT pre-registered).

Material for the figure of the duration and the eclipse season, taken from the 480 three-body integrations of
night3_cycle.py (version 2), so that the figure shows what the text quotes. (The figure of the first drafts drew single
integrations at the geometry of the transit table, a/R* = 18.85; its curve without drift lay 0.15 h below the forecast in
the text. Found by the reader of the third round.)
  - bands: for each of the three cases, the 16th, 50th and 84th percentile of the transit duration in every year from 1996
    to 2040. Each configuration stores |b| at 1990, 2000, 2024.88, 2026.9, 2030 and 2040; a cubic through these six values
    gives |b| in between (checked below against a re-integration);
  - tracks: for the cases with the drift ("joint_harm") and without, the stored configuration closest to the medians of its
    case (season start and end, nodal period, duration in 2030) is integrated again and |b|(t) is stored.
Output: results/dr4_night3_cycle_tracks.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N
import night2_cycle as C
import night3_cycle as C3
D = json.load(open(f"{N.PROJ}/results/dr4_night3_cycle.json")); base = N.system_elements()
NODES = np.array([1990.0, 2000.0, C.T_NOW, 2026.9, 2030.0, 2040.0]); YR = np.arange(1996.0, 2040.01, 1.0)
out = dict(years=YR.tolist(), bands={}, tracks={}, check={})
for case, fam in D["cases"].items():
    rows = [r for rr in fam.values() for r in rr]; T = np.full((len(rows), len(YR)), np.nan)
    for i, r in enumerate(rows):
        bn = np.array([r["b_1990"], r["b_2000"], r["b0"], r["b_now"], r["b_2030"], r["b_2040"]]); cf = np.polyfit(NODES - C.T_NOW, bn, 3); b = np.abs(np.polyval(cf, YR - C.T_NOW))
        t14 = N.t14_of(np.clip(b, 0, 1.2), r["aR"]); t14[b > 1 + N.K_RR] = 0.0; T[i] = t14
        assert abs(N.t14_of(abs(np.polyval(cf, 2030.0 - C.T_NOW)), r["aR"]) - r["T14_2030_h"]) < 0.02, (case, i)
    q = np.percentile(T, [16, 50, 84], axis=0); out["bands"][case] = dict(n=len(rows), p16=q[0].tolist(), p50=q[1].tolist(), p84=q[2].tolist(), frac_transiting=np.mean(T > 0, axis=0).tolist())
    j30 = int(np.argmin(np.abs(YR - 2030))); print(f"{case}: {len(rows)} configurations; duration in 2030 {q[1][j30]:.3f} h ({q[0][j30]:.3f}-{q[2][j30]:.3f}); in 2000 {q[1][4]:.2f} h ({q[0][4]:.2f}-{q[2][4]:.2f}); share with transits in 2000: {out['bands'][case]['frac_transiting'][4]:.2f}")
for case in ("joint_harm", "nodrift"):
    rows = [r for rr in D["cases"][case].values() for r in rr]; keys = ("season_start", "season_end", "nodal_period_yr", "T14_2030_h")
    med = {k: np.median([r[k] for r in rows]) for k in keys}; sd = {k: np.std([r[k] for r in rows]) for k in keys}
    r = min(rows, key=lambda r_: sum(((r_[k] - med[k]) / sd[k]) ** 2 for k in keys))
    el = dict(base); el.update(i_out=r["i_out"], P_out=r["P_out"], m1=r["m1"], m2=r["m2"], m3=r["m3"])
    tf, cf_, _ = C.track(C.build(r["dOmega"], r["i_in"], el, r["aR"]), +900.0, step=1.0); tb, cb, _ = C.track(C.build(r["dOmega"], r["i_in"], el, r["aR"]), -700.0, step=1.0)
    t = np.r_[tb[::-1][:-1], tf]; c = np.r_[cb[::-1][:-1], cf_]; b = r["aR"] * np.abs(C.smooth(c))
    chk = {str(y): [float(np.interp(y - C.T_NOW, t, b)), r[k]] for y, k in ((2030, "b_2030"), (2040, "b_2040"), (2000, "b_2000"))}
    assert all(abs(v[0] - v[1]) < 0.02 for v in chk.values()), chk
    out["tracks"][case] = dict(year=(C.T_NOW + t).tolist(), b=b.tolist(), row={k: r[k] for k in ("season_start", "season_end", "nodal_period_yr", "T14_2030_h", "aR", "b0", "bdot", "i_mut", "i_in", "dOmega", "frac_eclipsing")}, medians=med)
    out["check"][case] = chk
    print(f"{case}: track of the configuration nearest the medians: season {r['season_start']:.0f}-{r['season_end']:.0f} (medians {med['season_start']:.0f}-{med['season_end']:.0f}), nodal period {r['nodal_period_yr']:.0f} yr ({med['nodal_period_yr']:.0f}), "
          f"T14(2030) {r['T14_2030_h']:.2f} h ({med['T14_2030_h']:.2f}); re-integration against the stored |b|: {chk}")
json.dump(out, open(f"{N.PROJ}/results/dr4_night3_cycle_tracks.json", "w"))
