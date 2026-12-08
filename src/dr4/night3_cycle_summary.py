"""Summary of results/dr4_night3_cycle.json (version 2 of night3_cycle.py) per drift case, the four solution families pooled,
as the paper quotes it. Percentile triples are [16, 50, 84]. The durations are those of each integration (a/R* of the same
draw). The share of a cycle with transits is counted over whole nodal periods; the value over the fixed 3000-yr window of
version 1 is kept beside it. Version 1 of this script: night3_cycle_summary_v1.py.
Output: results/dr4_night3_cycle_summary.json
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N

PROJ = N.PROJ
K_RR = N.K_RR


def main():
    cy = json.load(open(f"{PROJ}/results/dr4_night3_cycle.json")); assert cy.get("version") == 2; out = {}
    for case, fam in cy["cases"].items():
        rows = [r for k in fam for r in fam[k]]; pro = [r for k in fam if "prograde" in k and "retro" not in k for r in fam[k]]; ret = [r for k in fam if "retrograde" in k for r in fam[k]]
        q = lambda key, rr=rows: [float(x) for x in np.nanpercentile([r[key] for r in rr], [16, 50, 84])]
        b90 = np.array([r["b_1990"] for r in rows]); b00 = np.array([r["b_2000"] for r in rows])
        assert all(np.isfinite(r["nodal_period_yr"]) and r["n_cycles"] >= 1 and np.isfinite(r["frac_eclipsing"]) for r in rows), "an integration without a whole nodal period"
        out[case] = dict(n=len(rows), n_tried={k: cy["n_tried"][case][k] for k in fam}, n_rejected_geometry={k: cy["n_rejected_geometry"][case][k] for k in fam}, n_by_family={k: len(fam[k]) for k in fam},
                         drift=cy["drift_per_yr"][case], inputs=cy["inputs"][case],
                         season_start=q("season_start"), season_end=q("season_end"), season_end_min=float(min(r["season_end"] for r in rows)), season_start_max=float(max(r["season_start"] for r in rows)),
                         n_one_cycle_only=int(sum(r["n_cycles"] == 1 for r in rows)), n_end_before_2060=int(sum(r["season_end"] < 2060 for r in rows)),
                         nodal_period_yr=q("nodal_period_yr"), nodal_period_minmax=[float(min(r["nodal_period_yr"] for r in rows)), float(max(r["nodal_period_yr"] for r in rows))],
                         nodal_period_by_family={k: [float(x) for x in np.percentile([r["nodal_period_yr"] for r in fam[k]], [16, 50, 84])] for k in fam},
                         frac_eclipsing=q("frac_eclipsing"), frac_eclipsing_minmax=[float(min(r["frac_eclipsing"] for r in rows)), float(max(r["frac_eclipsing"] for r in rows))],
                         frac_eclipsing_by_family={k: [float(x) for x in np.percentile([r["frac_eclipsing"] for r in fam[k]], [16, 50, 84])] for k in fam},
                         frac_eclipsing_window=q("frac_eclipsing_window"),
                         e_in_max=q("e_in_max"), b_2030=q("b_2030"), b_2040=q("b_2040"), b_now=q("b_now"), aR=q("aR"), b0=q("b0"), m2=q("m2"), m3=q("m3"),
                         T14_2030_h=q("T14_2030_h"), T14_2040_h=q("T14_2040_h"), T14_now_h=q("T14_now_h"), dT_2030_minus_now_min=[float(x) for x in np.percentile([(r["T14_2030_h"] - r["T14_now_h"]) * 60 for r in rows], [16, 50, 84])],
                         P_no_eclipse_in_1990=float(np.mean(b90 > 1 + K_RR)), P_no_eclipse_in_2000=float(np.mean(b00 > 1 + K_RR)),
                         i_mut_prograde=q("i_mut", pro) if pro else None, i_mut_retrograde=q("i_mut", ret) if ret else None,
                         open_end=float(np.mean([r["open_end"] for r in rows])), open_start=float(np.mean([r["open_start"] for r in rows])))
        o = out[case]
        print(f"{case}: n = {o['n']}; season {o['season_start'][1]:.0f} ({o['season_start'][0]:.0f}-{o['season_start'][2]:.0f}) to {o['season_end'][1]:.0f} ({o['season_end'][0]:.0f}-{o['season_end'][2]:.0f}), "
              f"earliest end {o['season_end_min']:.1f} ({o['n_end_before_2060']} before 2060); nodal period {o['nodal_period_yr'][1]:.0f} ({o['nodal_period_yr'][0]:.0f}-{o['nodal_period_yr'][2]:.0f}); "
              f"share of a cycle {o['frac_eclipsing'][0]:.3f}-{o['frac_eclipsing'][2]:.3f} (median {o['frac_eclipsing'][1]:.3f}; fixed window {o['frac_eclipsing_window'][0]:.3f}-{o['frac_eclipsing_window'][2]:.3f}); "
              f"T14(2030) {o['T14_2030_h'][1]:.2f} h ({o['T14_2030_h'][0]:.2f}-{o['T14_2030_h'][2]:.2f}), 2030 minus today {o['dT_2030_minus_now_min'][1]:+.1f} min ({o['dT_2030_minus_now_min'][0]:+.1f} to {o['dT_2030_minus_now_min'][2]:+.1f}); "
              f"i_mut prograde {o['i_mut_prograde'][0]:.1f}-{o['i_mut_prograde'][2]:.1f}, retrograde {o['i_mut_retrograde'][0]:.1f}-{o['i_mut_retrograde'][2]:.1f}; no eclipses in 1990: {100 * o['P_no_eclipse_in_1990']:.0f} %")
    json.dump(out, open(f"{PROJ}/results/dr4_night3_cycle_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
