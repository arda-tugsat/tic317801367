"""Summary of results/dr4_night3_cycle.json per drift case (the four solution families pooled), as the paper quotes it.
Percentile triples are [16, 50, 84]. The duration follows from the impact parameter with the standard transit formula, a/R* = 18.85
(the centre of the distribution the integrations were drawn from) and the fitted radius ratio.
Output: results/dr4_night3_cycle_summary.json
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N

PROJ = N.PROJ
K_RR = N.K_RR; AR = 18.85; P_H = N.P_B * 24.0


def t14(b):
    b = np.asarray(b, float); sini = np.sqrt(1 - (b / AR) ** 2)
    return P_H / np.pi * np.arcsin(np.sqrt(np.clip((1 + K_RR) ** 2 - b ** 2, 0, None)) / (AR * sini))


def main():
    cy = json.load(open(f"{PROJ}/results/dr4_night3_cycle.json")); out = {}
    for case, fam in cy["cases"].items():
        rows = [r for k in fam for r in fam[k]]; pro = [r for k in fam if "prograde" in k and "retro" not in k for r in fam[k]]; ret = [r for k in fam if "retrograde" in k for r in fam[k]]
        q = lambda key, rr=rows: [float(x) for x in np.nanpercentile([r[key] for r in rr], [16, 50, 84])]
        b30 = np.array([r["b_2030"] for r in rows]); b40 = np.array([r["b_2040"] for r in rows]); b90 = np.array([r["b_1990"] for r in rows]); b00 = np.array([r["b_2000"] for r in rows])
        T30 = t14(b30); T40 = t14(b40)
        out[case] = dict(n=len(rows), n_tried={k: cy["n_tried"][case][k] for k in fam}, n_by_family={k: len(fam[k]) for k in fam}, drift=cy["drift_per_yr"][case],
                         season_start=q("season_start"), season_end=q("season_end"), season_end_min=float(min(r["season_end"] for r in rows)), season_start_max=float(max(r["season_start"] for r in rows)),
                         nodal_period_yr=q("nodal_period_yr"), nodal_period_minmax=[float(np.nanmin([r["nodal_period_yr"] for r in rows])), float(np.nanmax([r["nodal_period_yr"] for r in rows]))],
                         frac_eclipsing=q("frac_eclipsing"), frac_eclipsing_minmax=[float(min(r["frac_eclipsing"] for r in rows)), float(max(r["frac_eclipsing"] for r in rows))],
                         e_in_max=q("e_in_max"), b_2030=q("b_2030"), b_2040=q("b_2040"), b_now=q("b_now"), b_2018=q("b_2018"),
                         T14_2030_h=[float(x) for x in np.percentile(T30, [16, 50, 84])], T14_2040_h=[float(x) for x in np.percentile(T40, [16, 50, 84])],
                         P_no_eclipse_in_1990=float(np.mean(b90 > 1 + K_RR)), P_no_eclipse_in_2000=float(np.mean(b00 > 1 + K_RR)),
                         i_mut_prograde=q("i_mut", pro) if pro else None, i_mut_retrograde=q("i_mut", ret) if ret else None,
                         open_end=float(np.mean([r["open_end"] for r in rows])), open_start=float(np.mean([r["open_start"] for r in rows])))
        o = out[case]
        print(f"{case}: n = {o['n']} ({o['n_by_family']}); season {o['season_start'][1]:.0f} ({o['season_start'][0]:.0f}-{o['season_start'][2]:.0f}) to {o['season_end'][1]:.0f} ({o['season_end'][0]:.0f}-{o['season_end'][2]:.0f}), "
              f"earliest end {o['season_end_min']:.0f}; nodal period {o['nodal_period_yr'][1]:.0f} ({o['nodal_period_yr'][0]:.0f}-{o['nodal_period_yr'][2]:.0f}); eclipsing {o['frac_eclipsing'][0]:.2f}-{o['frac_eclipsing'][2]:.2f}; "
              f"T14(2030) {o['T14_2030_h'][1]:.2f} h ({o['T14_2030_h'][0]:.2f}-{o['T14_2030_h'][2]:.2f}); no eclipses in 1990: {100 * o['P_no_eclipse_in_1990']:.0f} %; runs whose season is still open at +1500 yr: {100 * o['open_end']:.0f} %")
    json.dump(out, open(f"{PROJ}/results/dr4_night3_cycle_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
