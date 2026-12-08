"""EXPLORATORY (2026-12-04, after the fourth referee round; NOT pre-registered).

Two findings of the science referee of the fourth round, reproduced with the project's own reduction code.

Part 1 (m5): WHY the template filter for the neighbour's spot signal (src/search.py, remove_rotation) did not act on the
  2-min light curves of the transit fit. The filter acts on a segment only if the highest peak of its periodogram
  (0.08-5 d) lies below 1.5 d AND has a normalised power above 0.10. For every segment: the period and power of the highest
  peak, and the highest power between 0.43 and 0.47 d. (The paper said "a threshold which those light curves did not reach".)

Part 2 (m6): the null distribution of the excess before ingress in the flattened 2-min light curves, with 300 other orbital
  phases instead of the 60 of night3_excess_null.py (same reduction, same window, same statistic). Also the share of the
  null trains with eight windows in which at least seven are positive (the real transits: seven of eight).
  Phases 3 h apart share data through the 0.75-d filter, so neither sample consists of independent trains.

Output: results/dr4_night3_round4_checks.json
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import night2_precession as N
import night2_tdv_uniform as U
PROJ = N.PROJ; sys.path.insert(0, f"{PROJ}/src")
import search
import lightkurve as lk
from astropy.timeseries import LombScargle

FIT = json.load(open(f"{PROJ}/paper/data/fitF_317801367.json")); T0, P = FIT["T0_btjd"][1], FIT["P"][1]
FR = json.load(open(f"{PROJ}/results/dr4_night3_fit_residuals.json")); T14H = FR["T14_h"]; W_H = FR["window_h"]
EN = json.load(open(f"{PROJ}/results/dr4_night3_excess_null.json"))
P_OLD, T0_OLD, D_OLD = 11.624551, 1475.80409, 0.149
SEC2 = (6, 33, 107, 108)
fold = lambda t, t0, per: ((t - t0 + 0.5 * per) % per) - 0.5 * per


def reduce_(t, f, msk):
    fr, info = search.remove_rotation(t, f)
    return lk.LightCurve(time=t, flux=fr).flatten(window_length=int(round(0.75 / (2 / 1440))) | 1, mask=msk).flux.value, info


def main():
    raw = U.load_raw(); out = {}
    # ---------------------------------------------------------------- Part 1: the test that remove_rotation applies, segment by segment
    segs = []; freq = np.linspace(1 / 5.0, 1 / 0.08, 6000)                      # search.py line 71
    for s in SEC2:
        t, f, cad = raw[s]; fr, info = search.remove_rotation(t, f); assert info == [] and np.array_equal(fr, f), (s, info)      # nothing was done
        gaps = np.where(np.diff(t) > 0.5)[0]; bounds = np.r_[0, gaps + 1, len(t)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a < 1000:
                segs.append(dict(sector=s, n=int(b - a), skipped="fewer than 1000 points")); continue
            tt, ff = t[a:b], f[a:b]; k = np.floor((tt - tt[0]) / (10 / 1440)).astype(np.int64)
            uk, inv, cnt = np.unique(k, return_inverse=True, return_counts=True); tb = np.bincount(inv, tt) / cnt; fb = np.bincount(inv, ff) / cnt
            pw = LombScargle(tb, fb).power(freq); j = int(np.argmax(pw)); prot, pmx = 1 / freq[j], float(pw[j]); near = (1 / freq > 0.43) & (1 / freq < 0.47)
            why = "period of the highest peak not below 1.5 d" if not prot < 1.5 else ("power of the highest peak not above 0.10" if not pmx > 0.10 else "would act")
            segs.append(dict(sector=s, n=int(b - a), days=float(tt[-1] - tt[0]), peak_period_d=float(prot), peak_power=pmx, power_near_0p45d=float(pw[near].max()), why_no_action=why))
            print(f"S{s} segment of {tt[-1] - tt[0]:.1f} d: highest peak at {prot:.2f} d (power {pmx:.3f}); highest power at 0.43-0.47 d {pw[near].max():.3f} -> {why}", flush=True)
    used = [x for x in segs if "why_no_action" in x]
    out["filter"] = dict(segments=segs, n_segments=len(used), n_peak_period_too_long=sum(x["why_no_action"].startswith("period") for x in used), n_power_too_low=sum(x["why_no_action"].startswith("power") for x in used),
                         n_would_act=sum(x["why_no_action"] == "would act" for x in used), peak_period_range_of_those_d=[min(x["peak_period_d"] for x in used if x["why_no_action"].startswith("period")), max(x["peak_period_d"] for x in used if x["why_no_action"].startswith("period"))],
                         power_near_0p45d_range=[min(x["power_near_0p45d"] for x in used), max(x["power_near_0p45d"] for x in used)])
    assert out["filter"]["n_would_act"] == 0
    print("filter:", {k: v for k, v in out["filter"].items() if k != "segments"}, flush=True)
    # ---------------------------------------------------------------- Part 2: the null of night3_excess_null.py Part 1, with more phases
    real = EN["flattened"]["real_window_mean_ppm"]; real_pos = None
    zs = {s: np.load(f"{PROJ}/results/apA_317801367_s{s}.npz") for s in SEC2}

    def train(phs):
        pool = []
        for s in SEC2:
            t, f, cad = raw[s]; fa = float(zs[s]["fracA"])
            fl, _ = reduce_(t, f, np.abs(fold(t, T0_OLD + phs * P_OLD, P_OLD)) < D_OLD); hrs = fold(t, T0 + phs * P, P) * 24
            win = np.isfinite(fl) & (hrs >= -T14H / 2 - W_H) & (hrs < -T14H / 2); ep = np.round((t - T0 - phs * P) / P)
            for e in np.unique(ep[win]):
                qq = win & (ep == e)
                if qq.sum() >= 0.6 * W_H * 30:
                    pool.append((fl[qq] - 1.0) / fa)
        return pool

    # (a) the same 60 phases as night3_excess_null.py: must give its numbers
    rng = np.random.default_rng(31); ph60 = np.sort(np.r_[rng.uniform(0.07, 0.43, 30), rng.uniform(0.57, 0.93, 30)]); v60 = []
    for phs in ph60:
        pool = train(phs)
        if len(pool) >= 5:
            v60.append(float(np.concatenate(pool).mean() * 1e6))
    v60 = np.array(v60); n0 = EN["flattened"]["null"]
    assert len(v60) == n0["n_trains"] and abs(v60.std(ddof=1) - n0["sd_ppm"]) < 1e-6 and abs(v60.mean() - n0["mean_ppm"]) < 1e-6, (len(v60), v60.std(ddof=1), n0["sd_ppm"])
    print(f"the 60 phases of night3_excess_null.py reproduced: mean {v60.mean():+.0f}, sd {v60.std(ddof=1):.0f} ppm", flush=True)
    # (b) 300 new phases
    rng = np.random.default_rng(404); ph300 = np.sort(np.r_[rng.uniform(0.07, 0.43, 150), rng.uniform(0.57, 0.93, 150)]); rows = []
    for i, phs in enumerate(ph300):
        pool = train(phs)
        if len(pool) >= 5:
            rows.append((float(phs), float(np.concatenate(pool).mean() * 1e6), len(pool), int(sum(x.mean() > 0 for x in pool))))
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/300 phases", flush=True)
    v = np.array([r[1] for r in rows]); n8 = [r for r in rows if r[2] == 8]
    # the real train, measured in the same way (phase 0)
    pool0 = train(0.0); real_here = float(np.concatenate(pool0).mean() * 1e6); real_pos = (int(sum(x.mean() > 0 for x in pool0)), len(pool0))
    # "real" of night3_excess_null.py pools every point of the window; the null trains (there and here) keep a window only if it is
    # at least 60 % covered. real_here applies that rule to the real transits as well, so that both are measured alike.
    print(f"real transits: {real:+.1f} ppm pooled (night3_excess_null.py), {real_here:+.1f} ppm with the coverage rule of the null trains; {real_pos[0]} of {real_pos[1]} windows positive", flush=True)
    out["null_300"] = dict(real_ppm=real, real_same_rule_ppm=real_here, z_same_rule=float((real_here - v.mean()) / v.std(ddof=1)), n_ge_same_rule=int((v >= real_here).sum()), real_windows_positive=real_pos, n_trains=int(len(v)), mean_ppm=float(v.mean()), sd_ppm=float(v.std(ddof=1)), z=float((real - v.mean()) / v.std(ddof=1)), n_ge=int((v >= real).sum()),
                           frac_ge=float((v >= real).mean()), n_abs_ge=int((np.abs(v) >= abs(real)).sum()), n_trains_with_8_windows=len(n8), frac_of_those_with_7_or_more_positive=float(np.mean([r[3] >= 7 for r in n8])) if n8 else None,
                           null_60=dict(n_trains=int(len(v60)), mean_ppm=float(v60.mean()), sd_ppm=float(v60.std(ddof=1)), z=float((real - v60.mean()) / v60.std(ddof=1)), n_ge=int((v60 >= real).sum())), trains=rows)
    print("null with 300 phases:", {k: v_ for k, v_ in out["null_300"].items() if k != "trains"})
    json.dump(out, open(f"{PROJ}/results/dr4_night3_round4_checks.json", "w"), indent=1)


if __name__ == "__main__":
    main()
