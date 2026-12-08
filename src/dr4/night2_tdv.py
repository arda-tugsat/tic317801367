"""EXPLORATORY (2026-12-03/04, after the DR4 release; NOT pre-registered): is the transit of b getting LONGER?

Per-transit durations (night2_precession.py, run 1) rose from 3.53 h (2019-2021) to 3.91 h (2025-2026). Before that is
believed it has to survive an END-TO-END injection-recovery on the real light curves:
  for every sector, fake transits of known shape (b_true = 0.70 or 0.82, a/R* = 18.85, depth scaled to the sector's
  observed depth) are multiplied into the aperture flux at phases 0.14-0.86 (away from the real transit and the
  secondary), then the full chain runs exactly as for the real transits: neighbour spot-signal removal (rot_clean) on
  the whole sector, 1.1-day window, quadratic baseline, free mid-time and depth, b profiled on a grid at fixed a/R*.
  -> per-sector duration BIAS (recovered - true) and empirical per-transit SCATTER, which contains the red noise, the
     M dwarf's spot residuals and the aperture differences between 2018 and 2026.
Then the real durations are bias-corrected, given the empirical errors, and tested for a trend.
CAVEAT (referee, confirmed in src/two_aperture.py:93-97): for the four 2-min sectors the "aperture flux" on disk is NOT
raw - it was rotation-filtered and flattened (0.75-d window) with the REAL transits masked. The fakes are injected after
that step, so in those sectors real and fake transits are not treated alike. night2_tdv_uniform.py removes the asymmetry.
Also: coverage of each real transit (partial transits flagged), and the trend without them.
Writes results/dr4_night2_tdv.json and figures/dr4/night2_tdv.png
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N

PROJ = N.PROJ
AR = 18.85
BGRID = np.arange(0.30, 1.085, 0.01)
# v2 (2026-12-04 00:40): 24 phases instead of 8, and each fake transit is injected ONCE (see the note in main()).
PHASES = tuple(np.round(np.r_[np.arange(0.14, 0.44, 0.025), np.arange(0.57, 0.87, 0.025)], 3))


def raw_sectors():
    data = {}
    for s in (6, 33, 107, 108):
        z = np.load(f"{PROJ}/results/apA_317801367_s{s}.npz")
        t, f = z["t"], z["f"]; ok = np.isfinite(t) & np.isfinite(f)
        data[s] = (t[ok], f[ok] / np.nanmedian(f[ok]), 120.0, True)
    for s in (87, 98, 109, 110):
        t, f = N.tesscut_lc(s); data[s] = (t, f, 200.0, True)
    z = np.load(f"{PROJ}/results/system_lc_317801367.npz")
    m = z["s"] == 98
    data["98b"] = (z["t"][m], z["f"][m], 200.0, False)          # already detrended (used only if the cutout lacks an epoch)
    return data


def t14_fit(t, f, tc0, cad):
    d = dict(t=t, f=f, tc0=tc0, cad=cad)
    chi = np.array([N.fit_single(d, b, AR)[0] for b in BGRID])
    i = int(np.argmin(chi))
    c2, dtc, c = N.fit_single(d, BGRID[i], AR)
    return float(N.t14_of(BGRID[i], AR)), float(BGRID[i]), float(c[3]), float(dtc), bool(i in (0, len(BGRID) - 1))


def coverage(t, tc, T14_h=3.8, cad=120.0):
    """fraction of the expected cadences present in [-T14/2-0.5 h, +T14/2+0.5 h]"""
    half = (T14_h / 2 + 0.5) / 24
    n_exp = 2 * half * 86400 / cad
    n_in = int(np.sum(np.abs(t - tc) < half))
    ing = int(np.sum((t - tc > -T14_h / 48 - 0.02) & (t - tc < -T14_h / 48 + 0.02)))
    egr = int(np.sum((t - tc > T14_h / 48 - 0.02) & (t - tc < T14_h / 48 + 0.02)))
    return n_in / n_exp, ing, egr


def main():
    import csv
    real = json.load(open(f"{PROJ}/results/dr4_night2_precession.json"))["single"]     # run-1 per-transit fits
    tt = {int(r["epoch"]): float(r["tc_bjd_tdb"]) - N.BTJD0 for r in csv.DictReader(open(f"{PROJ}/paper/data/transit_times.csv"))}
    data = raw_sectors()
    cleaned = {k: ((v[0], N.rot_clean(v[0], v[1])[0], v[2]) if v[3] else (v[0], v[1], v[2])) for k, v in data.items()}

    # ---- coverage of the real transits
    cov = {}
    for r in real:
        e = int(r["epoch"]); key = r["sector"]
        t = cleaned[key][0]
        if np.abs(t - tt[e]).min() > 0.05:
            key = "98b"; t = cleaned[key][0]
        fr, ing, egr = coverage(t, tt[e], cad=cleaned[key][2])
        cov[e] = dict(key=str(key), frac=float(fr), n_ingress=ing, n_egress=egr, full=bool(fr > 0.85 and ing > 3 and egr > 3))
    print("coverage:", {e: (round(c["frac"], 2), c["n_ingress"], c["n_egress"], c["full"]) for e, c in cov.items()})

    # ---- injection-recovery, end to end
    inj = []
    rng_b = {0: 0.70, 1: 0.82}
    for key, (t, f, cad, raw) in data.items():
        real_in = [e for e, c in cov.items() if c["key"] == str(key)]
        if not real_in:
            continue
        # median observed depth scale of the real transits in this sector, so the fake transit has the same S/N
        ds = float(np.median([r["depth_scale"] for r in real if int(r["epoch"]) in real_in]))
        for k_ph, ph in enumerate(PHASES):
            b_true = rng_b[k_ph % 2]
            # BUG FIXED (found by the Mythos referee, 2026-12-04): N.shape() is a PERIODIC batman model, so one call
            # already puts a fake transit at tc + n*P for every n. Version 1 called it once per real epoch and so
            # multiplied 2-4 copies into the same place: the fakes were 2-4 times too deep and their duration scatter
            # (used as the error of the real durations) was too small. Now: one call per phase.
            tc_ref = tt[real_in[0]] + ph * N.P_B
            fi = f * (1.0 + ds * N.shape(t, tc_ref, b_true, AR, cad))
            fakes = [tc_ref + n * N.P_B for n in range(-4, 5) if t.min() + 0.6 < tc_ref + n * N.P_B < t.max() - 0.6]
            fc = N.rot_clean(t, fi)[0] if raw else fi
            for tc in fakes:
                w = np.abs(t - tc) < 0.55
                fr, ing, egr = coverage(t, tc, cad=cad)
                if w.sum() < 60 or fr < 0.5:
                    continue
                T, b, dsc, dtc, edge = t14_fit(t[w], fc[w], tc, cad)
                T_true = float(N.t14_of(b_true, AR))
                inj.append(dict(key=str(key), sector=int(str(key).replace("98b", "98")), phase=ph, tc=float(tc), b_true=b_true, T14_true=T_true, T14=T,
                                dT14_min=(T - T_true) * 60, b=b, depth_scale=dsc, dtc_min=dtc * 1440, edge=edge, cov=float(fr), full=bool(fr > 0.85 and ing > 3 and egr > 3)))
                print(f"  inj {str(key):>4s} ph {ph:.2f} b_true {b_true:.2f}: T14 {T:.2f} h (true {T_true:.2f}) -> {inj[-1]['dT14_min']:+6.1f} min  cov {fr:.2f}", flush=True)

    # ---- per-sector bias and scatter (full-coverage injections only)
    sec_stats = {}
    for s in sorted({i["sector"] for i in inj}):
        x = np.array([i["dT14_min"] for i in inj if i["sector"] == s and i["full"] and not i["edge"]])
        if len(x) >= 3:
            sec_stats[s] = dict(n=int(len(x)), bias_min=float(np.mean(x)), bias_err_min=float(np.std(x, ddof=1) / np.sqrt(len(x))),
                                scatter_min=float(np.std(x, ddof=1)), mad_min=float(1.4826 * np.median(np.abs(x - np.median(x)))))
    print("per-sector injection stats:", json.dumps(sec_stats, indent=0))
    allx = np.array([i["dT14_min"] for i in inj if i["full"] and not i["edge"]])

    # ---- corrected real durations and the trend
    rows = []
    for r in real:
        e = int(r["epoch"]); s = int(r["sector"])
        st = sec_stats.get(s)
        if st is None:
            continue
        rows.append(dict(epoch=e, sector=s, year=r["year"], T14_raw_h=r["T14_h"], T14_corr_h=r["T14_h"] - st["bias_min"] / 60,
                         err_h=np.hypot(st["scatter_min"], st["bias_err_min"]) / 60, full=cov[e]["full"], cov=cov[e]["frac"]))

    def trend(sel, lab):
        R = [r for r, k in zip(rows, sel) if k]
        y = np.array([r["T14_corr_h"] for r in R]); e = np.array([r["err_h"] for r in R]); x = np.array([r["year"] for r in R])
        x0 = np.average(x, weights=1 / e ** 2)
        A = np.column_stack([np.ones_like(x), x - x0]) / e[:, None]
        C = np.linalg.inv(A.T @ A); b = C @ (A.T @ (y / e))
        chi2 = float(np.sum(((y - b[0] - b[1] * (x - x0)) / e) ** 2)); dof = len(y) - 2
        chi2c = float(np.sum(((y - np.average(y, weights=1 / e ** 2)) / e) ** 2))
        from scipy import stats
        out = dict(label=lab, n=len(y), slope_min_per_yr=float(b[1] * 60), sigma_min_per_yr=float(np.sqrt(C[1, 1]) * 60),
                   z=float(b[1] / np.sqrt(C[1, 1])), chi2_line=chi2, chi2_const=chi2c, dof_line=dof,
                   p_const=float(stats.chi2.sf(chi2c, len(y) - 1)), p_line=float(stats.chi2.sf(chi2, dof)),
                   dchi2=chi2c - chi2, T14_at_x0_h=float(b[0]), x0=float(x0))
        early = y[x < 2022]; late = y[x > 2025.5]
        if len(early) >= 2 and len(late) >= 2:
            tt_ = stats.ttest_ind(late, early, equal_var=False)
            mw = stats.mannwhitneyu(late, early, alternative="two-sided")
            out.update(early_mean_h=float(early.mean()), late_mean_h=float(late.mean()), welch_t=float(tt_.statistic), welch_p=float(tt_.pvalue),
                       mannwhitney_p=float(mw.pvalue), n_early=int(len(early)), n_late=int(len(late)))
        print(f"{lab}: n={out['n']} slope {out['slope_min_per_yr']:+.2f} +- {out['sigma_min_per_yr']:.2f} min/yr (z {out['z']:+.1f}); "
              f"chi2 const {chi2c:.1f}/{len(y) - 1} (p {out['p_const']:.1e}), line {chi2:.1f}/{dof} (p {out['p_line']:.2f}); "
              f"Welch p {out.get('welch_p', float('nan')):.3g}, Mann-Whitney p {out.get('mannwhitney_p', float('nan')):.3g}")
        return out

    res = dict(sector_injection=sec_stats, injections=inj, coverage=cov, rows=rows,
               injection_overall=dict(n=int(len(allx)), bias_min=float(np.mean(allx)), scatter_min=float(np.std(allx, ddof=1))))
    res["trend_all"] = trend([True] * len(rows), "all transits, bias-corrected, empirical errors")
    res["trend_full"] = trend([r["full"] for r in rows], "full-coverage transits only")
    res["trend_2min"] = trend([r["sector"] in (6, 33, 107, 108) for r in rows], "2-min apertures only (same reduction 2018 and 2026)")
    res["trend_no_s98"] = trend([r["sector"] != 98 for r in rows], "without Sector 98")
    # convert to db/dt at fixed a/R*: dT14/db
    db = 1e-3; b0 = 0.77
    dTdb = (N.t14_of(b0 + db, AR) - N.t14_of(b0 - db, AR)) / (2 * db) * 60     # min per unit b
    res["dT14_db_min"] = float(dTdb)
    res["bdot_per_yr"] = dict(value=res["trend_all"]["slope_min_per_yr"] / dTdb, sigma=res["trend_all"]["sigma_min_per_yr"] / abs(dTdb))
    print("dT14/db =", round(dTdb, 1), "min;  db/dt =", json.dumps(res["bdot_per_yr"]))
    json.dump(res, open(f"{PROJ}/results/dr4_night2_tdv.json", "w"), indent=1, default=float)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    for full, mk in ((True, "o"), (False, "s")):
        R = [r for r in rows if r["full"] == full]
        if R:
            ax[0].errorbar([r["year"] for r in R], [r["T14_corr_h"] for r in R], [r["err_h"] for r in R], fmt=mk, color="k" if full else "grey",
                           ms=5, lw=0.9, label="full coverage" if full else "partial coverage")
    tr = res["trend_all"]; xx = np.linspace(2018.6, 2027.2, 50)
    ax[0].plot(xx, tr["T14_at_x0_h"] + tr["slope_min_per_yr"] / 60 * (xx - tr["x0"]), "r-",
               label=f"{tr['slope_min_per_yr']:+.2f} ± {tr['sigma_min_per_yr']:.2f} min/yr")
    ax[0].set_xlabel("year"); ax[0].set_ylabel("transit duration T14 (h), bias-corrected"); ax[0].legend(fontsize=8)
    ax[0].set_title("TIC 317801367 b: transit duration vs time")
    for s in sorted(sec_stats):
        x = [i["dT14_min"] for i in inj if i["sector"] == s and i["full"] and not i["edge"]]
        ax[1].plot(np.full(len(x), s) + np.random.default_rng(s).uniform(-1.5, 1.5, len(x)), x, "o", ms=3, alpha=0.7)
        ax[1].errorbar(s, sec_stats[s]["bias_min"], sec_stats[s]["bias_err_min"], fmt="_", color="r", ms=14, lw=1.5)
    ax[1].axhline(0, color="grey", lw=0.6); ax[1].set_xlabel("TESS sector"); ax[1].set_ylabel("recovered − injected T14 (min)")
    ax[1].set_title("End-to-end injection-recovery (fake transits at other phases)")
    fig.tight_layout(); fig.savefig(f"{PROJ}/figures/dr4/night2_tdv.png", dpi=140); plt.close(fig)
    print("written")


if __name__ == "__main__":
    main()
