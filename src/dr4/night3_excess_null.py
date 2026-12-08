"""EXPLORATORY (2026-12-04, third referee round; NOT pre-registered).

Follow-up to night3_fit_residuals.py and night3_preingress.py, after both referees of the third round found that
  (1) the template filter for the neighbour's spot signal (search.remove_rotation) did not act on the 2-min light curves of the
      transit fit, so that these still contain the 0.45-d modulation;
  (2) the flattening mask was |phase| < 0.149 d about the ephemeris of the first analysis (run recorded in REPORT.md), not
      +-3.7 h about the adopted one;
  (3) the excess before ingress has to be judged against the same measurement at other orbital phases.
I reproduce each here with the project's own reduction code.

Part 1, flattened 2-min light curves (the reduction of src/two_aperture.py lines 92-94):
  - does the stored light curve follow from the raw aperture sums with the recorded arguments, and did the filter act;
  - the modulation that is left in the stored light curves (sinusoid plus first harmonic, period free near 0.45 d);
  - the share of the tested window that lies inside the mask, and the excess inside and outside it;
  - null: the whole reduction repeated with the mask at other orbital phases; mean of the same window over the train.
Part 2, photometry that was never flattened (the statistic of night3_preingress.py): trains of injected transit copies at
  random other phases, measured in the same way; scatter of the train means before ingress and after egress.
Output: results/dr4_night3_excess_null.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N
import night2_tdv_uniform as U
PROJ = N.PROJ
FIT = json.load(open(f"{PROJ}/paper/data/fitF_317801367.json")); T0, P = FIT["T0_btjd"][1], FIT["P"][1]
FR = json.load(open(f"{PROJ}/results/dr4_night3_fit_residuals.json")); T14H = FR["T14_h"]; W_H = FR["window_h"]
P_OLD, T0_OLD, D_OLD = 11.624551, 1475.80409, 0.149          # arguments of the run that wrote results/apA_*.npz (REPORT.md, "src/two_aperture.py 317801371 317801367 317801371 ...")
SEC2 = (6, 33, 107, 108)
W = W_H / 24.0; H = T14H / 48.0


def stats_for(tr, mode):
    """the statistic of night3_preingress.py: mean residual before first and after last contact, as a fraction of the fitted depth"""
    rows = []
    for d in tr:
        b = d["b_single"]; c2, dtc, c, r = U.fit_single(d, b, U.AR0, mode); x = d["t"] - (d["tc0"] + dtc)
        g = N.shape(d["t"], d["tc0"] + dtc, b, U.AR0, d["cad"]); depth = float(np.max(np.abs(c[-1] * g)))
        def stat(a0, a1):
            q = (x >= a0) & (x < a1)
            return float(r[q].mean() / depth) if q.sum() >= 0.6 * W * 86400 / d["cad"] else None
        rows.append((float(d["cad"]), stat(-H - W, -H), stat(H, H + W)))
    return rows


def group_means(rows):
    out = {}
    for nm, sel in (("2-min sectors", lambda c: c < 150), ("200-s sectors", lambda c: c > 150), ("all", lambda c: True)):
        for key, col in (("pre", 1), ("post", 2)):
            v = [r[col] for r in rows if sel(r[0]) and r[col] is not None]
            out[f"{nm}|{key}"] = (float(np.mean(v)), len(v)) if len(v) >= 4 else (None, len(v))
    return out


def null_train(args):
    phase, mode, depth_scale, prots = args
    data = U.load_raw(); tcs = []; inj = {}
    for s, (t, f, cad) in data.items():
        mult = np.ones_like(f); e0 = np.ceil((t.min() - U.T0_BTJD) / N.P_B - phase)
        for n in range(int(e0), int(e0) + 4):
            tc = U.T0_BTJD + (n + phase) * N.P_B
            if not (t.min() + 0.6 < tc < t.max() - 0.6):
                continue
            w = np.abs(t - tc) < 0.3; mult[w] *= 1.0 + depth_scale[s] * N.shape(t[w], tc, U.B_MEAN, U.AR0, cad); tcs.append((s, tc, f"fake{n}"))
        inj[s] = (t, f * mult, cad)
    tr = U.singles(U.windows(U.reduce_(inj, mode), tcs, prots), mode)
    return dict(phase=float(phase), mode=mode, means=group_means(stats_for(tr, mode)))


def main():
    import lightkurve as lk
    sys.path.insert(0, f"{PROJ}/src"); import search
    raw = U.load_raw(); out = dict(recorded_arguments=dict(P=P_OLD, T0=T0_OLD, D_days=D_OLD, D_hours=D_OLD * 24), flattened={}, unflattened={})
    fold = lambda t, t0, per: ((t - t0 + 0.5 * per) % per) - 0.5 * per
    def reduce_(t, f, msk):
        fr, info = search.remove_rotation(t, f)
        return lk.LightCurve(time=t, flux=fr).flatten(window_length=int(round(0.75 / (2 / 1440))) | 1, mask=msk).flux.value, info
    # ---------------------------------------------------------------- Part 1
    per_sec = {}; pooled_real = []; pooled_in = []; pooled_out = []
    for s in SEC2:
        z = np.load(f"{PROJ}/results/apA_317801367_s{s}.npz"); t, f, cad = raw[s]; fa = float(z["fracA"])
        assert len(t) == len(z["t"]) and np.allclose(t, z["t"]), s
        fl, info = reduce_(t, f, np.abs(fold(t, T0_OLD, P_OLD)) < D_OLD); ok = np.isfinite(fl) & np.isfinite(z["f"])
        d_rec = (fl - z["f"])[ok] * 1e6
        fl2, _ = reduce_(t, f, np.abs(fold(t, T0, P)) < T14H / 24.0); d_alt = (fl2 - z["f"])[ok] * 1e6
        # modulation left in the stored light curve, away from the transits, in units of the F star's flux (Equation "deblend")
        ph = fold(t, T0, P); q = ok & (np.abs(ph) > 0.3); r = (z["f"][q] - 1.0) / fa; best = None
        for pr in np.linspace(0.43, 0.47, 401):
            w_ = 2 * np.pi * t[q] / pr; A = np.column_stack([np.ones(q.sum()), np.sin(w_), np.cos(w_), np.sin(2 * w_), np.cos(2 * w_)]); c, *_ = np.linalg.lstsq(A, r, rcond=None); c2 = float(np.sum((r - A @ c) ** 2))
            if best is None or c2 < best[0]:
                best = (c2, pr, c)
        xx = np.linspace(0, 2 * np.pi, 400); mod = best[2][1] * np.sin(xx) + best[2][2] * np.cos(xx) + best[2][3] * np.sin(2 * xx) + best[2][4] * np.cos(2 * xx)
        # the tested window in the stored light curve
        hrs = ph * 24; win = ok & (hrs >= -T14H / 2 - W_H) & (hrs < -T14H / 2); inside = np.abs(fold(t, T0_OLD, P_OLD)) < D_OLD; res = (z["f"] - 1.0) / fa
        pooled_real.append(res[win]); pooled_in.append(res[win & inside]); pooled_out.append(res[win & ~inside])
        per_sec[str(s)] = dict(filter_actions=[list(map(str, i_)) for i_ in info], rms_diff_recorded_arguments_ppm=float(np.sqrt(np.mean(d_rec ** 2))), max_diff_recorded_arguments_ppm=float(np.abs(d_rec).max()),
                               rms_diff_adopted_ephemeris_and_duration_ppm=float(np.sqrt(np.mean(d_alt ** 2))), spot_period_d=float(best[1]), spot_half_amplitude_ppm=float(0.5 * np.ptp(mod) * 1e6), fracA=fa)
        v = per_sec[str(s)]
        print(f"S{s}: filter actions {v['filter_actions']}; stored curve reproduced to {v['rms_diff_recorded_arguments_ppm']:.3f} ppm rms (max {v['max_diff_recorded_arguments_ppm']:.3f}) with the recorded arguments, {v['rms_diff_adopted_ephemeris_and_duration_ppm']:.1f} ppm with the adopted ephemeris and +-3.74 h; "
              f"modulation left: P = {v['spot_period_d']:.4f} d, half-amplitude {v['spot_half_amplitude_ppm']:.0f} ppm", flush=True)
    real = float(np.concatenate(pooled_real).mean() * 1e6); n_in = sum(len(x) for x in pooled_in); n_all = sum(len(x) for x in pooled_real)
    assert abs(real - FR["pre_ingress_mean_ppm"]) < 1.0, (real, FR["pre_ingress_mean_ppm"])
    out["flattened"].update(per_sector=per_sec, real_window_mean_ppm=real, n_points=int(n_all), frac_window_inside_mask=float(n_in / n_all),
                            mean_inside_mask_ppm=float(np.concatenate(pooled_in).mean() * 1e6), mean_outside_mask_ppm=float(np.concatenate(pooled_out).mean() * 1e6))
    rng = np.random.default_rng(31); ph_null = np.sort(np.r_[rng.uniform(0.07, 0.43, 30), rng.uniform(0.57, 0.93, 30)]); nulls = []; singles_ = []
    for phs in ph_null:
        pool = []
        for s in SEC2:
            z = np.load(f"{PROJ}/results/apA_317801367_s{s}.npz"); t, f, cad = raw[s]; fa = float(z["fracA"])
            fl, _ = reduce_(t, f, np.abs(fold(t, T0_OLD + phs * P_OLD, P_OLD)) < D_OLD); hrs = fold(t, T0 + phs * P, P) * 24
            win = np.isfinite(fl) & (hrs >= -T14H / 2 - W_H) & (hrs < -T14H / 2); ep = np.round((t - T0 - phs * P) / P)
            for e in np.unique(ep[win]):
                qq = win & (ep == e)
                if qq.sum() >= 0.6 * W_H * 30:
                    pool.append((fl[qq] - 1.0) / fa); singles_.append(float(pool[-1].mean() * 1e6))
        if len(pool) >= 5:
            nulls.append((float(phs), float(np.concatenate(pool).mean() * 1e6), len(pool)))
    nv = np.array([x[1] for x in nulls])
    out["flattened"]["null"] = dict(n_trains=int(len(nv)), mean_ppm=float(nv.mean()), sd_ppm=float(nv.std(ddof=1)), z=float((real - nv.mean()) / nv.std(ddof=1)), n_ge=int((nv >= real).sum()), n_abs_ge=int((np.abs(nv) >= abs(real)).sum()),
                                    sd_single_window_ppm=float(np.std(singles_, ddof=1)), trains=nulls)
    nl = out["flattened"]["null"]
    print(f"flattened: window mean {real:+.0f} ppm ({n_all} points, {100 * n_in / n_all:.0f} % inside the mask; inside {out['flattened']['mean_inside_mask_ppm']:+.0f}, outside {out['flattened']['mean_outside_mask_ppm']:+.0f} ppm); "
          f"null over {nl['n_trains']} phases: mean {nl['mean_ppm']:+.0f}, sd {nl['sd_ppm']:.0f} ppm (one window {nl['sd_single_window_ppm']:.0f}); z = {nl['z']:+.2f}; {nl['n_ge']} trains at least as high, {nl['n_abs_ge']} at least as large in size", flush=True)
    json.dump(out, open(f"{PROJ}/results/dr4_night3_excess_null.json", "w"), indent=1)
    # ---------------------------------------------------------------- Part 2
    from multiprocessing import Pool
    prots = {s: U.spot_period(raw[s][0], raw[s][1]) for s in U.SECTORS}; uni = json.load(open(f"{PROJ}/results/dr4_night2_tdv_uniform.json")); pre_j = json.load(open(f"{PROJ}/results/dr4_night3_preingress.json"))
    rng = np.random.default_rng(32); phases = np.sort(np.r_[rng.uniform(0.07, 0.43, 32), rng.uniform(0.57, 0.93, 32)])
    with Pool(6) as pool:
        for mode in ("harm", "pre"):
            ds = {s: float(uni["modes"][mode]["real"]["depth_scale"].get(str(s), 0.85)) for s in U.SECTORS}
            realr = group_means(stats_for(U.singles(U.windows(U.reduce_(raw, mode), U.real_tcs(raw), prots), mode), mode))
            for nm in ("2-min sectors", "200-s sectors", "all"):      # the copy of the statistic must give the numbers of night3_preingress.py
                for key in ("pre", "post"):
                    assert abs(realr[f"{nm}|{key}"][0] - pre_j["modes"][mode]["summary"][nm][key]["mean"]) < 1e-9, (mode, nm, key)
            res = pool.map(null_train, [(ph, mode, ds, prots) for ph in phases]); M = {}
            for key in realr:
                v = np.array([r["means"][key][0] for r in res if r["means"][key][0] is not None]); rv = realr[key][0]
                M[key] = dict(real=rv, n_real=realr[key][1], n_trains=int(len(v)), null_mean=float(v.mean()), null_sd=float(v.std(ddof=1)), z=float((rv - v.mean()) / v.std(ddof=1)),
                              frac_ge=float(np.mean(v >= rv)), frac_abs_ge=float(np.mean(np.abs(v - v.mean()) >= abs(rv - v.mean()))))
                print(f"unflattened {mode:5s} {key:22s}: real {100 * rv:+.2f} % of the depth ({realr[key][1]} transits); null over {len(v)} trains: mean {100 * v.mean():+.2f}, sd {100 * v.std(ddof=1):.2f} %; z = {M[key]['z']:+.2f}; "
                      f"share of trains at least as far from the mean {100 * M[key]['frac_abs_ge']:.0f} %", flush=True)
            out["unflattened"][mode] = dict(depth_scale=ds, phases=[float(x) for x in phases], stats=M)
            json.dump(out, open(f"{PROJ}/results/dr4_night3_excess_null.json", "w"), indent=1)
    print("written")


if __name__ == "__main__":
    main()
