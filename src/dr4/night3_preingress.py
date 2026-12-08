"""EXPLORATORY (2026-12-04, second referee round; NOT pre-registered).

Follow-up to night3_fit_residuals.py. The folded fit of the flattened 2-min light curves leaves a mean residual of about
+1.4 ppt in the 2.5 h before ingress. Those light curves were flattened with a mask of +-3.7 h around each transit, so the
trend inside that window is interpolated. Here the same window is examined in photometry that was never flattened: the raw
aperture sums of night2_tdv_uniform.py (all eight sectors), with the baseline fitted together with each transit
("harm": quadratic plus two harmonics of the neighbour's spot period; "pre": spot model subtracted, then a quadratic).
For each transit: the mean residual in the 2.5 h before first contact and after last contact, as a fraction of the fitted
depth; the factor by which the fitted baseline would suppress a box-shaped excess in that window (from the hat matrix);
and the same statistic in windows elsewhere in the +-0.55 d cut-out, as the reference for the red noise.
Output: results/dr4_night3_preingress.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N
import night2_tdv_uniform as U
W = 2.5 / 24.0
data = U.load_raw(); prots = {s: U.spot_period(data[s][0], data[s][1]) for s in U.SECTORS}
H_T14 = json.load(open(f"{N.PROJ}/results/dr4_night3_fit_residuals.json"))["T14_h"] / 48.0          # half the duration of the adopted fit, in days: the same window as in the folded fit
out = dict(window_h=2.5, half_T14_h=H_T14 * 24, modes={})
for mode in ("harm", "pre"):
    tr = U.singles(U.windows(U.reduce_(data, mode), U.real_tcs(data), prots), mode); rows = []
    for d in tr:
        b = d["b_single"]; c2, dtc, c, r = U.fit_single(d, b, U.AR0, mode); x = d["t"] - (d["tc0"] + dtc)
        g = N.shape(d["t"], d["tc0"] + dtc, b, U.AR0, d["cad"]); A = np.column_stack(U.base_cols(d["t"] - d["tc0"], d["prot"], mode) + [g])
        depth = float(np.max(np.abs(c[-1] * g))); h = H_T14
        pinv = np.linalg.pinv(A)
        def stat(a0, a1):
            q = (x >= a0) & (x < a1)
            if q.sum() < 0.6 * W * 86400 / d["cad"]:
                return None
            bx = q.astype(float); att = float((bx - A @ (pinv @ bx))[q].mean())
            return float(r[q].mean() / depth), att, int(q.sum())
        pre, post = stat(-h - W, -h), stat(h, h + W)
        ref = [stat(a0, a0 + W) for a0 in np.arange(-U.HALF, U.HALF - W + 1e-9, W / 2) if (a0 + W <= -h - W) or (a0 >= h + W)]
        rows.append(dict(sector=int(d["sector"]), epoch=int(d["tag"]), cadence_s=float(d["cad"]), b_single=float(b), half_T14_h=float(h * 24), depth_fit=depth,
                         pre=pre, post=post, reference=[v[0] for v in ref if v is not None], sigma_point_over_depth=float(d["sigma"] / depth)))
    def summ(sel, key):
        v = np.array([r_[key][0] for r_ in rows if sel(r_) and r_[key] is not None]); a = np.array([r_[key][1] for r_ in rows if sel(r_) and r_[key] is not None])
        return dict(n=int(len(v)), mean=float(v.mean()), sem=float(v.std(ddof=1) / np.sqrt(len(v))), n_positive=int((v > 0).sum()), mean_attenuation=float(a.mean()), mean_corrected=float((v / a).mean()), sem_corrected=float((v / a).std(ddof=1) / np.sqrt(len(v))))
    S = {}
    for nm, sel in (("2-min sectors", lambda r_: r_["cadence_s"] < 150), ("200-s sectors", lambda r_: r_["cadence_s"] > 150), ("all", lambda r_: True)):
        refv = np.concatenate([r_["reference"] for r_ in rows if sel(r_)])
        S[nm] = dict(pre=summ(sel, "pre"), post=summ(sel, "post"), reference_sd_single_window=float(refv.std()), reference_mean=float(refv.mean()), n_reference=int(len(refv)))
        p, q = S[nm]["pre"], S[nm]["post"]
        print(f"{mode:5s} {nm:14s}: before ingress {100 * p['mean']:+.1f} +- {100 * p['sem']:.1f} % of the depth ({p['n_positive']} of {p['n']} positive; suppression factor {p['mean_attenuation']:.2f}, corrected {100 * p['mean_corrected']:+.1f} +- {100 * p['sem_corrected']:.1f} %); "
              f"after egress {100 * q['mean']:+.1f} +- {100 * q['sem']:.1f} % ({q['n_positive']} of {q['n']}); reference windows: sd {100 * S[nm]['reference_sd_single_window']:.1f} % for one transit")
    print("      per transit, before ingress (% of depth):", {f"{r_['sector']}/{r_['epoch']}": (None if r_["pre"] is None else round(100 * r_["pre"][0], 1)) for r_ in rows})
    out["modes"][mode] = dict(transits=rows, summary=S)
# The depth itself is examined in night3_depth_check.py, which calibrates each treatment with injected copies of the transit.
# (A first comparison here used the depths of the joint fits without that calibration; the treatment "pre" removes a tenth of
# a transit, so the comparison overstated the disagreement, and it was dropped before it reached the paper.)
out["flattened_fit"] = json.load(open(f"{N.PROJ}/results/dr4_night3_fit_residuals.json"))
ff = out["flattened_fit"]; out["flattened_fit_fraction_of_depth"] = ff["pre_ingress_mean_ppm"] / ff["depth_ppm"]
print(f"flattened light curves (folded fit): {100 * out['flattened_fit_fraction_of_depth']:+.1f} % of the depth")
json.dump(out, open(f"{N.PROJ}/results/dr4_night3_preingress.json", "w"), indent=1)
