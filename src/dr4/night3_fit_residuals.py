"""EXPLORATORY (2026-12-04, second referee round; NOT pre-registered).

The reader referee saw a run of positive residuals before ingress in the folded transit fit (Figure "fit", lower panel).
This script measures it: the mean residual of the 2-min data in the 2.5 h before first contact, for all sectors and for each,
and the scatter of windows of the same length elsewhere out of transit. That scatter is NOT a null for the tested window: the
light curves were flattened with +-3.6 h around each transit masked, so most of the tested window is interpolated while the
comparison windows are filtered (third referee round; version 1, which stored a z-score from this comparison, is kept as
night3_fit_residuals_v1_with_z_against_filtered_windows.py). The null is in night3_excess_null.py.
The data and the model are those of make_figs_v3.fig_fit; the limb darkening is the pair that the adopted fit held fixed.
Output: results/dr4_night3_fit_residuals.json
"""
import glob, json, os, sys
import numpy as np
import batman
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
FIT = json.load(open(f"{PROJ}/paper/data/fitF_317801367.json"))
T0, P, k, b, rho = (FIT[x][1] for x in ("T0_btjd", "P", "k", "b", "rho_star_fit"))
G = 6.674e-8; aR = ((G * rho * (P * 86400) ** 2) / (3 * np.pi)) ** (1 / 3)
pm = batman.TransitParams(); pm.t0, pm.per, pm.rp, pm.a, pm.inc, pm.ecc, pm.w = 0.0, P, k, aR, np.degrees(np.arccos(b / aR)), 0.0, 90.0
pm.u, pm.limb_dark = [0.22, 0.31], "quadratic"
T14 = P / np.pi * np.arcsin(np.sqrt((1 + k) ** 2 - b ** 2) / (aR * np.sin(np.radians(pm.inc)))) * 24.0
ph_all, res_all, sec_all, ep_all = [], [], [], []
for fn in sorted(glob.glob(f"{PROJ}/results/apA_317801367_s*.npz")):
    z = np.load(fn); fr = float(z["fracA"]); ok = np.isfinite(z["f"]); t = z["t"][ok]
    ph = ((t - T0 + 0.5 * P) % P) - 0.5 * P; w = np.abs(ph) < 0.4
    fl = 1 - (1 - z["f"][ok][w]) / fr; mod = batman.TransitModel(pm, ph[w], supersample_factor=3, exp_time=2 / 1440).light_curve(pm)
    s = int(os.path.basename(fn).split("_s")[1].split(".")[0]); ph_all.append(ph[w] * 24); res_all.append(fl - mod); sec_all.append(np.full(w.sum(), s)); ep_all.append(np.round((t[w] - T0) / P).astype(int))
ph, res, sec, ep = map(np.concatenate, (ph_all, res_all, sec_all, ep_all))
W = 2.5; t1 = -T14 / 2
def mean_win(a, b_, m=None):
    q = (ph >= a) & (ph < b_) if m is None else (ph >= a) & (ph < b_) & m
    return (float(res[q].mean()), int(q.sum())) if q.sum() > 20 else (np.nan, int(q.sum()))
pre, npre = mean_win(t1 - W, t1)
# comparison windows of the same length, out of transit, not touching the transit or the tested window
starts = [a for a in np.arange(-9.6, 9.6 - W + 1e-9, 0.25) if (a + W <= t1 - W - 0.01) or (a >= T14 / 2 + 0.25)]
cmp_ = np.array([mean_win(a, a + W)[0] for a in starts]); cmp_ = cmp_[np.isfinite(cmp_)]
per_sec = {}
for s in sorted(set(sec.tolist())):
    v, n_ = mean_win(t1 - W, t1, sec == s); per_sec[str(s)] = dict(mean_ppm=None if not np.isfinite(v) else float(v * 1e6), n=n_)
per_ep = {}
for e in sorted(set(ep.tolist())):
    v, n_ = mean_win(t1 - W, t1, ep == e)
    if np.isfinite(v): per_ep[str(e)] = dict(mean_ppm=float(v * 1e6), n=n_, sector=int(sec[ep == e][0]))
post, npost = mean_win(T14 / 2, T14 / 2 + W)
out = dict(T14_h=float(T14), window_h=W, pre_ingress_mean_ppm=float(pre * 1e6), n_points=npre, white_noise_error_ppm=float(res[(ph < t1 - W) | (ph > T14 / 2 + W)].std() / np.sqrt(npre) * 1e6),
           filtered_windows_elsewhere=dict(n_windows=int(len(cmp_)), sd_ppm=float(cmp_.std() * 1e6), mean_ppm=float(cmp_.mean() * 1e6), note="filtered data; not a null for the interpolated window"),
           post_egress_mean_ppm=float(post * 1e6), per_sector=per_sec, per_transit=per_ep, depth_ppm=float(k ** 2 * 1e6))
print(f"T14 = {T14:.2f} h; mean residual in the {W} h before ingress: {pre * 1e6:+.0f} ppm ({npre} points; white-noise error {out['white_noise_error_ppm']:.0f} ppm); after egress {post * 1e6:+.0f} ppm")
print(f"filtered windows elsewhere ({len(cmp_)}): sd {cmp_.std() * 1e6:.0f} ppm (not a null for the tested window; see night3_excess_null.py)")
print("per sector:", {s: (None if v["mean_ppm"] is None else round(v["mean_ppm"])) for s, v in per_sec.items()})
print("per transit:", {e: (round(v["mean_ppm"]), v["sector"]) for e, v in per_ep.items()})
json.dump(out, open(f"{PROJ}/results/dr4_night3_fit_residuals.json", "w"), indent=1)
