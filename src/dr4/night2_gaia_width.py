"""EXPLORATORY (2026-12-04; NOT pre-registered): is Gaia's image of the star ELONGATED? (a companion closer than 0.1 arcsec)

Why: Gaia DR4 lists ipd_gof_harmonic_amplitude = 0.136 for this source and a scan-angle term in its G photometry
(1.1 mmag, night2_gaia_rotation.py). Both are what a barely resolved second star produces - or an instrumental effect.
The matched-filter search of night2_gaia_image.py starts at 90 mas; inside that, a companion at separation s and flux
ratio f does not make a second peak, it WIDENS the one-dimensional image when the scan runs along the pair:
        var(psi) = var_0 + f/(1+f)^2 * s^2 * cos^2(psi - theta)
so the width of the line-spread function oscillates with twice the scan angle psi.
Method: for each of the ~960 windows fit a width scale w (model = A * LSF((x - x0)/w)/w, LSF = the empirical one of
its CCD strip and field of view); remove the median per CCD strip/field of view and a slow trend in time (focus); regress
the remainder on cos 2psi, sin 2psi. Null: scan angles shuffled among transits. Sensitivity: companions injected into the raw
windows and pushed through the whole chain.
Output: results/dr4_night2_gaia_width.json
"""
import json, os, sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_gaia_image as G

PROJ = G.PROJ


def widths(P):
    """width scale per window (1 = the mean profile of its CCD strip / field of view)"""
    w = np.full(len(P.W), np.nan)
    for i in np.where(P.good)[0]:
        x = P.W[i]["x"]; d = P.d[i] - P.b0[i]; sig = P.sig[i]; lsf = P.lsf[P.gi[i]]

        def res(p):
            u = (x - P.x0[i] - p[0]) / p[2]
            m = np.where(np.abs(u) < P.xmax, lsf(np.clip(u, -P.xmax, P.xmax)), 0.0) / p[2]
            return (d - p[1] * P.A[i] * m) / sig

        s = least_squares(res, [0.0, 1.0, 1.0], bounds=([-20, 0.8, 0.85], [20, 1.2, 1.15]), x_scale=[1.0, 0.01, 0.01])
        w[i] = s.x[2]
    return w


def harmonic(P, w, yr, rng, n_null=2000):
    W = P.W
    ok = np.isfinite(w)
    dw = np.full(len(w), np.nan)
    for g in range(len(P.groups)):
        k = ok & (P.gi == g)
        if k.sum() > 10:
            dw[k] = w[k] - np.median(w[k])
    # one value per transit and field of view: mean over the CCD strips (they share the scan angle)
    key = np.array([w_["tid"] for w_ in W])
    tids = np.unique(key[ok])
    T = np.array([np.nanmean(dw[key == t]) for t in tids]); psi = np.array([np.radians(np.mean([W[i]["psi"] for i in np.where(key == t)[0]])) for t in tids])
    tt = np.array([np.mean(yr[key == t]) for t in tids]); fov = np.array([W[np.where(key == t)[0][0]]["fov"] for t in tids])
    # slow trend in time (focus), separately per field of view: cubic polynomial
    for f in (0, 1):
        k = fov == f
        if k.sum() > 8:
            T[k] = T[k] - np.polyval(np.polyfit(tt[k], T[k], 3), tt[k])
    good = np.abs(T - np.median(T)) < 5 * 1.4826 * np.median(np.abs(T - np.median(T)))
    T, psi, tt = T[good], psi[good], tt[good]
    X = np.column_stack([np.ones(len(T)), np.cos(2 * psi), np.sin(2 * psi)])
    c, *_ = np.linalg.lstsq(X, T, rcond=None)
    amp = float(np.hypot(c[1], c[2])); phase = float(np.degrees(0.5 * np.arctan2(c[2], c[1])) % 180)
    nul = np.empty(n_null)
    for j in range(n_null):
        cc, *_ = np.linalg.lstsq(X, rng.permutation(T), rcond=None); nul[j] = np.hypot(cc[1], cc[2])
    return dict(n_transits=int(len(T)), sd_per_transit=float(np.std(T)), amp=amp, pa_of_widest_deg=phase, null_median=float(np.median(nul)), null_95=float(np.percentile(nul, 95)),
                null_99p7=float(np.percentile(nul, 99.7)), p=float(np.mean(nul >= amp)), coeff=[float(c[1]), float(c[2])])


def main():
    rng = np.random.default_rng(21)
    W = G.load(); yr, _ = G.obs_times(W)
    kw = dict(xmax=G.XMAX, knots=G.KNOTS, free_bkg=False, dx_bound=25.0, margin=60.0)
    P = G.Pipeline(W, **kw).run()
    w = widths(P)
    real = harmonic(P, w, yr, rng)
    # second moment of the mean profile (per group), to convert the width amplitude into f*s^2
    u = np.linspace(-300, 300, 1201); var0 = []
    for g in range(len(P.groups)):
        l = np.clip(P.lsf[g](u), 0, None); mu = np.sum(u * l) / np.sum(l); var0.append(np.sum((u - mu) ** 2 * l) / np.sum(l))
    var0 = float(np.median(var0))
    out = dict(n_windows=int(np.isfinite(w).sum()), width_sd_per_window=float(np.nanstd(w)), var0_mas2=var0, sigma0_mas=float(np.sqrt(var0)), real=real,
               catalogue=dict(ipd_gof_harmonic_amplitude=0.13604517, ipd_gof_harmonic_phase_deg=22.471157, ruwe_single_star=1.7354299))
    print(f"windows {out['n_windows']}, width scatter per window {out['width_sd_per_window']:.4f}; second moment of the mean profile (within +-300 mas) {var0:.0f} mas^2 (sigma {np.sqrt(var0):.1f} mas)")
    print("REAL:", json.dumps(real), flush=True)
    # injections: the recovered amplitude as a function of f*s^2, and what a 3-sigma limit on the amplitude means
    inj = []
    for s_mas, f, th in ((40.0, 0.03, 30.0), (40.0, 0.10, 120.0), (60.0, 0.03, 75.0), (25.0, 0.10, 160.0), (80.0, 0.02, 10.0), (60.0, 0.01, 50.0)):
        Pi = G.Pipeline(W, G.inject(W, P, s_mas, th, f), **kw).run()
        r = harmonic(Pi, widths(Pi), yr, rng, n_null=300)
        expect = f / (1 + f) ** 2 * s_mas ** 2
        inj.append(dict(s_mas=s_mas, f=f, theta=th, fs2_mas2=expect, amp=r["amp"], pa_of_widest_deg=r["pa_of_widest_deg"], p=r["p"], amp_per_fs2=r["amp"] / expect))
        print("  injection", json.dumps(inj[-1]), flush=True)
    out["injection"] = inj
    k = float(np.median([i["amp_per_fs2"] for i in inj if i["fs2_mas2"] > 40]))            # width-scale amplitude per mas^2 of f s^2
    lim = real["null_99p7"] / k
    out["calibration_amp_per_fs2"] = k; out["fs2_limit_mas2_99p7"] = float(lim); out["fs2_observed_mas2"] = float(real["amp"] / k)
    seps = np.array([15, 20, 30, 40, 50, 60, 80.0])
    fl = np.clip(lim / seps ** 2, 0, 1)
    out["limit"] = dict(sep_mas=seps.tolist(), sep_au=(seps * 0.741).tolist(), flux_ratio=fl.tolist(), delta_G=(-2.5 * np.log10(fl)).tolist())
    print(f"calibration: width amplitude = {k:.3e} x f s^2[mas^2];  observed amplitude {real['amp']:.5f} (p = {real['p']:.4f}) = f s^2 of {real['amp'] / k:.1f} mas^2;  99.7 % null level -> f s^2 < {lim:.1f} mas^2")
    for s_, f_ in zip(seps, fl):
        print(f"   separation {s_:3.0f} mas ({s_ * 0.741:4.0f} au): flux ratio < {f_:.4f}  (delta G > {-2.5 * np.log10(f_):.1f} mag)")
    json.dump(out, open(f"{PROJ}/results/dr4_night2_gaia_width.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
