"""Where is the 0.452-d rotation signal? Noise-unbiased localisation.
The amplitude map of pixel_test.py (0.5*(p95-p5) of a folded median model) is positive even for pure noise, so its centroid is
pulled toward bright pixels. Here: build the rotation template from the summed light curve (folded median, per orbit), then
regress each pixel's detrended light curve on that template -> signed coefficient c_p (unbiased; noise averages to 0) with error.
Then fit c_p with a two-source model c = a_F * PSF_F + a_M * PSF_M using the scene PSF = Gaussian at the WCS positions
(sigma fitted on the out-of-transit mean image). Reports the fraction of the rotation signal attributed to each star and the
free-position centroid of c_p.
"""
import glob, json, warnings
import numpy as np
import lightkurve as lk
from scipy.ndimage import median_filter
from scipy.optimize import least_squares

warnings.filterwarnings("ignore")
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
CACHE = "C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache/mastDownload/TESS"
P, T0, D, Prot = 11.624551, 1475.80409, 0.102, 0.4518
ref = json.load(open(f"{PROJ}/results/pixel_317801371.json"))
res, maps = {}, {}
for fn in sorted(glob.glob(f"{CACHE}/*317801371*/*_tp.fits")):
    tpf = lk.read(fn, quality_bitmask="hard")
    sec = int(tpf.sector)
    t = tpf.time.value; F = tpf.flux.value.astype(float)
    ok = np.isfinite(t) & np.all(np.isfinite(F.reshape(len(t), -1)), axis=1)
    t, F = t[ok], F[ok]
    nt, ny, nx = F.shape
    phs = ((t - T0 + 0.5 * P) % P) - 0.5 * P
    keep = np.abs(phs) > 0.8 * D                                    # drop transits
    t, F = t[keep], F[keep]
    Fd = F - median_filter(F, size=(721, 1, 1), mode="nearest")      # remove slow trends (1 d), keep 0.45-d rotation
    tot = Fd.reshape(len(t), -1).sum(1)
    seg = np.r_[0, np.where(np.diff(t) > 0.5)[0] + 1, len(t)]
    tmpl = np.zeros(len(t))
    for a, b in zip(seg[:-1], seg[1:]):
        ph = ((t[a:b] / Prot) % 1.0 * 40).astype(int).clip(0, 39)
        med = np.array([np.median(tot[a:b][ph == k]) if np.any(ph == k) else 0 for k in range(40)])
        tmpl[a:b] = med[ph]
    tmpl -= tmpl.mean()
    X = Fd.reshape(len(t), -1); X = X - X.mean(0)
    c = (tmpl @ X) / (tmpl @ tmpl)                                    # signed coefficient per pixel (sums to ~1)
    r = X - np.outer(tmpl, c)
    ce = r.std(0) / np.sqrt(tmpl @ tmpl)
    C, CE = c.reshape(ny, nx), ce.reshape(ny, nx)
    fs, md = ref[str(sec)]["wcs"]["317801367"], ref[str(sec)]["wcs"]["317801371"]
    yy, xx = np.mgrid[0:ny, 0:nx]
    img = np.median(F, axis=0)

    def g(x0, y0, s):
        return np.exp(-0.5 * ((xx - x0) ** 2 + (yy - y0) ** 2) / s ** 2)

    # PSF width and WCS offset from the out-of-transit scene (two stars + background), as in prf_test.py
    def scene(p):
        dx, dy, s, aF, aM, bg = p
        return aF * g(fs[0] + dx, fs[1] + dy, s) + aM * g(md[0] + dx, md[1] + dy, s) + bg
    sc = least_squares(lambda p: (scene(p) - img).ravel() / np.sqrt(np.abs(img).ravel() + 100), [0, 0, 0.8, img.max(), img.max(), np.median(img)])
    dx, dy, s = sc.x[:3]
    # two-source fit of the rotation-coefficient map
    A = np.vstack([g(fs[0] + dx, fs[1] + dy, s).ravel(), g(md[0] + dx, md[1] + dy, s).ravel(), np.ones(ny * nx)]).T
    w = 1 / CE.ravel()
    coef, *_ = np.linalg.lstsq(A * w[:, None], C.ravel() * w, rcond=None)
    cov = np.linalg.inv((A * w[:, None]).T @ (A * w[:, None]))
    chi2_two = float(np.sum(((A @ coef - C.ravel()) * w) ** 2))
    # single-source alternatives
    out1 = {}
    for name, pos in (("F", fs), ("M", md)):
        A1 = np.vstack([g(pos[0] + dx, pos[1] + dy, s).ravel(), np.ones(ny * nx)]).T
        c1, *_ = np.linalg.lstsq(A1 * w[:, None], C.ravel() * w, rcond=None)
        out1[name] = float(np.sum(((A1 @ c1 - C.ravel()) * w) ** 2))
    # free-position single-source fit
    fr = least_squares(lambda p: ((p[2] * g(p[0], p[1], s) + p[3] - C) / CE).ravel(), [md[0] + dx, md[1] + dy, C.max(), 0])
    fx, fy = fr.x[0] - dx, fr.x[1] - dy
    fracM = coef[1] / (coef[0] + coef[1])
    res[sec] = dict(psf_sigma_pix=float(s), wcs_offset=[float(dx), float(dy)], amp_F=float(coef[0]), amp_M=float(coef[1]),
                    amp_err=[float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1]))], frac_rotation_from_M=float(fracM),
                    chi2_two=chi2_two, chi2_only_F=out1["F"], chi2_only_M=out1["M"], npix=int(ny * nx),
                    free_fit_minus_M_pix=float(np.hypot(fx - md[0], fy - md[1])), free_fit_minus_F_pix=float(np.hypot(fx - fs[0], fy - fs[1])),
                    sep_FM_pix=float(np.hypot(fs[0] - md[0], fs[1] - md[1])))
    print(f"S{sec}: PSF sigma {s:.2f} px; rotation amplitude F {coef[0]:.3f}+-{np.sqrt(cov[0,0]):.3f}, M {coef[1]:.3f}+-{np.sqrt(cov[1,1]):.3f}"
          f" -> fraction from M {fracM:.3f}; chi2 two/only-M/only-F {chi2_two:.0f}/{out1['M']:.0f}/{out1['F']:.0f} (npix {ny*nx}); "
          f"free-position fit: {np.hypot(fx-md[0], fy-md[1]):.3f} px from M, {np.hypot(fx-fs[0], fy-fs[1]):.3f} px from F (sep {np.hypot(fs[0]-md[0], fs[1]-md[1]):.3f})")
    maps[f"C_{sec}"] = C; maps[f"CE_{sec}"] = CE
json.dump(res, open(f"{PROJ}/results/rotation_locate_317801371.json", "w"), indent=1)
np.savez_compressed(f"{PROJ}/results/rotation_maps_317801371.npz", **maps)
