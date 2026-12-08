"""Two-aperture source test for a blended pair inside a SPOC 2-min TPF.

python two_aperture.py <tpf_TIC> <starA_TIC> <starB_TIC> <P> <T0> <T14_days>
For each sector: aperture A = pixels within 1.1 px of star A and nearer to A than to B; aperture B likewise.
Depth measured in each aperture (rotation filtered, flattened with transit mask). Expected ratio
depth_A / depth_B under each hypothesis is computed from a Gaussian-PSF flux model fitted to the median
out-of-transit image (two point sources at the WCS positions, common width, free amplitudes + background).
Writes results/twoap_<A>.json
"""
import json
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import lightkurve as lk
from astroquery.mast import Catalogs
from scipy.optimize import least_squares

sys.path.insert(0, r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/src")
import search  # noqa: E402

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
CACHE = r"C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache"
tt, A, B = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
P, T0, D = float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
cat = Catalogs.query_criteria(catalog="Tic", ID=[A, B])
pos = {int(r["ID"]): (float(r["ra"]), float(r["dec"])) for r in cat}


def fold(t):
    return ((t - T0 + 0.5 * P) % P) - 0.5 * P


def depth_of(t, f):
    f, _ = search.remove_rotation(t, f)
    mask = np.abs(fold(t)) < 1.0 * D
    fl = lk.LightCurve(time=t, flux=f).flatten(window_length=int(round(0.75 / (2 / 1440))) | 1, mask=mask).flux.value
    ph = fold(t)
    i = np.abs(ph) < 0.35 * D
    o = (np.abs(ph) > 0.6 * D) & (np.abs(ph) < 3 * D)
    d = np.nanmedian(fl[o]) - np.nanmean(fl[i])
    e = np.nanstd(fl[o]) / np.sqrt(i.sum())
    s_ = fold(t + 0.5 * P)  # secondary at phase 0.5
    i2 = np.abs(s_) < 0.35 * D
    o2 = (np.abs(s_) > 0.6 * D) & (np.abs(s_) < 3 * D)
    d2 = np.nanmedian(fl[o2]) - np.nanmean(fl[i2]); e2 = np.nanstd(fl[o2]) / np.sqrt(max(i2.sum(), 1))
    return float(d), float(e), float(d2), float(e2)


out = {}
for row in lk.search_targetpixelfile(f"TIC {tt}", mission="TESS", author="SPOC", exptime=120):
    tpf = row.download(download_dir=CACHE, quality_bitmask="hard")
    sec = int(tpf.sector)
    t = tpf.time.value; F = tpf.flux.value.astype(float)
    ok = np.isfinite(t) & np.all(np.isfinite(F.reshape(len(t), -1)), axis=1)
    t, F = t[ok], F[ok]
    ny, nx = F.shape[1:]
    yy, xx = np.mgrid[0:ny, 0:nx]
    xy = {}
    for k, (ra, de) in pos.items():
        c, r = tpf.wcs.world_to_pixel_values(ra, de)
        xy[k] = (float(np.atleast_1d(c)[0]), float(np.atleast_1d(r)[0]))
    # PSF model of the median out-of-transit image
    oot_img = np.median(F[np.abs(fold(t)) > 2 * D], axis=0)

    def model(p):
        sig, aA, aB, bg, dx, dy = p
        g = lambda x0, y0: np.exp(-0.5 * (((xx - x0 - dx) ** 2 + (yy - y0 - dy) ** 2) / sig ** 2)) / (2 * np.pi * sig ** 2)
        return aA * g(*xy[A]) + aB * g(*xy[B]) + bg

    near = (np.hypot(xx - xy[A][0], yy - xy[A][1]) < 3.5) | (np.hypot(xx - xy[B][0], yy - xy[B][1]) < 3.5)
    p0 = [0.8, oot_img.max() * 3, oot_img.max() * 3, np.median(oot_img), 0.0, 0.0]
    fit = least_squares(lambda p: (model(p) - oot_img)[near], p0,
                        bounds=([0.3, 0, 0, -np.inf, -1, -1], [3, np.inf, np.inf, np.inf, 1, 1]))
    sig, aA, aB, bg, dx, dy = fit.x
    g = lambda x0, y0: np.exp(-0.5 * (((xx - x0 - dx) ** 2 + (yy - y0 - dy) ** 2) / sig ** 2)) / (2 * np.pi * sig ** 2)
    imgA, imgB = aA * g(*xy[A]), aB * g(*xy[B])
    res = {}
    for name, me, other in (("apA", A, B), ("apB", B, A)):
        dme = np.hypot(xx - xy[me][0] - dx, yy - xy[me][1] - dy)
        dot = np.hypot(xx - xy[other][0] - dx, yy - xy[other][1] - dy)
        ap = (dme < 1.1) & (dme < dot)
        lc = F[:, ap].sum(1)
        lc = lc / np.nanmedian(lc)
        d, e, d2, e2 = depth_of(t, lc)
        fa = float(imgA[ap].sum() / (imgA[ap].sum() + imgB[ap].sum() + max(bg, 0) * ap.sum()))
        fb = float(imgB[ap].sum() / (imgA[ap].sum() + imgB[ap].sum() + max(bg, 0) * ap.sum()))
        res[name] = dict(npix=int(ap.sum()), depth_ppm=d * 1e6, err_ppm=e * 1e6, sec_ppm=d2 * 1e6, sec_err_ppm=e2 * 1e6,
                         fracA=fa, fracB=fb)
        if name == "apA":  # save the A-aperture light curve (rotation filtered + flattened) for transit fitting
            fr, _ = search.remove_rotation(t, lc)
            msk = np.abs(fold(t)) < 1.0 * D
            flA = lk.LightCurve(time=t, flux=fr).flatten(window_length=int(round(0.75 / (2 / 1440))) | 1, mask=msk).flux.value
            np.savez(f"{PROJ}/results/apA_{A}_s{sec}.npz", t=t, f=flA, fracA=fa,
                     ap_pixels=np.array([[int(tpf.column + c), int(tpf.row + r)] for r, c in zip(*np.where(ap))]))
    rA, rB = res["apA"], res["apB"]
    obs = rA["depth_ppm"] / rB["depth_ppm"]
    obs_err = obs * np.hypot(rA["err_ppm"] / rA["depth_ppm"], rB["err_ppm"] / rB["depth_ppm"])
    out[sec] = dict(psf_sigma_pix=float(sig), fluxratio_B_over_A=float(aB / aA), dxdy=[float(dx), float(dy)], **res,
                    ratio_obs=float(obs), ratio_obs_err=float(obs_err),
                    ratio_if_A=rA["fracA"] / rB["fracA"], ratio_if_B=rA["fracB"] / rB["fracB"],
                    implied_depth_on_A_ppm=rA["depth_ppm"] / rA["fracA"], implied_depth_on_B_ppm=rB["depth_ppm"] / rB["fracB"])
    o = out[sec]
    print(f"S{sec}: psf sig {sig:.2f}px  F_B/F_A {aB/aA:.2f}  apA {rA['npix']}px depth {rA['depth_ppm']:.0f}+-{rA['err_ppm']:.0f} "
          f"(fA {rA['fracA']:.2f})  apB {rB['npix']}px depth {rB['depth_ppm']:.0f}+-{rB['err_ppm']:.0f} (fA {rB['fracA']:.2f})  "
          f"ratio obs {o['ratio_obs']:.2f}+-{o['ratio_obs_err']:.2f}  expected if A-hosted {o['ratio_if_A']:.2f}, if B-hosted {o['ratio_if_B']:.2f}  "
          f"-> depth on A {o['implied_depth_on_A_ppm']:.0f} ppm; secondary apA {rA['sec_ppm']:.0f}+-{rA['sec_err_ppm']:.0f}", flush=True)
json.dump(out, open(f"{PROJ}/results/twoap_{A}.json", "w"), indent=1)
