"""TESS PRF in place of the Gaussian PSF in the dilution model of src/two_aperture.py.

python -I -B src/final/prf_dilution.py

For each 2-min sector of the red dwarf's TPF (S6, 33, 107, 108) the median out-of-transit image is fitted, as in
two_aperture.py, with point sources, a flat background and a common offset (dx, dy), on the pixels within 3.5 px of
either star; the share of the F star in the saved aperture of results/apA_317801367_s<sec>.npz is then recomputed.
Variants:
  gauss       the original model (free common width), to check that this script reproduces the stored fracA
  prf         the SPOC PRF (start_s0004 models, bilinear between the 5x5 CCD grid points) in place of the Gaussian
  prf_pm      prf, with the TIC positions moved by proper motion to the mid-time of the sector
  prf_scene   prf_pm plus every other TIC star within 3 px of the stamp, fluxes fixed relative to the F star by Tmag
  prf_blur    prf_scene with the PRF convolved with a Gaussian (pointing jitter), width chosen by least squares
  prf_flip    prf with the PRF image rotated by 180 degrees (orientation check); prf_scene_flip likewise
  gauss_scene prf_scene with a Gaussian of the best width (0.5-1.2 px grid) in place of the PRF
Writes results/final_prf_dilution.json; the TIC query is cached in results/final_prf_tic.csv.
"""
import glob
import json
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import lightkurve as lk
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares

PROJ = "C:/Users/tugsat/Documents/Claude/projects/exoplanet-hunt"
CACHE = "C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache"
PRFDIR = f"{PROJ}/data/tess_prf/start_s0004"
A, B = 317801367, 317801371
P, T0, D = 11.624551, 1475.80409, 0.149  # arguments of the run that wrote results/apA_*.npz (REPORT.md line 163)
SECTORS = (6, 33, 107, 108)
GRID_R = np.array([1, 513, 1025, 1536, 2048])
GRID_C = np.array([45, 557, 1069, 1580, 2092])
OFF = (np.arange(117) - 58) / 9.0  # sample offsets of the PRF images from the star, in pixels
BLURS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)

# ---- TIC stars around the target (cached) -------------------------------------------------------------------------
TICF = f"{PROJ}/results/final_prf_tic.csv"
try:
    tic = Table.read(TICF, format="ascii.csv")
except FileNotFoundError:
    from astroquery.mast import Catalogs
    q = Catalogs.query_region("89.195780 -17.248931", radius=0.06, catalog="Tic")
    tic = q["ID", "ra", "dec", "pmRA", "pmDEC", "Tmag", "disposition"]
    tic.write(TICF, format="ascii.csv", overwrite=True)
tic = tic[[str(d).strip().upper() not in ("ARTIFACT", "DUPLICATE") for d in tic["disposition"]]]
ID = np.array([int(i) for i in tic["ID"]])
RA, DE, TM = np.array(tic["ra"], float), np.array(tic["dec"], float), np.array(tic["Tmag"], float)
PMRA = np.nan_to_num(np.array(tic["pmRA"], float)); PMDE = np.nan_to_num(np.array(tic["pmDEC"], float))
iA, iB = int(np.where(ID == A)[0][0]), int(np.where(ID == B)[0][0])


def radec_at(year):
    """TIC positions (epoch 2000.0) moved by proper motion (mas/yr; pmRA includes cos dec) to `year`."""
    dt = year - 2000.0
    return RA + PMRA * dt / 3.6e6 / np.cos(np.radians(DE)), DE + PMDE * dt / 3.6e6


# ---- PRF ------------------------------------------------------------------------------------------------------------
def prf_image(cam, ccd, col, row):
    """Supersampled PRF at CCD position (col, row), bilinear between the four bracketing grid points; unit total flux."""
    imgs = {}
    for f in glob.glob(f"{PRFDIR}/cam{cam}_ccd{ccd}/*.fits"):
        h = fits.getheader(f)
        imgs[(int(round(h["CCD_RREF"])), int(round(h["CCD_CREF"])))] = fits.getdata(f).astype(float)
    i = int(np.clip(np.searchsorted(GRID_R, row) - 1, 0, 3))
    j = int(np.clip(np.searchsorted(GRID_C, col) - 1, 0, 3))
    r0, r1, c0, c1 = GRID_R[i], GRID_R[i + 1], GRID_C[j], GRID_C[j + 1]
    wr, wc = (row - r0) / (r1 - r0), (col - c0) / (c1 - c0)
    ss = ((1 - wr) * (1 - wc) * imgs[(r0, c0)] + (1 - wr) * wc * imgs[(r0, c1)]
          + wr * (1 - wc) * imgs[(r1, c0)] + wr * wc * imgs[(r1, c1)])
    return ss / (ss.sum() / 81.0), dict(rows=[int(r0), int(r1)], cols=[int(c0), int(c1)], wr=float(wr), wc=float(wc))


class PRF:
    """Pixel response at pixel centres for a star at (y0, x0); the image is already pixel-integrated, so it is sampled."""

    def __init__(self, ss, blur=0.0, flip=False):
        if flip:
            ss = ss[::-1, ::-1]
        if blur > 0:
            ss = gaussian_filter(ss, blur * 9.0, mode="constant")
            ss = ss / (ss.sum() / 81.0)
        self.sp = RectBivariateSpline(OFF, OFF, ss, kx=3, ky=3)

    def __call__(self, yy, xx, y0, x0):
        dy, dx = (yy - y0).ravel(), (xx - x0).ravel()
        v = self.sp.ev(dy, dx)
        v[(np.abs(dy) > 6.4) | (np.abs(dx) > 6.4)] = 0.0
        return np.clip(v, 0.0, None).reshape(yy.shape)


def gauss(yy, xx, y0, x0, s):
    return np.exp(-0.5 * ((xx - x0) ** 2 + (yy - y0) ** 2) / s ** 2) / (2 * np.pi * s ** 2)


def fold(t):
    return ((t - T0 + 0.5 * P) % P) - 0.5 * P


# ---- fits per sector ------------------------------------------------------------------------------------------------
out = {"note": __doc__.strip().splitlines()[0], "sectors": {}}
for sec in SECTORS:
    path = glob.glob(f"{CACHE}/mastDownload/TESS/*-s{sec:04d}-0000000{B}-*-s/*_tp.fits")[0]
    tpf = lk.read(path, quality_bitmask="hard")
    cam, ccd = int(tpf.camera), int(tpf.ccd)
    t = tpf.time.value
    F = tpf.flux.value.astype(float)
    ok = np.isfinite(t) & np.all(np.isfinite(F.reshape(len(t), -1)), axis=1)
    t, F = t[ok], F[ok]
    ny, nx = F.shape[1:]
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    oot = np.median(F[np.abs(fold(t)) > 2 * D], axis=0)
    year = Time(np.median(t) + 2457000.0, format="jd").decimalyear

    z = np.load(f"{PROJ}/results/apA_{A}_s{sec}.npz")
    ap = np.zeros((ny, nx), bool)
    for c, r in z["ap_pixels"]:
        ap[int(r) - tpf.row, int(c) - tpf.column] = True
    fa_stored = float(z["fracA"])

    def stamp_xy(ra, de):
        c, r = tpf.wcs.world_to_pixel_values(ra, de)
        return np.atleast_1d(c).astype(float), np.atleast_1d(r).astype(float)

    x0, y0 = stamp_xy(RA, DE)                     # epoch 2000 (as in two_aperture.py)
    xp, yp = stamp_xy(*radec_at(year))           # moved by proper motion
    near = (np.hypot(xx - x0[iA], yy - y0[iA]) < 3.5) | (np.hypot(xx - x0[iB], yy - y0[iB]) < 3.5)
    res = {}

    # gauss: replication of two_aperture.py
    def m_gauss(p):
        s, aA, aB, bg, dx, dy = p
        return aA * gauss(yy, xx, y0[iA] + dy, x0[iA] + dx, s) + aB * gauss(yy, xx, y0[iB] + dy, x0[iB] + dx, s) + bg

    fit = least_squares(lambda p: (m_gauss(p) - oot)[near], [0.8, oot.max() * 3, oot.max() * 3, np.median(oot), 0, 0],
                        bounds=([0.3, 0, 0, -np.inf, -1, -1], [3, np.inf, np.inf, np.inf, 1, 1]))
    s, aA, aB, bg, dx, dy = fit.x
    iA_img = aA * gauss(yy, xx, y0[iA] + dy, x0[iA] + dx, s)
    iB_img = aB * gauss(yy, xx, y0[iB] + dy, x0[iB] + dx, s)
    res["gauss"] = dict(fA=float(iA_img[ap].sum() / (iA_img[ap].sum() + iB_img[ap].sum() + max(bg, 0) * ap.sum())),
                        ratio_B_A=float(aB / aA), sigma=float(s), dxdy=[float(dx), float(dy)], bg=float(bg),
                        ssr=float(np.sum(fit.fun ** 2)))

    ss, grid = prf_image(cam, ccd, tpf.column + x0[iA], tpf.row + y0[iA])
    flux_rel = 10 ** (-0.4 * (TM - TM[iA]))
    others = [k for k in range(len(ID)) if k not in (iA, iB) and np.isfinite(TM[k])
              and -3 <= xp[k] <= nx + 2 and -3 <= yp[k] <= ny + 2]

    def fit_prf(prf, xs, ys, scene):
        def parts(p):
            aA, aB, bg, dx, dy = p
            a_img = aA * prf(yy, xx, ys[iA] + dy, xs[iA] + dx)
            b_img = aB * prf(yy, xx, ys[iB] + dy, xs[iB] + dx)
            o_img = np.zeros_like(oot)
            if scene:
                for k in others:
                    o_img += aA * flux_rel[k] * prf(yy, xx, ys[k] + dy, xs[k] + dx)
            return a_img, b_img, o_img, bg

        def model(p):
            a_img, b_img, o_img, bg = parts(p)
            return a_img + b_img + o_img + bg

        best = None
        for d0 in ((0, 0), (0.3, 0.3), (-0.3, 0.3), (0.3, -0.3), (-0.3, -0.3)):
            f_ = least_squares(lambda p: (model(p) - oot)[near], [oot.max() * 2, oot.max(), np.median(oot), *d0],
                               bounds=([0, 0, -np.inf, -1, -1], [np.inf, np.inf, np.inf, 1, 1]))
            if best is None or f_.cost < best.cost:
                best = f_
        a_img, b_img, o_img, bg = parts(best.x)
        den = a_img[ap].sum() + b_img[ap].sum() + o_img[ap].sum() + max(bg, 0) * ap.sum()
        return dict(fA=float(a_img[ap].sum() / den), ratio_B_A=float(best.x[1] / best.x[0]),
                    dxdy=[float(best.x[3]), float(best.x[4])], bg=float(best.x[2]),
                    others_share=float(o_img[ap].sum() / den), ssr=float(np.sum(best.fun ** 2)))

    res["prf"] = fit_prf(PRF(ss), x0, y0, False)
    res["prf_flip"] = fit_prf(PRF(ss, flip=True), x0, y0, False)
    res["prf_pm"] = fit_prf(PRF(ss), xp, yp, False)
    res["prf_scene"] = fit_prf(PRF(ss), xp, yp, True)
    res["prf_scene_flip"] = fit_prf(PRF(ss, flip=True), xp, yp, True)
    # the same scene with a Gaussian PSF (width chosen by least squares): separates the PSF shape from the neighbours
    g_fits = {sg: fit_prf(lambda y_, x_, yc, xc, s_=sg: gauss(y_, x_, yc, xc, s_), xp, yp, True)
              for sg in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2)}
    sg_best = min(g_fits, key=lambda sg: g_fits[sg]["ssr"])
    res["gauss_scene"] = dict(sigma=sg_best, **g_fits[sg_best])
    blur_fits = {bl: fit_prf(PRF(ss, blur=bl), xp, yp, True) for bl in BLURS}
    bl_best = min(blur_fits, key=lambda bl: blur_fits[bl]["ssr"])
    res["prf_blur"] = dict(blur_px=bl_best, **blur_fits[bl_best])
    res["prf_blur_scan"] = {str(bl): dict(fA=v["fA"], ssr=v["ssr"]) for bl, v in blur_fits.items()}

    norm = float(PRF(ss)(*np.mgrid[-8:9, -8:9].astype(float), 0.0, 0.0).sum())
    out["sectors"][str(sec)] = dict(camera=cam, ccd=ccd, year=float(year), stamp=[int(ny), int(nx)],
                                    ap_npix=int(ap.sum()), near_npix=int(near.sum()), fA_stored=fa_stored,
                                    prf_grid=grid, prf_sum_check=norm, n_other_stars=len(others),
                                    other_stars=[[int(ID[k]), float(TM[k]), float(xp[k]), float(yp[k])] for k in others],
                                    tmag_ratio_B_A=float(flux_rel[iB]),
                                    pm_shift_px_A=[float(xp[iA] - x0[iA]), float(yp[iA] - y0[iA])],
                                    pm_shift_px_B=[float(xp[iB] - x0[iB]), float(yp[iB] - y0[iB])], **res)
    r = out["sectors"][str(sec)]
    print(f"S{sec} cam{cam} ccd{ccd} ap {ap.sum()}px  stored fA {fa_stored:.4f}  PRF sum {norm:.4f}  "
          f"Tmag ratio B/A {flux_rel[iB]:.2f}  others {len(others)}", flush=True)
    for v in ("gauss", "prf", "prf_flip", "prf_pm", "prf_scene", "prf_scene_flip", "gauss_scene", "prf_blur"):
        q = r[v]
        extra = f" blur {q['blur_px']:.1f}" if v == "prf_blur" else (f" sigma {q['sigma']:.1f}" if v == "gauss_scene" else "")
        print(f"   {v:10s} fA {q['fA']:.4f}  B/A {q['ratio_B_A']:.2f}  dxdy ({q['dxdy'][0]:+.2f},{q['dxdy'][1]:+.2f})  "
              f"ssr {q['ssr']:.4g}{extra}", flush=True)

json.dump(out, open(f"{PROJ}/results/final_prf_dilution.json", "w"), indent=1)
