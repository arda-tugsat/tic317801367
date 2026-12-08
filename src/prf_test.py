"""Which star is eclipsing? PSF-model test of the transit difference image, star by star.

python prf_test.py <TPF_TIC> <P> <T0> <dur_d> <P_rot_or_0> <host_TIC> [radius_arcsec=120]

Per SPOC 2-min sector of <TPF_TIC>:
 1 difference image T = <out> - <in> (per pixel, after removing the folded rotation model + 0.5-d running median),
   with per-pixel errors from the out-of-transit scatter
 2 calibrate a Gaussian PSF (sigma) + global WCS offset (dx, dy) on the median out-of-transit image, modelling every
   TIC star within the stamp (fluxes free, non-negative)
 3 for each candidate star k: T = a_k * PSF(x - x_k) + c   (linear LSQ) -> chi2_k ; a_k < 0 is unphysical
 4 free-position single-source fit (x0, y0, a, c) -> best location + Delta-chi2 of every star's position from it
Sums chi2_k over sectors: Delta-chi2 (k vs host) quantifies how strongly each neighbour is excluded as the source.
"""
import json
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import lightkurve as lk
from astroquery.mast import Catalogs
from scipy.ndimage import median_filter
from scipy.optimize import minimize, nnls

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
CACHE = r"C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache"
tic, P, T0, D, Prot = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
host = int(sys.argv[6])
rad = float(sys.argv[7]) if len(sys.argv) > 7 else 120.0

cat = Catalogs.query_object(f"TIC {tic}", radius=rad / 3600, catalog="TIC")
cat = cat[np.isfinite(cat["Tmag"]) & (cat["Tmag"] < 18)]
stars = [(int(r["ID"]), float(r["ra"]), float(r["dec"]), float(r["Tmag"])) for r in cat]
print(f"{len(stars)} TIC stars (Tmag<18) within {rad}\"")

tsr = lk.search_targetpixelfile(f"TIC {tic}", mission="TESS", author="SPOC", exptime=120)
res = {"tic": tic, "host": host, "sectors": {}}
chi_tot = {}


def gauss(xx, yy, x0, y0, s):
    return np.exp(-0.5 * ((xx - x0) ** 2 + (yy - y0) ** 2) / s ** 2) / (2 * np.pi * s ** 2)


for i in range(len(tsr)):
    tpf = tsr[i].download(quality_bitmask="hard", download_dir=CACHE)
    sec = int(tpf.sector)
    t = tpf.time.value; F = tpf.flux.value.astype(float)
    ok = np.isfinite(t) & np.all(np.isfinite(F.reshape(len(t), -1)), axis=1)
    t, F = t[ok], F[ok]
    nt, ny, nx = F.shape
    if Prot > 0:
        seg = np.r_[0, np.where(np.diff(t) > 0.5)[0] + 1, nt]
        rot = np.zeros_like(F)
        for a, b in zip(seg[:-1], seg[1:]):
            ph = ((t[a:b] / Prot) % 1.0 * 50).astype(int).clip(0, 49)
            for k in range(50):
                m = ph == k
                if m.any():
                    rot[a:b][m] = np.median(F[a:b][m], axis=0)
        resid = F - rot
    else:
        resid = F.copy()
    resid = resid - median_filter(resid, size=(361, 1, 1), mode="nearest")
    phs = ((t - T0 + 0.5 * P) % P) - 0.5 * P
    intr = np.abs(phs) < 0.4 * D
    oot = (np.abs(phs) > 0.8 * D) & (np.abs(phs) < 2.5 * D)
    if intr.sum() < 10:
        continue
    T = resid[oot].mean(0) - resid[intr].mean(0)
    Terr = resid[oot].std(0) * np.sqrt(1 / intr.sum() + 1 / oot.sum())
    M = np.median(F[~intr], axis=0)
    yy, xx = np.mgrid[0:ny, 0:nx]
    pix = []
    for sid, ra, dec, tm in stars:
        c, r = tpf.wcs.world_to_pixel_values(ra, dec)
        c, r = float(np.atleast_1d(c)[0]), float(np.atleast_1d(r)[0])
        if -2 <= c <= nx + 1 and -2 <= r <= ny + 1:
            pix.append((sid, c, r, tm))

    # --- PSF + WCS-offset calibration on the out-of-transit scene
    def scene_chi(p, ret=False):
        dx, dy, s = p
        if not (0.3 < s < 2.5):
            return 1e30
        A = np.stack([gauss(xx, yy, c + dx, r + dy, s).ravel() for _, c, r, _ in pix] + [np.ones(nx * ny)], 1)
        f, rn = nnls(A, M.ravel())
        return (f, A) if ret else rn ** 2

    best = min((minimize(scene_chi, [dx0, dy0, 0.8], method="Nelder-Mead",
                         options=dict(xatol=1e-3, fatol=1e-3, maxiter=600)) for dx0 in (-0.5, 0, 0.5) for dy0 in (-0.5, 0, 0.5)),
               key=lambda r: r.fun)
    dx, dy, s = best.x
    f, _ = scene_chi(best.x, ret=True)

    # --- per-star source hypothesis on the difference image
    w = 1 / Terr.ravel() ** 2
    Tv = T.ravel()
    per = {}
    for (sid, c, r, tm), fs in zip(pix, f[:-1]):
        g = gauss(xx, yy, c + dx, r + dy, s).ravel()
        A = np.stack([g, np.ones_like(g)], 1)
        Aw = A * np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(Aw, Tv * np.sqrt(w), rcond=None)
        chi = float(np.sum(w * (Tv - A @ coef) ** 2))
        if coef[0] < 0:
            chi = float(np.sum(w * (Tv - np.mean(Tv)) ** 2))  # unphysical brightening -> no source
        # implied fractional eclipse depth on that star = a_k / (scene flux of star k)
        per[sid] = dict(chi2=chi, amp=float(coef[0]), scene_flux=float(fs),
                        implied_depth=float(coef[0] / fs) if fs > 0 else None, xy=(c + dx, r + dy), Tmag=tm)
        chi_tot[sid] = chi_tot.get(sid, 0.0) + chi

    # --- free-position source fit
    def free_chi(p):
        x0, y0 = p
        g = gauss(xx, yy, x0, y0, s).ravel()
        A = np.stack([g, np.ones_like(g)], 1) * np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(A, Tv * np.sqrt(w), rcond=None)
        if coef[0] <= 0:
            return 1e30
        return float(np.sum((Tv * np.sqrt(w) - A @ coef) ** 2))

    hx, hy = next(((c + dx, r + dy) for sid, c, r, _ in pix if sid == host), (nx / 2, ny / 2))
    fb = min((minimize(free_chi, [hx + ox, hy + oy], method="Nelder-Mead") for ox in (-1, 0, 1) for oy in (-1, 0, 1)),
             key=lambda r: r.fun)
    # 1-sigma radius from the chi2 surface (Delta chi2 = 2.30 for 2 params) along 16 directions
    rads = []
    for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        lo, hi = 0.0, 3.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if free_chi([fb.x[0] + mid * np.cos(ang), fb.x[1] + mid * np.sin(ang)]) - fb.fun < 2.30:
                lo = mid
            else:
                hi = mid
        rads.append(lo)
    dof = nx * ny - 4
    res["sectors"][sec] = dict(psf_sigma=float(s), wcs_offset=(float(dx), float(dy)), n_in=int(intr.sum()),
                               free_fit_xy=(float(fb.x[0]), float(fb.x[1])), free_chi2=float(fb.fun),
                               free_redchi2=float(fb.fun / dof), err_radius_pix_1sig=float(np.median(rads)),
                               per_star=per)
    print(f"\nS{sec}: PSF sigma {s:.2f} px, WCS offset ({dx:+.2f},{dy:+.2f}) px, free-fit chi2_red {fb.fun / dof:.2f}, "
          f"source 1-sigma radius {np.median(rads):.2f} px")
    for sid, v in sorted(per.items(), key=lambda kv: kv[1]["chi2"])[:6]:
        dist = np.hypot(v["xy"][0] - fb.x[0], v["xy"][1] - fb.x[1])
        print(f"   TIC {sid:>10} T={v['Tmag']:5.2f}  d(free)={dist:4.2f}px  chi2={v['chi2']:9.1f}  "
              f"dchi2_vs_free={v['chi2'] - fb.fun:8.1f}  implied depth on star={v['implied_depth'] if v['implied_depth'] is None else round(v['implied_depth'], 4)}")

print("\n=== summed over sectors: Delta-chi2 relative to host", host)
h = chi_tot.get(host)
rows = sorted(chi_tot.items(), key=lambda kv: kv[1])
for sid, c in rows[:8]:
    print(f"   TIC {sid:>10}: chi2={c:10.1f}   chi2 - chi2(host) = {c - h:9.1f}")
res["chi2_total"] = chi_tot
json.dump(res, open(f"{PROJ}/results/prf_{host}.json", "w"), indent=1, default=float)
