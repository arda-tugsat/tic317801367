"""Pixel-level source localisation using the target's own rotation as an astrometric reference.

For each SPOC 2-min TPF of the star:
  rotation image  R_p = semi-amplitude (e-/s) of the pixel light curve folded at P_rot   -> where the SPOTTED star is
  transit image   T_p = out-of-transit minus in-transit flux (e-/s) after removing the folded rotation model
                        and a 0.5-d running median, per pixel                              -> where the ECLIPSE is
Compares flux-weighted centroids of R and T (pixels), their offset to target / neighbour WCS positions, and the
pixel-wise correlation of T with R. If the eclipse is on the spotted target, T ~ c * R (same PSF footprint).

python pixel_test.py <TIC> <P> <T0> <dur_d> <P_rot> [<neighbour_TIC>]
"""
import json
import sys
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import lightkurve as lk
from astroquery.mast import Catalogs
from scipy.ndimage import median_filter

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
CACHE = r"C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache"
tic, P, T0, D, Prot = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
nbr = int(sys.argv[6]) if len(sys.argv) > 6 else None
cat = Catalogs.query_criteria(catalog="Tic", ID=[tic] + ([nbr] if nbr else []))
pos = {int(r["ID"]): (float(r["ra"]), float(r["dec"])) for r in cat}

tsr = lk.search_targetpixelfile(f"TIC {tic}", mission="TESS", author="SPOC", exptime=120)
out = {}
figs = []
for i in range(len(tsr)):
    tpf = tsr[i].download(quality_bitmask="hard", download_dir=CACHE)
    sec = int(tpf.sector)
    t = tpf.time.value; F = tpf.flux.value.astype(float)
    ok = np.isfinite(t) & np.all(np.isfinite(F.reshape(len(t), -1)), axis=1)
    t, F = t[ok], F[ok]
    nt, ny, nx = F.shape
    # rotation model per pixel: phase-fold at P_rot, 50-bin median, per orbit segment
    seg = np.r_[0, np.where(np.diff(t) > 0.5)[0] + 1, nt]
    rot_model = np.zeros_like(F)
    for a, b in zip(seg[:-1], seg[1:]):
        ph = ((t[a:b] / Prot) % 1.0 * 50).astype(int).clip(0, 49)
        for k in range(50):
            m = ph == k
            if m.any():
                rot_model[a:b][m] = np.median(F[a:b][m], axis=0)
    R = 0.5 * (np.percentile(rot_model, 95, axis=0) - np.percentile(rot_model, 5, axis=0))
    resid = F - rot_model
    # slow trend per pixel: running median over ~0.5 d (360 cadences) on the residual
    trend = median_filter(resid, size=(361, 1, 1), mode="nearest")
    resid = resid - trend
    phs = ((t - T0 + 0.5 * P) % P) - 0.5 * P
    intr = np.abs(phs) < 0.4 * D
    oot = (np.abs(phs) > 0.8 * D) & (np.abs(phs) < 2.5 * D)
    if intr.sum() < 10:
        continue
    T = resid[oot].mean(0) - resid[intr].mean(0)
    Terr = resid[oot].std(0) * np.sqrt(1 / intr.sum() + 1 / oot.sum())
    yy, xx = np.mgrid[0:ny, 0:nx]

    def centroid(img):
        w = np.clip(img, 0, None)
        # restrict to the 5x5 box around the image maximum to avoid far noise
        py, px = np.unravel_index(np.nanargmax(w), w.shape)
        box = (np.abs(yy - py) <= 2) & (np.abs(xx - px) <= 2)
        w = np.where(box, w, 0)
        return float(np.sum(w * xx) / np.sum(w)), float(np.sum(w * yy) / np.sum(w))

    cR, cT = centroid(R), centroid(T)
    tp = {}
    for k, (ra, dec) in pos.items():
        c, r = tpf.wcs.world_to_pixel_values(ra, dec)
        tp[k] = (float(np.atleast_1d(c)[0]), float(np.atleast_1d(r)[0]))
    core = R > 0.2 * np.nanmax(R)
    corr = float(np.corrcoef(R[core], T[core])[0, 1]) if core.sum() > 3 else None
    # linear fit T = c * R over core pixels and chi2 of residual
    c_fit = float(np.sum(T[core] * R[core]) / np.sum(R[core] ** 2))
    chi2 = float(np.sum(((T[core] - c_fit * R[core]) / Terr[core]) ** 2) / max(core.sum() - 1, 1))
    out[sec] = dict(centroid_rotation=cR, centroid_transit=cT,
                    offset_transit_minus_rotation_pix=float(np.hypot(cT[0] - cR[0], cT[1] - cR[1])),
                    wcs=tp, transit_peak_snr=float(np.nanmax(T / Terr)), corr_T_vs_R=corr,
                    T_eq_cR_redchi2=chi2, n_in=int(intr.sum()))
    figs.append((sec, R, T / Terr, tp, cR, cT))

json.dump(out, open(f"{PROJ}/results/pixel_{tic}.json", "w"), indent=1)
print(json.dumps(out, indent=1))
fig, axs = plt.subplots(2, len(figs), figsize=(4.2 * len(figs), 8), squeeze=False)
for j, (sec, R, TS, tp, cR, cT) in enumerate(figs):
    for row, (img, lab) in enumerate(((R, "rotation amplitude (target)"), (TS, "transit SNR (out-in)"))):
        a = axs[row, j]; im = a.imshow(img, origin="lower", cmap="viridis"); plt.colorbar(im, ax=a)
        for k, (c, r) in tp.items():
            a.plot(c, r, "x" if k == tic else "+", color="r" if k == tic else "orange", ms=12, mew=2)
        a.plot(*cR, "o", mfc="none", mec="w", ms=10); a.plot(*cT, "s", mfc="none", mec="m", ms=10)
        a.set_title(f"S{sec} {lab}")
fig.suptitle(f"TIC {tic}: red x = target, orange + = neighbour, white o = rotation centroid, magenta [] = transit centroid")
fig.tight_layout(); fig.savefig(f"{PROJ}/figures/pixel_{tic}.png", dpi=100)
