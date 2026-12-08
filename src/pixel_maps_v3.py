"""Re-derive the per-pixel rotation-amplitude and transit-SNR maps of pixel_test.py from the cached SPOC TPFs
(identical algorithm and arguments: P 11.624551, T0 1475.80409, D 0.102, Prot 0.4518) and save them for the v3 figure.
Positions of the two stars come from results/pixel_317801371.json (TIC coordinates through each TPF's WCS).
Check: the recomputed centroids must reproduce results/pixel_317801371.json.
Output: results/pixel_maps_317801371.npz
"""
import glob, json, warnings
import numpy as np
import lightkurve as lk
from scipy.ndimage import median_filter

warnings.filterwarnings("ignore")
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
CACHE = "C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache/mastDownload/TESS"
P, T0, D, Prot = 11.624551, 1475.80409, 0.102, 0.4518
ref = json.load(open(f"{PROJ}/results/pixel_317801371.json"))
out = {}
for fn in sorted(glob.glob(f"{CACHE}/*317801371*/*_tp.fits")):
    tpf = lk.read(fn, quality_bitmask="hard")
    sec = int(tpf.sector)
    t = tpf.time.value; F = tpf.flux.value.astype(float)
    ok = np.isfinite(t) & np.all(np.isfinite(F.reshape(len(t), -1)), axis=1)
    t, F = t[ok], F[ok]
    nt, ny, nx = F.shape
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
    resid = resid - median_filter(resid, size=(361, 1, 1), mode="nearest")
    phs = ((t - T0 + 0.5 * P) % P) - 0.5 * P
    intr = np.abs(phs) < 0.4 * D
    oot = (np.abs(phs) > 0.8 * D) & (np.abs(phs) < 2.5 * D)
    T = resid[oot].mean(0) - resid[intr].mean(0)
    Terr = resid[oot].std(0) * np.sqrt(1 / intr.sum() + 1 / oot.sum())
    yy, xx = np.mgrid[0:ny, 0:nx]

    def centroid(img):
        w = np.clip(img, 0, None)
        py, px = np.unravel_index(np.nanargmax(w), w.shape)
        box = (np.abs(yy - py) <= 2) & (np.abs(xx - px) <= 2)
        w = np.where(box, w, 0)
        return float(np.sum(w * xx) / np.sum(w)), float(np.sum(w * yy) / np.sum(w))

    cR, cT = centroid(R), centroid(T)
    r0 = ref[str(sec)]
    dR = np.hypot(cR[0] - r0["centroid_rotation"][0], cR[1] - r0["centroid_rotation"][1])
    dT = np.hypot(cT[0] - r0["centroid_transit"][0], cT[1] - r0["centroid_transit"][1])
    fs, md = r0["wcs"]["317801367"], r0["wcs"]["317801371"]
    print(f"S{sec}: n_in {intr.sum()} (ref {r0['n_in']}); centroid shifts vs stored: rot {dR:.4f} px, transit {dT:.4f} px; "
          f"transit centroid - F star {np.hypot(cT[0]-fs[0], cT[1]-fs[1]):.3f} px, - M dwarf {np.hypot(cT[0]-md[0], cT[1]-md[1]):.3f} px; "
          f"rot centroid - M dwarf {np.hypot(cR[0]-md[0], cR[1]-md[1]):.3f} px; peak SNR {np.nanmax(T/Terr):.1f}")
    out[f"R_{sec}"] = R; out[f"S_{sec}"] = T / Terr
    out[f"pos_{sec}"] = np.array([fs, md, cR, cT])
np.savez_compressed(f"{PROJ}/results/pixel_maps_317801371.npz", **out)
print("saved", sorted(out))
