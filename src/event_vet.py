"""Pixel-level vetting of individual dip events seen in the F-star (TIC 317801367) light curve.

python event_vet.py  <sector:t_btjd:dur_h> [...]
For each event: F-star aperture dip, M-dwarf aperture dip, background change (expressed as the fake dip it would
cause in the F aperture), quality flags in the window, and where on the cutout the flux loss sits (difference image
peak + free-position PSF fit) relative to the F star / M dwarf.
FFI sectors (87, 98, 109, 110): TESScut 11x11.  2-min sectors (6, 33, 107, 108): the M-dwarf SPOC TPF.
"""
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import lightkurve as lk
from scipy.optimize import minimize

CACHE = r"C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache"
RAF, DECF = 89.1957802, -17.2489311
RAM, DECM = 89.19241, -17.25420
_tpf = {}


def get_tpf(sec):
    if sec not in _tpf:
        if sec in (6, 33, 107, 108):
            _tpf[sec] = lk.search_targetpixelfile("TIC 317801371", author="SPOC", exptime=120, sector=sec).download(
                quality_bitmask="none", download_dir=CACHE)
        else:
            _tpf[sec] = lk.search_tesscut("TIC 317801367", sector=sec).download(cutout_size=11, download_dir=CACHE,
                                                                                quality_bitmask="none")
    return _tpf[sec]


def gauss(xx, yy, x0, y0, s):
    return np.exp(-0.5 * ((xx - x0) ** 2 + (yy - y0) ** 2) / s ** 2)


print("per-event pixel vetting (quality==0 cadences only)")
for arg in sys.argv[1:]:
    sec, tc, dh = arg.split(":"); sec = int(sec); tc = float(tc); D = float(dh) / 24
    tpf = get_tpf(sec)
    t = tpf.time.value; F = tpf.flux.value.astype(float); q = np.asarray(tpf.quality)
    ok = np.isfinite(t) & np.all(np.isfinite(F.reshape(len(t), -1)), axis=1)
    win = np.abs(t - tc) < 3 * D
    flags = sorted(set(int(x) for x in q[win & (np.abs(t - tc) < 0.6 * D)] if x))
    ok &= (q == 0)  # only unflagged cadences, exactly as the search used
    t, F, q = t[ok], F[ok], q[ok]
    ny, nx = F.shape[1:]
    yy, xx = np.mgrid[0:ny, 0:nx]
    cf, rf = [float(np.atleast_1d(v)[0]) for v in tpf.wcs.world_to_pixel_values(RAF, DECF)]
    cm, rm = [float(np.atleast_1d(v)[0]) for v in tpf.wcs.world_to_pixel_values(RAM, DECM)]
    dF = np.hypot(xx - cf, yy - rf); dM = np.hypot(xx - cm, yy - rm)
    apF = (dF < 1.05) & (dF < dM); apM = (dM < 1.05) & (dM <= dF)
    bk = (dF > 3.5) & (dM > 3.5)
    bkg = np.median(F[:, bk], axis=1)
    Fs = F - bkg[:, None, None]
    inn = np.abs(t - tc) < 0.4 * D
    oot = (np.abs(t - tc) > 0.7 * D) & (np.abs(t - tc) < 3 * D)
    if inn.sum() < 2 or oot.sum() < 5:
        print(f"S{sec}:{tc:.3f} no data"); continue
    fF = Fs[:, apF].sum(1); fM = Fs[:, apM].sum(1)
    dipF = 1 - fF[inn].mean() / np.median(fF[oot])
    dipM = 1 - fM[inn].mean() / np.median(fM[oot])
    bfake = (bkg[inn].mean() - np.median(bkg[oot])) * apF.sum() / np.median(fF[oot])  # >0: bkg rose -> fake dip
    diff = Fs[oot].mean(0) - Fs[inn].mean(0)
    err = Fs[oot].std(0) * np.sqrt(1 / inn.sum() + 1 / oot.sum())
    snr = diff / np.where(err > 0, err, np.inf)
    near = (dF < 4) | (dM < 4)
    py, px = np.unravel_index(np.nanargmax(np.where(near, snr, -np.inf)), snr.shape)
    w = 1 / np.where(err > 0, err, np.inf) ** 2

    def chi(p):
        x0, y0 = p
        g = gauss(xx, yy, x0, y0, 0.75).ravel()
        A = np.stack([g, np.ones_like(g)], 1) * np.sqrt(w.ravel())[:, None]
        c, *_ = np.linalg.lstsq(A, diff.ravel() * np.sqrt(w.ravel()), rcond=None)
        return 1e30 if c[0] <= 0 else float(np.sum((diff.ravel() * np.sqrt(w.ravel()) - A @ c) ** 2))

    fb = min((minimize(chi, [cf + a, rf + b], method="Nelder-Mead") for a in (-1, 0, 1) for b in (-1, 0, 1)),
             key=lambda r: r.fun)
    fx, fy = fb.x
    # comparison stars: other bright pixels in the cutout (> 3 px from both stars); a real transit on the F star
    # leaves them untouched, a pointing / scattered-light systematic dims them too
    med = np.median(Fs, axis=0)
    comp = (dF > 3) & (dM > 3) & (med > np.percentile(med[(dF > 3) & (dM > 3)], 90))
    fC = Fs[:, comp].sum(1)
    dipC = 1 - fC[inn].mean() / np.median(fC[oot]) if comp.sum() else np.nan
    eC = np.std(fC[oot]) / np.median(fC[oot]) / np.sqrt(inn.sum()) if comp.sum() else np.nan
    eF = np.std(fF[oot]) / np.median(fF[oot]) / np.sqrt(inn.sum())
    # pointing: flux-weighted centroid of the 5x5 around the F star, in vs out
    box = (np.abs(xx - round(cf)) <= 2) & (np.abs(yy - round(rf)) <= 2)
    wgt = np.clip(Fs[:, box], 0, None)
    cx = (wgt * xx[box]).sum(1) / wgt.sum(1); cy = (wgt * yy[box]).sum(1) / wgt.sum(1)
    shift = np.hypot(cx[inn].mean() - np.median(cx[oot]), cy[inn].mean() - np.median(cy[oot]))
    sh_noise = np.hypot(np.std(cx[oot]), np.std(cy[oot])) / np.sqrt(inn.sum())
    verdict = []
    if dipF < 3 * eF:
        verdict.append("NOT SIGNIFICANT (<3 sig in quality-0 data)")
    if np.isfinite(dipC) and dipC > max(3 * eC, 0.3 * dipF):
        verdict.append("COMPARISON STARS DIP TOO -> systematic")
    if dipM > 0.5 * dipF and dipF > 0 and np.hypot(fx - cm, fy - rm) < np.hypot(fx - cf, fy - rf):
        verdict.append("ON M DWARF")
    if np.hypot(fx - cf, fy - rf) > 1.5 and np.hypot(fx - cm, fy - rm) > 1.5:
        verdict.append("OFF-TARGET")
    if not verdict:
        verdict.append("PASSES (on F star, comparison flat)")
    print(f"S{sec:<3d} t={tc:9.3f} {dh:>4s}h F {dipF*1e6:6.0f}±{eF*1e6:4.0f} | M {dipM*1e6:6.0f} | comp {dipC*1e6:6.0f}±{eC*1e6:4.0f} "
          f"| centroid shift {shift:.3f}±{sh_noise:.3f} px | PSF fit ->F {np.hypot(fx-cf, fy-rf):4.2f} ->M {np.hypot(fx-cm, fy-rm):4.2f} "
          f"| n_in {int(inn.sum())} flags-nearby {str(flags)[:12]} => {'; '.join(verdict)}")
