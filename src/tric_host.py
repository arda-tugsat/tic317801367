"""TRICERATOPS for a host star that has no SPOC 2-min data of its own, using a neighbour's 2-min SAP flux.

python tric_host.py <host_TIC> <data_TIC> <P> <T0_btjd> <T14_days> [repeats=3]
The SAP flux of <data_TIC>'s pipeline aperture (NOT crowding corrected) is the observed light curve; TRICERATOPS
is told the aperture pixels for every sector and computes, for every star in the field, the depth it would need.
Writes results/tric_<host>.json
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import lightkurve as lk

sys.path.insert(0, r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/src")
import search  # noqa: E402

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
CACHE = r"C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache"
host, dtic = int(sys.argv[1]), int(sys.argv[2])
P, T0, D = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
nrep = int(sys.argv[6]) if len(sys.argv) > 6 else 3


def fold(t):
    return ((t - T0 + 0.5 * P) % P) - 0.5 * P


sr = lk.search_lightcurve(f"TIC {dtic}", mission="TESS", author="SPOC", exptime=120)
T, F, S = [], [], []
for lc in sr.download_all(download_dir=CACHE, flux_column="sap_flux", quality_bitmask="default"):
    lc = lc.remove_nans().normalize()
    lc = lc[lc.quality.value == 0]
    t, f = lc.time.value, lc.flux.value
    f, _ = search.remove_rotation(t, f)
    l2 = lk.LightCurve(time=t, flux=f)
    mask = np.abs(fold(t)) < 1.0 * D
    fl = l2.flatten(window_length=int(round(0.75 / (2 / 1440))) | 1, mask=mask).flux.value
    ok = np.isfinite(fl) & (fl < 1 + 5 * np.nanstd(fl))
    T.append(t[ok]); F.append(fl[ok]); S.append(np.full(ok.sum(), int(lc.sector)))
t, f, s = np.concatenate(T), np.concatenate(F), np.concatenate(S)
ph = fold(t)
intr = np.abs(ph) < 0.35 * D
oot = (np.abs(ph) > 0.6 * D) & (np.abs(ph) < 3 * D)
depth = float(np.median(f[oot]) - np.mean(f[intr]))
per_sec = {int(k): float(np.median(f[oot & (s == k)]) - np.mean(f[intr & (s == k)])) for k in np.unique(s)}
print(f"SAP depth (all) {depth*1e6:.0f} ppm; per sector {[(k, round(v*1e6)) for k, v in per_sec.items()]}")

# apertures from the TPF pipeline masks
secs, aps = [], []
for row in lk.search_targetpixelfile(f"TIC {dtic}", mission="TESS", author="SPOC", exptime=120):
    tpf = row.download(download_dir=CACHE)
    m = tpf.pipeline_mask
    secs.append(int(tpf.sector))
    aps.append(np.array([[int(tpf.column + c), int(tpf.row + r)] for r, c in zip(*np.where(m))]))
order = np.argsort(secs); secs = np.array(secs)[order]; aps = [aps[i] for i in order]
print("sectors", secs.tolist(), "aperture sizes", [len(a) for a in aps])

import triceratops.triceratops as tr  # noqa: E402

target = tr.target(ID=host, sectors=secs, search_radius=10)
target.calc_depths(tdepth=depth, all_ap_pixels=aps)
stars = target.stars
cols = [c for c in ("ID", "Tmag", "sep (arcsec)", "fluxratio", "tdepth", "Teff", "rad", "plx") if c in stars.columns]
print(stars[cols].head(12).to_string())

sel = np.abs(ph) < 3 * D
bw = 5 / 1440
kk = np.floor((ph[sel] + 3 * D) / bw).astype(int)
cn = np.bincount(kk); good = cn > 0
xb = np.bincount(kk, ph[sel])[good] / cn[good]
yb = np.bincount(kk, f[sel])[good] / cn[good]
err = float(np.std(f[sel & (np.abs(ph) > D)]) / np.sqrt(np.median(cn[good])))
fpps, nfpps = [], []
for _ in range(nrep):
    target.calc_probs(time=xb, flux_0=yb, flux_err_0=err, P_orb=P, parallel=True)
    fpps.append(float(target.FPP)); nfpps.append(float(target.NFPP))
    print("run FPP", fpps[-1], "NFPP", nfpps[-1], flush=True)
probs = target.probs.sort_values("prob", ascending=False)
pc = [c for c in ("ID", "scenario", "M_s", "R_s", "P_orb", "inc", "b", "R_p", "M_EB", "R_EB", "prob") if c in probs.columns]
print(probs[pc].head(12).to_string())
out = dict(host=host, data_tic=dtic, P=P, T0=T0, T14=D, sap_depth=depth, sap_depth_per_sector=per_sec, sectors=secs.tolist(),
           FPP=float(np.mean(fpps)), FPP_std=float(np.std(fpps)), NFPP=float(np.mean(nfpps)), NFPP_std=float(np.std(nfpps)),
           FPP_all=fpps, NFPP_all=nfpps, top=probs[pc].head(12).astype(str).values.tolist(),
           stars=stars[cols].head(12).astype(str).values.tolist())
json.dump(out, open(f"{PROJ}/results/tric_{host}.json", "w"), indent=1)
