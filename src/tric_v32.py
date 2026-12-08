"""TRICERATOPS runs for paper v3.2 (v3.1 + dilution fix).

v3.2: TRICERATOPS 1.1.0 calc_depths/calc_probs default to dilution_corrected=True, i.e. they treat the input flux as
the on-target light curve. v1-v3.1 passed the RAW aperture flux (8.6e-3 deep, diluted by the M dwarf), so TRICERATOPS
modelled a 13.4 R_E transit. Here every sector is deblended with the F-star flux fraction of its aperture from the PSF
model (apA_*.npz fracA; the same correction as the transit fit): f_true = 1 - (1 - f)/fracA, and passed with
dilution_corrected=True explicitly.

TRICERATOPS runs for paper v3.1 (fixes from the Mythos v3 methods audit, findings M3 and M7).

M3: tr.target() takes the TIC v8.2 values for the host (1.31 Msun, 1.22 Rsun, DR2 parallax 1.43 mas = 685 pc). The paper
    adopts 1.29 Msun, 1.30 Rsun, Teff 6490 K and the zero-point-corrected DR3 parallax 1.3793 mas (725 pc); those are
    written into target.stars before the depths and probabilities are computed.
M7: the per-scenario log-evidences (target.lnZ) are stored for every run, so that runs can be pooled by averaging
    evidences (exp lnZ) rather than by averaging normalised probabilities.

Inputs identical to tric_more.py otherwise (custom F-star apertures from two_aperture.py, 5-min binned folded light curve).
python tric_v31.py <TIC> <P> <T0> <T14_days> <nrep>   -> results/tricA_<TIC>_v31.json (appended run by run)
"""
import glob
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
tic, P, T0, D = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
nrep = int(sys.argv[5]) if len(sys.argv) > 5 else 3
ADOPT = dict(mass=1.29, rad=1.30, Teff=6490.0, plx=1.3414 + 0.0379)
ADOPT["logg"] = 4.438 + np.log10(ADOPT["mass"]) - 2 * np.log10(ADOPT["rad"])
OUTF = f"{PROJ}/results/tricA_{tic}_v32.json"

secs, aps, T, F = [], [], [], []
for fn in sorted(glob.glob(f"{PROJ}/results/apA_{tic}_s*.npz")):
    z = np.load(fn)
    secs.append(int(fn.split("_s")[-1].split(".")[0])); aps.append(z["ap_pixels"])
    ok = np.isfinite(z["f"]); T.append(z["t"][ok]); F.append(1 - (1 - z["f"][ok]) / float(z["fracA"]))   # v3.2: deblended
o = np.argsort(secs); secs = np.array(secs)[o]; aps = [aps[i] for i in o]
t, f = np.concatenate(T), np.concatenate(F)
ph = ((t - T0 + 0.5 * P) % P) - 0.5 * P
depth = float(np.median(f[(np.abs(ph) > 0.6 * D) & (np.abs(ph) < 3 * D)]) - np.mean(f[np.abs(ph) < 0.35 * D]))
print("sectors", secs.tolist(), "aperture sizes", [len(a) for a in aps], f"observed depth {depth*1e6:.0f} ppm", flush=True)

# ESA Gaia archive is in its DR4 migration; route TRICERATOPS' ADQL to a Gaia DR3 TAP mirror (identical tables).
import pyvo  # noqa: E402
from astroquery.gaia import Gaia  # noqa: E402

MIRRORS = [u for u in os.environ.get("GAIA_TAP", "https://gaia.aip.de/tap,https://gaia.ari.uni-heidelberg.de/tap").split(",") if u]


class _Job:
    def __init__(self, t):
        self._t = t

    def get_results(self):
        return self._t


def _run(adql, *a, **k):
    last = None
    for url in MIRRORS:
        try:
            q = adql if "aip" in url else adql.replace("gaiadr3.gaia_source", "gaiadr3.gaia_source")
            tab = pyvo.dal.TAPService(url).run_sync(q, maxrec=500000).to_table()
            print(f"[gaia-mirror] {url} returned {len(tab)} field stars", flush=True)
            return _Job(tab)
        except Exception as e:  # try the next mirror
            last = e; print(f"[gaia-mirror] {url} failed: {str(e)[:120]}", flush=True)
    raise last


Gaia.launch_job = _run
Gaia.launch_job_async = _run
import triceratops.triceratops as tr  # noqa: E402

target = tr.target(ID=tic, sectors=secs, search_radius=10)
i0 = target.stars.index[0]
before = {k: float(target.stars.loc[i0, k]) for k in ("mass", "rad", "Teff", "logg", "plx")}
for k, v in ADOPT.items():
    target.stars.loc[i0, k] = v
after = {k: float(target.stars.loc[i0, k]) for k in ("mass", "rad", "Teff", "logg", "plx")}
print("host parameters, TIC -> adopted:", before, "->", after, flush=True)
target.calc_depths(tdepth=depth, all_ap_pixels=aps, dilution_corrected=True)
sel = np.abs(ph) < 3 * D
bw = 5 / 1440
kk = np.floor((ph[sel] + 3 * D) / bw).astype(int)
cn = np.bincount(kk); good = cn > 0
xb = np.bincount(kk, ph[sel])[good] / cn[good]
yb = np.bincount(kk, f[sel])[good] / cn[good]
err = float(np.std(f[sel & (np.abs(ph) > D)]) / np.sqrt(np.median(cn[good])))
runs = []
for _ in range(nrep):
    target.calc_probs(time=xb, flux_0=yb, flux_err_0=err, P_orb=P, parallel=True, dilution_corrected=True)
    pr = target.probs.copy()
    lnZ = np.asarray(target.lnZ, float)
    on = (pr.ID.astype(str) == str(tic)).values
    rec = dict(FPP=float(target.FPP), NFPP=float(target.NFPP))
    for s in ("TP", "PTP", "DTP", "STP", "EB", "EBx2P", "PEB", "PEBx2P", "SEB", "SEBx2P", "DEB", "DEBx2P", "BTP", "BEB", "BEBx2P"):
        m = on & (pr.scenario == s).values
        rec[f"p_{s}"] = float(pr.prob.values[m].sum() / pr.prob.values[on].sum())
        rec[f"lnZ_{s}"] = float(np.log(np.sum(np.exp(lnZ[m] - lnZ[np.isfinite(lnZ)].max()))) + lnZ[np.isfinite(lnZ)].max()) if m.any() and np.isfinite(lnZ[m]).any() else None
        bm = np.where(m)[0]
        if len(bm):
            j = bm[np.argmax(pr.prob.values[bm])]
            rec[f"best_{s}"] = {c: float(pr[c].values[j]) for c in ("M_s", "R_s", "R_p", "inc", "b", "ecc", "M_EB", "R_EB") if c in pr.columns}
    runs.append(rec)
    print("run", len(runs), "FPP %.4f NFPP %.4f  p_TP %.3f p_SEB %.3f  R_p(TP) %.2f" % (
        rec["FPP"], rec["NFPP"], rec["p_TP"], rec["p_SEB"], rec.get("best_TP", {}).get("R_p", np.nan)), flush=True)
    json.dump(dict(tic=tic, P=P, T0=T0, sectors=secs.tolist(), observed_depth=depth, host_tic=before, host_adopted=after,
                   flux_err=err, runs=runs), open(OUTF, "w"), indent=1)
print("done", len(runs), "runs ->", OUTF)
