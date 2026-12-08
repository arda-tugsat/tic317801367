"""MORE TRICERATOPS runs (identical inputs to tric_apA.py), appended run by run to results/tricA_<TIC>_more.json so that the
scatter between runs (on-target FPP 0.068-0.362 over the first 8) can be averaged down. Does not touch tricA_<TIC>.json.

TRICERATOPS on the custom host-star apertures saved by two_aperture.py (results/apA_<TIC>_s*.npz).

python tric_apA.py <TIC> <P> <T0> <T14_days> [repeats=3]
Writes results/tricA_<TIC>.json and the FULL scenario table results/tricA_<TIC>_probs.csv
Also reports the FPP restricted to scenarios on the target itself (TP/PTP/STP vs EB/EBx2P/PEB/PEBx2P/SEB/SEBx2P),
i.e. the FPP after nearby-star scenarios are excluded by the centroid / two-aperture evidence.
"""
import glob
import json
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
tic, P, T0, D = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
nrep = int(sys.argv[5]) if len(sys.argv) > 5 else 3
secs, aps, T, F = [], [], [], []
for fn in sorted(glob.glob(f"{PROJ}/results/apA_{tic}_s*.npz")):
    z = np.load(fn)
    secs.append(int(fn.split("_s")[-1].split(".")[0])); aps.append(z["ap_pixels"])
    ok = np.isfinite(z["f"]); T.append(z["t"][ok]); F.append(z["f"][ok])
o = np.argsort(secs); secs = np.array(secs)[o]; aps = [aps[i] for i in o]
t, f = np.concatenate(T), np.concatenate(F)
ph = ((t - T0 + 0.5 * P) % P) - 0.5 * P
depth = float(np.median(f[(np.abs(ph) > 0.6 * D) & (np.abs(ph) < 3 * D)]) - np.mean(f[np.abs(ph) < 0.35 * D]))
print("sectors", secs.tolist(), "aperture sizes", [len(a) for a in aps], f"observed depth {depth*1e6:.0f} ppm")
import os  # noqa: E402

if os.environ.get("GAIA_MIRROR", "aip") == "aip":
    # ESA Gaia archive was "down for maintenance" (2026-11-30) -> TRICERATOPS silently skipped the
    # DTP/DEB/BTP/BEB scenarios. Route its (identical) ADQL to the AIP Potsdam Gaia DR3 mirror instead.
    import pyvo  # noqa: E402
    from astroquery.gaia import Gaia  # noqa: E402

    _aip = pyvo.dal.TAPService("https://gaia.aip.de/tap")

    class _Job:
        def __init__(self, t):
            self._t = t

        def get_results(self):
            return self._t

    def _run(adql, *a, **k):
        tab = _aip.run_sync(adql, maxrec=500000).to_table()
        print(f"[gaia-mirror] AIP returned {len(tab)} field stars", flush=True)
        return _Job(tab)

    Gaia.launch_job = _run
    Gaia.launch_job_async = _run
import triceratops.triceratops as tr  # noqa: E402

target = tr.target(ID=tic, sectors=secs, search_radius=10)
target.calc_depths(tdepth=depth, all_ap_pixels=aps)
sel = np.abs(ph) < 3 * D
bw = 5 / 1440
kk = np.floor((ph[sel] + 3 * D) / bw).astype(int)
cn = np.bincount(kk); good = cn > 0
xb = np.bincount(kk, ph[sel])[good] / cn[good]
yb = np.bincount(kk, f[sel])[good] / cn[good]
err = float(np.std(f[sel & (np.abs(ph) > D)]) / np.sqrt(np.median(cn[good])))
runs = []
for _ in range(nrep):
    target.calc_probs(time=xb, flux_0=yb, flux_err_0=err, P_orb=P, parallel=True)
    pr = target.probs.copy()
    on_t = pr[pr.ID.astype(str) == str(tic)]
    pl = on_t[on_t.scenario.isin(["TP", "PTP", "STP"])].prob.sum()
    fpp_t = float(1 - pl / on_t.prob.sum())
    # standard Giacalone+2021 definition: planet = TP + PTP + DTP (STP = planet on a companion -> false positive)
    pl_std = on_t[on_t.scenario.isin(["TP", "PTP", "DTP"])].prob.sum()
    fpp_t_std = float(1 - pl_std / on_t.prob.sum())
    runs.append(dict(FPP=float(target.FPP), NFPP=float(target.NFPP), FPP_target_only=fpp_t,
                     FPP_target_only_std=fpp_t_std, planet_prob_on_target=float(pl),
                     **{f"p_{s}": float(on_t[on_t.scenario == s].prob.sum() / on_t.prob.sum())
                        for s in ("TP", "PTP", "STP", "EB", "EBx2P", "PEB", "PEBx2P", "SEB", "SEBx2P", "DTP", "DEB")}))
    runs[-1].update({f"p_{s}": float(on_t[on_t.scenario == s].prob.sum() / on_t.prob.sum())
                     for s in ("SEBx2P", "BTP", "BEB", "BEBx2P", "DEB")})
    print("run", len(runs), "FPP_target_only_std %.4f" % runs[-1]["FPP_target_only_std"], flush=True)
    agg = {k: [float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))] for k in runs[0]}
    json.dump(dict(tic=tic, P=P, T0=T0, sectors=secs.tolist(), observed_depth=depth, runs=runs, mean_std=agg),
              open(f"{PROJ}/results/tricA_{tic}_more.json", "w"), indent=1)
print("MEAN+-STD", {k: v for k, v in agg.items() if k in ("FPP", "NFPP", "FPP_target_only_std")})
