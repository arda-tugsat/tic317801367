"""EXPLORATORY (2026-12-05, after the sixth referee round; NOT pre-registered): the SDE of the strongest peak of the periodic
search for the two light curves and the two search grids that the paper has used (reader referee 6, finding m1).

Light curves: "stored" = results/system_lc_317801367.npz (end product of the first chain); "rebuilt" = the same chain run from
the raw aperture sums (night3_inject_raw.chain), which the injection tests use.
Grids: "search" = system_search.py (durations 1, 1.5, 2, 3, 4, 5.5, 7 h; frequency step 0.25 d_min / T^2);
       "inject" = inject_grid.py / night3_inject_raw.py (1.5, 3, 5, 7 h; step 0.5 d_min / T^2).
Rule for the peak in all four: highest SDE among the 200 highest with at least three transits that have data.

DESIGN AND RULE FOR THE TEXT: working log, entry of the same time, written before the run.
Usage: night3_sde_check.py.   Output: results/dr4_night3_sde_check.json
"""
import json, os, sys, time, warnings

warnings.filterwarnings("ignore")
import numpy as np
from astropy.timeseries import BoxLeastSquares

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import night3_inject_raw as IR

PROJ = IR.PROJ
GRIDS = {"search": (np.array([1.0, 1.5, 2.0, 3.0, 4.0, 5.5, 7.0]) / 24, 0.25), "inject": (IR.DURS, 0.5)}


def best(t10, f10, durs, kf):
    base = t10.max() - t10.min(); freqs = np.arange(1 / 33.0, 1 / 0.5, kf * durs.min() / base ** 2)
    bls = BoxLeastSquares(t10, f10); r = bls.power(1 / freqs, durs, objective="snr"); sde = (r.power - np.median(r.power)) / np.std(r.power)
    for j in np.argsort(-sde)[:200]:
        st = bls.compute_stats(r.period[j], r.duration[j], r.transit_time[j])
        ntr = int(np.sum([np.sum(np.abs(t10 - tt) < 0.5 * r.duration[j]) >= 3 for tt in st["transit_times"]]))
        if ntr >= 3:
            return dict(P=float(r.period[j]), sde=float(sde[j]), dur_h=float(r.duration[j] * 24), depth_ppm=float(r.depth[j] * 1e6), n_transits=ntr, n_freq=int(len(freqs)), n_bins=int(len(t10)), base_d=float(base))
    return None


if __name__ == "__main__":
    IR.init(True); G = IR.G; out = {}; t0 = time.time()
    LC = {"stored": IR.bin10(*G["stored"]), "rebuilt": IR.bin10(*G["base"])}
    for lc, (t10, f10) in LC.items():
        for g, (durs, kf) in GRIDS.items():
            out[f"{lc}/{g}"] = best(t10, f10, durs, kf); print(f"{lc:8s} {g:7s}", out[f"{lc}/{g}"], f"[{time.time() - t0:.0f} s]", flush=True)
    car = json.load(open(f"{PROJ}/results/system_317801367.json"))["bls_2026"][0]; out["carried"] = dict(P=car["P"], sde=car["sde"])
    out["reproduces_carried"] = bool(abs(out["stored/search"]["sde"] - car["sde"]) < 0.01 and abs(out["stored/search"]["P"] - car["P"]) < 1e-3)
    print("carried:", out["carried"], "| reproduced:", out["reproduces_carried"])
    json.dump(out, open(f"{PROJ}/results/dr4_night3_sde_check.json", "w"), indent=1)
