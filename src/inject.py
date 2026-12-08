"""Injection-recovery test of the full pipeline (rotation filter -> biweight -> bin -> GPU BLS -> triage cuts).

Plants limb-darkening-free trapezoid transits into the RAW normalised PDCSAP flux of real sample stars,
then runs the identical search + the same vetting cuts used for real candidates.
Recovered = a passing signal with period within 1% of P_inj (or x2 / x0.5 alias, reported separately).

python inject.py <n_injections> <out.jsonl> [seed]
"""
import json
import os
import sys
import warnings

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search  # noqa: E402
import search_gpu  # noqa: E402

DATA = search.DATA
G = 2.959122082855911e-4
RSUN_AU = 0.00465047


def trapezoid(t, P, t0, dur, depth, k):
    ph = np.abs(((t - t0 + 0.5 * P) % P) - 0.5 * P)
    tin = max(dur * k / (1 + k), 1e-4)  # ingress time
    m = np.ones_like(t)
    full = ph <= 0.5 * dur - tin
    edge = (ph > 0.5 * dur - tin) & (ph < 0.5 * dur)
    m[full] = 1 - depth
    m[edge] = 1 - depth * (0.5 * dur - ph[edge]) / tin
    return m


def passes(s):
    return (s["sde"] >= 8.5 and s["bls_snr"] >= 9 and s.get("n_transits", 0) >= 3
            and s.get("max_single_frac", 1) < 0.5 and (s.get("odd_even_sigma") or 0) < 3
            and (s.get("sec_snr") or 0) < 3 and (s.get("sec_snr") or 0) > -max(4, 0.15 * s["bls_snr"])
            and 0.25 <= (s.get("dur_ratio") or 0) <= 1.5)


def one(args):
    tic, files, rstar, mstar, P, rp, b, seed = args
    rng = np.random.default_rng(seed)
    lc = search.load_star(files)
    if lc is None:
        return None
    t, f, e, s = lc
    rstar = rstar if np.isfinite(rstar) and rstar > 0 else 0.4
    mstar = mstar if np.isfinite(mstar) and mstar > 0 else 0.4
    a = (G * mstar * P ** 2 / (4 * np.pi ** 2)) ** (1 / 3) / (rstar * RSUN_AU)
    k = rp / 109.1 / rstar
    dur = P / np.pi * np.arcsin(np.sqrt(max((1 + k) ** 2 - b ** 2, 1e-6)) / a)
    depth = k ** 2
    t0 = t.min() + rng.uniform(0, P)
    f = f * trapezoid(t, P, t0, dur, depth, k)
    f, rot = search.remove_rotation(t, f)
    t, f, e, s, mad = search.detrend(t, f, e, s)
    tb, fb, eb, sb = search.bin_lc(t, f, e, s)
    scat = 1.4826 * np.median(np.abs(fb - np.median(fb)))
    infl = max(1.0, scat / np.median(eb))
    d = dict(tb=tb, fb=fb, eb=eb * infl, sb=sb, scat=scat, infl=infl, rstar=rstar, mstar=mstar, rot=rot)
    rec = search_gpu.search_prepared(tic, d)
    # expected SNR (white noise, 10-min bins): depth / scat * sqrt(n_in)
    n_in = np.sum(np.abs(((tb - t0 + 0.5 * P) % P) - 0.5 * P) < 0.5 * dur)
    exp_snr = depth / scat * np.sqrt(max(n_in, 1))
    hit, alias = False, False
    for sg in rec.get("signals", []):
        r = sg["period"] / P
        if abs(r - 1) < 0.01 and passes(sg):
            hit = True
        elif (abs(r - 2) < 0.02 or abs(r - 0.5) < 0.005) and passes(sg):
            alias = True
    return dict(tic=int(tic), P=P, rp=rp, b=b, depth_ppm=depth * 1e6, dur_h=dur * 24, exp_snr=float(exp_snr),
                recovered=hit, alias=alias, rstar=rstar)


def main():
    n = int(sys.argv[1]); out = sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 7
    rng = np.random.default_rng(seed)
    sel = pd.read_csv(f"{DATA}/targets/union_targets.csv")
    idx = pd.read_csv(f"{DATA}/targets/lc_index_87_108.csv")
    idx = idx[idx.sector >= 93]
    groups = {int(t): g for t, g in idx.groupby("tic")}
    sel = sel[sel.ID.isin(groups.keys())].sample(n, random_state=seed)
    jobs = []
    for i, row in enumerate(sel.itertuples()):
        files = [f"{DATA}/lc/s{r.sector:04d}/{r.fname}" for r in groups[int(row.ID)].itertuples()]
        P = float(np.exp(rng.uniform(np.log(0.5), np.log(20))))
        rp = float(rng.uniform(0.8, 4.0))
        b = float(rng.uniform(0, 0.8))
        jobs.append((int(row.ID), files, row.rad, row.mass, P, rp, b, seed * 1000 + i))
    with open(out, "w") as fo:
        for k, j in enumerate(jobs, 1):
            try:
                r = one(j)
            except Exception as ex:
                r = {"tic": j[0], "error": repr(ex)}
            if r:
                fo.write(json.dumps(r) + "\n"); fo.flush()
            if k % 20 == 0:
                print(k, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
