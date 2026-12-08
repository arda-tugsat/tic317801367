"""GPU-accelerated multi-sector transit search (production runner).

CPU pool: load SPOC PDCSAP (S93-S108) -> wotan biweight -> flare clip -> 10-min bins.
GPU: BLS (gpubls) on a duration-aware period grid, up to MAX_SIGNALS iterations with masking.
CPU: vetting statistics per signal (search.vet).
Output: one JSON line per star.

Usage: python search_gpu.py <out.jsonl> <targets.csv> <index.csv> [n_cpu_workers]
"""
import json
import os
import sys
import time
import traceback
import warnings

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search  # noqa: E402  (load/detrend/bin/vet helpers)

DATA = search.DATA
MAX_SIGNALS = int(os.environ.get("MAX_SIGNALS", "3"))
DURATIONS = np.array(list(search.DURATIONS) + ([0.23, 0.30] if os.environ.get('LONG_DURS') else []))
SDE_CONTINUE = float(os.environ.get("SDE_CONTINUE", "8.0"))


def prepare(args):
    tic, files, rstar, mstar = args
    try:
        lc = search.load_star(files)
        if lc is None:
            return tic, None, "no data"
        t, f, e, s = lc
        f, rot = search.remove_rotation(t, f)
        t, f, e, s, mad = search.detrend(t, f, e, s)
        tb, fb, eb, sb = search.bin_lc(t, f, e, s)
        if len(tb) < 1000:
            return tic, None, "too few points"
        scat = 1.4826 * np.median(np.abs(fb - np.median(fb)))
        infl = max(1.0, scat / np.median(eb))
        return tic, dict(tb=tb, fb=fb, eb=eb * infl, sb=sb, scat=scat, infl=infl,
                         rstar=rstar, mstar=mstar, rot=rot), None
    except Exception as ex:
        return tic, None, repr(ex) + traceback.format_exc()[-400:]


def sde_of(snr, periods):
    """Signal detection efficiency on a floor-detrended periodogram (floor rises with P)."""
    lp = np.log(periods)
    nb = 200
    edges = np.linspace(lp.min(), lp.max() + 1e-9, nb + 1)
    k = np.clip(np.digitize(lp, edges) - 1, 0, nb - 1)
    med = np.array([np.median(snr[k == i]) if np.any(k == i) else np.nan for i in range(nb)])
    ctr = 0.5 * (edges[1:] + edges[:-1])
    ok = np.isfinite(med)
    floor = np.interp(lp, ctr[ok], med[ok])
    r = snr - floor
    sd = np.std(r)
    return (r - np.mean(r)) / (sd if sd > 0 else 1), floor


def search_prepared(tic, d):
    import gpubls
    tb, fb, eb, sb = d["tb"], d["fb"], d["eb"], d["sb"]
    rstar = float(d["rstar"]) if np.isfinite(d["rstar"]) and d["rstar"] > 0 else 0.4
    mstar = float(d["mstar"]) if np.isfinite(d["mstar"]) and d["mstar"] > 0 else 0.4
    baseline = tb[-1] - tb[0]
    pmax = min(40.0, baseline / 2.0)
    periods = gpubls.period_grid(0.3, pmax, baseline, rstar, mstar, oversample=3.0)
    rec = dict(tic=int(tic), sectors=sorted(set(int(x) for x in np.unique(sb))), npts=int(len(tb)),
               cdpp10=float(d["scat"] * 1e6), err_infl=float(d["infl"]), n_periods=int(len(periods)),
               baseline=float(baseline), rstar=rstar, mstar=mstar, rot=d.get("rot", []))
    mask = np.ones(len(tb), bool)
    sigs = []
    for it in range(MAX_SIGNALS):
        tt, ff, ee, ss = tb[mask], fb[mask], eb[mask], sb[mask]
        snr, dep, t0, dur = gpubls.bls_gpu(tt, ff, ee, periods, DURATIONS, rstar=rstar, mstar=mstar)
        sde, floor = sde_of(snr, periods)
        i = int(np.argmax(sde))
        P, T0, D, dp = float(periods[i]), float(t0[i]), float(dur[i]), float(dep[i])
        # top alternative peaks (outside +-1% of best) for alias context
        far = np.abs(periods / P - 1) > 0.01
        j = int(np.argmax(np.where(far, sde, -1e9)))
        sig = dict(iter=it, period=P, t0=T0, duration=D, depth=dp, bls_snr=float(snr[i]),
                   sde=float(sde[i]), second_P=float(periods[j]), second_sde=float(sde[j]))
        sig.update(search.vet(tt, ff, ee, ss, P, T0, D, dp, rstar, mstar, d["scat"]))
        sigs.append(sig)
        if sde[i] < SDE_CONTINUE:
            break
        mask &= ~search.transit_mask(tb, P, T0, 0.75 * D + 0.0104, 1.0)
    rec["signals"] = sigs
    return rec


def main():
    out_path, targets_csv, index_csv = sys.argv[1], sys.argv[2], sys.argv[3]
    nw = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    sel = pd.read_csv(targets_csv)
    idx = pd.read_csv(index_csv)
    idx = idx[(idx.sector >= int(os.environ.get("MIN_SECTOR", "93"))) & idx.tic.isin(sel.ID)]
    groups = {int(t): g for t, g in idx.groupby("tic")}
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                done.add(json.loads(line)["tic"])
            except Exception:
                continue
    from multiprocessing import Pool
    t_start = time.time()
    total = 0
    with Pool(nw) as pool, open(out_path, "a") as fo:
        while True:
            jobs = []
            for row in sel.itertuples():
                tid = int(row.ID)
                if tid in done or tid not in groups:
                    continue
                files = [f"{DATA}/lc/s{r.sector:04d}/{r.fname}" for r in groups[tid].itertuples()]
                if all(os.path.exists(p) for p in files):
                    jobs.append((tid, files, row.rad, row.mass))
            dl_flag = os.environ.get("DL_FLAG", f"{DATA}/download2.log")
            dl_done = os.path.exists(dl_flag) and "DONE" in open(dl_flag).read()
            if not jobs:
                if dl_done:
                    break
                time.sleep(30)
                continue
            print(f"batch: {len(jobs)} stars ready (searched so far {len(done)})", flush=True)
            for tic, d, err in pool.imap_unordered(prepare, jobs, chunksize=2):
                t0 = time.time()
                if d is None:
                    rec = {"tic": int(tic), "error": err}
                else:
                    try:
                        rec = search_prepared(tic, d)
                    except Exception as ex:
                        rec = {"tic": int(tic), "error": repr(ex), "tb": traceback.format_exc()[-800:]}
                rec["gpu_secs"] = round(time.time() - t0, 2)
                fo.write(json.dumps(rec) + "\n"); fo.flush()
                done.add(int(tic)); total += 1
                if total % 100 == 0:
                    print(f"{total} searched  {(time.time() - t_start) / 60:.1f} min", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
