"""Multi-sector transit search over SPOC 2-min PDCSAP light curves (S93-S105).

Per star: stitch sectors -> wotan biweight detrend -> flare clip -> 10-min bin ->
BLS on a duration-aware period grid -> iterate (mask + re-search) up to N signals ->
per-signal vetting statistics -> append one JSON line per star to results file.

Usage: python search.py <results.jsonl> [n_workers] [tic_list.csv]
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
from astropy.io import fits
from astropy.timeseries import BoxLeastSquares

DATA = r"C:/Users/tugsat/AppData/Local/exo-hunt"
G = 2.959122082855911e-4  # AU^3 / (Msun day^2)
RSUN_AU = 0.00465047
REARTH_PER_RSUN = 109.1

DURATIONS = np.array([0.015, 0.022, 0.032, 0.045, 0.065, 0.09, 0.125, 0.17])  # days
MAX_SIGNALS = 3
BIN_MIN = 10.0


# ----------------------------------------------------------------------------- data
def load_star(files):
    ts, fs, es, secs = [], [], [], []
    for path in files:
        with fits.open(path, memmap=False) as h:
            d = h[1].data
            sec = h[0].header.get("SECTOR", -1)
            t = np.asarray(d["TIME"], float)
            f = np.asarray(d["PDCSAP_FLUX"], float)
            e = np.asarray(d["PDCSAP_FLUX_ERR"], float)
            q = np.asarray(d["QUALITY"], int)
        ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (q == 0)
        if ok.sum() < 500:
            continue
        med = np.nanmedian(f[ok])
        ts.append(t[ok]); fs.append(f[ok] / med); es.append(e[ok] / med)
        secs.append(np.full(ok.sum(), sec))
    if not ts:
        return None
    t = np.concatenate(ts); f = np.concatenate(fs); e = np.concatenate(es); s = np.concatenate(secs)
    o = np.argsort(t)
    return t[o], f[o], e[o], s[o]


def remove_rotation(t, f, pmax_rot=1.5, min_power=0.10, nbins=80):
    """Divide out fast starspot modulation that a 0.5-d biweight cannot follow.

    Per continuous segment (split at gaps > 0.5 d): Lomb-Scargle over 0.08-5 d on 10-min bins;
    if the peak period < pmax_rot and its normalised power > min_power, divide by a phase-folded
    median spot model (two passes: fundamental, then residual harmonic). Returns (f_new, info).
    """
    from astropy.timeseries import LombScargle
    f = f.copy()
    info = []
    gaps = np.where(np.diff(t) > 0.5)[0]
    bounds = np.r_[0, gaps + 1, len(t)]
    freq = np.linspace(1 / 5.0, 1 / 0.08, 6000)
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 1000:
            continue
        tt, ff = t[a:b], f[a:b]
        for _pass in range(2):
            k = np.floor((tt - tt[0]) / (10 / 1440)).astype(np.int64)
            uk, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
            tb = np.bincount(inv, tt) / cnt; fb = np.bincount(inv, ff) / cnt
            pw = LombScargle(tb, fb).power(freq)
            j = int(np.argmax(pw))
            prot, pmx = 1 / freq[j], float(pw[j])
            if not (prot < pmax_rot and pmx > min_power):
                break
            ph = (tt / prot) % 1.0
            bi = np.minimum((ph * nbins).astype(int), nbins - 1)
            med = np.array([np.median(ff[bi == i]) if np.any(bi == i) else np.nan for i in range(nbins)])
            good = np.isfinite(med)
            # guard: a transit/eclipse folds into a NARROW dip on a flat curve; spots are broad.
            mm = med[good]
            amp = np.max(mm) - np.min(mm)
            low = np.mean(mm < np.median(mm) - 0.5 * amp)
            high = np.mean(mm > np.median(mm) + 0.25 * amp)
            if amp > 0 and low < 0.09 and high < 0.09:
                info.append((round(float(prot), 4), round(pmx, 3), "skipped-dip"))
                break
            ctr = (np.arange(nbins) + 0.5) / nbins
            x = np.r_[ctr[good] - 1, ctr[good], ctr[good] + 1]
            yv = np.r_[med[good], med[good], med[good]]
            # light circular smoothing (3-bin running mean) to avoid bin-edge noise
            ys = np.convolve(yv, np.ones(3) / 3, mode="same")
            model = np.interp(ph, x, ys)
            ff = ff / model
            info.append((round(float(prot), 4), round(pmx, 3)))
        f[a:b] = ff
    return f, info


def detrend(t, f, e, s):
    from wotan import flatten
    flat = flatten(t, f, method="biweight", window_length=0.5, break_tolerance=0.4,
                   edge_cutoff=0.0)
    ok = np.isfinite(flat)
    t, flat, e, s = t[ok], flat[ok], e[ok], s[ok]
    # flare / upward-outlier clip (M dwarfs flare a lot); keep the downward tail (transits)
    mad = 1.4826 * np.median(np.abs(flat - np.median(flat)))
    hi = flat > 1 + 3 * mad
    # also drop the 3 cadences after each flare point (decay tail)
    bad = hi.copy()
    idx = np.where(hi)[0]
    for k in (1, 2, 3):
        bad[np.clip(idx + k, 0, len(bad) - 1)] = True
    # hard floor against wild single-point negative glitches (> 20 sigma, isolated)
    lo = flat < 1 - 20 * mad
    keep = ~bad & ~lo
    return t[keep], flat[keep], e[keep], s[keep], mad


def bin_lc(t, f, e, s, minutes=BIN_MIN):
    w = minutes / 1440.0
    k = np.floor((t - t[0]) / w).astype(np.int64)
    uk, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
    tb = np.bincount(inv, t) / cnt
    fb = np.bincount(inv, f) / cnt
    # error of the mean from scatter is noisy for small cnt; use white-noise propagation
    eb = np.sqrt(np.bincount(inv, e ** 2)) / cnt
    sb = np.bincount(inv, s) / cnt
    good = cnt >= max(2, int(0.5 * minutes / 2))
    return tb[good], fb[good], eb[good], np.round(sb[good]).astype(int)


# ----------------------------------------------------------------------------- grid
def t14_expected(P, rstar, mstar):
    """Central-transit duration (days) for a circular orbit."""
    a = (G * mstar * P ** 2 / (4 * np.pi ** 2)) ** (1 / 3)  # AU
    x = np.clip(rstar * RSUN_AU / a, 0, 1)
    return P / np.pi * np.arcsin(x)


def period_grid(pmin, pmax, baseline, rstar, mstar, oversample=2.0):
    periods = []
    P = pmin
    while P < pmax:
        periods.append(P)
        dur = max(0.012, 0.5 * t14_expected(P, rstar, mstar))
        dP = dur * P / (baseline * oversample)
        P += max(dP, 1e-6)
    return np.array(periods)


# ----------------------------------------------------------------------------- vetting
def transit_mask(t, P, t0, dur, width=1.0):
    ph = ((t - t0 + 0.5 * P) % P) - 0.5 * P
    return np.abs(ph) < width * dur


def box_depth(t, f, e, P, t0, dur, phase_offset=0.0, sel=None):
    m = transit_mask(t, P, t0 + phase_offset * P, dur, 0.5)
    if sel is not None:
        m &= sel
    if m.sum() < 3:
        return np.nan, np.nan, int(m.sum())
    w = 1 / e[m] ** 2
    oot = ~transit_mask(t, P, t0 + phase_offset * P, dur, 1.5)
    if sel is not None:
        oot &= sel
    base = np.median(f[oot]) if oot.sum() > 10 else 1.0
    d = base - np.sum(w * f[m]) / np.sum(w)
    return d, 1 / np.sqrt(np.sum(w)), int(m.sum())


def vet(t, f, e, s, P, t0, dur, depth, rstar, mstar, noise):
    out = {}
    # epochs with data
    n = np.round((t - t0) / P).astype(np.int64)
    intr = transit_mask(t, P, t0, dur, 0.5)
    epochs = np.unique(n[intr])
    per_ev = []
    for ep in epochs:
        sel = n == ep
        d, de, npts = box_depth(t, f, e, P, t0, dur, sel=sel)
        if npts >= 2 and np.isfinite(d):
            per_ev.append((int(ep), d, de, npts))
    out["n_transits"] = len(per_ev)
    if per_ev:
        snr2 = np.array([(d / de) ** 2 if d > 0 else 0 for _, d, de, _ in per_ev])
        out["max_single_frac"] = float(snr2.max() / max(snr2.sum(), 1e-12))
        ds = np.array([d for _, d, _, _ in per_ev]); des = np.array([de for _, _, de, _ in per_ev])
        # chi2 of per-event depths vs the mean (consistency)
        wm = np.sum(ds / des ** 2) / np.sum(1 / des ** 2)
        out["event_chi2_red"] = float(np.sum(((ds - wm) / des) ** 2) / max(len(ds) - 1, 1))
        out["n_pos_events"] = int(np.sum(ds > 0))
    # odd / even
    odd = (n % 2 == 1); even = ~odd
    d_o, e_o, _ = box_depth(t, f, e, P, t0, dur, sel=odd)
    d_e, e_e, _ = box_depth(t, f, e, P, t0, dur, sel=even)
    out["odd_even_sigma"] = float(abs(d_o - d_e) / np.hypot(e_o, e_e)) if np.isfinite(d_o + d_e) else None
    # secondary at phase 0.5
    d2, e2, _ = box_depth(t, f, e, P, t0, dur, phase_offset=0.5)
    out["sec_depth"] = float(d2) if np.isfinite(d2) else None
    out["sec_snr"] = float(d2 / e2) if np.isfinite(d2) else None
    # depth SNR with red-noise-ish estimate: white error inflated by binned-scatter ratio
    d_all, e_all, npts = box_depth(t, f, e, P, t0, dur)
    out["depth_box"] = float(d_all)
    out["snr_white"] = float(d_all / e_all) if e_all > 0 else None
    # per-sector depths
    secd = {}
    for sec in np.unique(s):
        d_s, e_s, n_s = box_depth(t, f, e, P, t0, dur, sel=(s == sec))
        if n_s >= 3 and np.isfinite(d_s):
            secd[int(sec)] = [float(d_s), float(e_s)]
    out["sector_depths"] = secd
    # duration sanity vs stellar density
    texp = t14_expected(P, rstar, mstar)
    out["dur_ratio"] = float(dur / texp) if texp > 0 else None
    out["rp_re"] = float(np.sqrt(max(depth, 0)) * rstar * REARTH_PER_RSUN)
    return out


# ----------------------------------------------------------------------------- search
def search_star(tic, files, rstar, mstar):
    rec = {"tic": int(tic), "n_files": len(files)}
    lc = load_star(files)
    if lc is None:
        rec["error"] = "no data"; return rec
    t, f, e, s = lc
    t, f, e, s, mad = detrend(t, f, e, s)
    tb, fb, eb, sb = bin_lc(t, f, e, s)
    if len(tb) < 1000:
        rec["error"] = "too few points"; return rec
    # empirical noise: inflate formal errors to match binned scatter
    resid = fb - np.median(fb)
    scat = 1.4826 * np.median(np.abs(resid))
    infl = max(1.0, scat / np.median(eb))
    eb = eb * infl
    rec.update(sectors=sorted(set(int(x) for x in np.unique(s))), npts=int(len(tb)),
               cdpp10=float(scat * 1e6), err_infl=float(infl))
    baseline = tb[-1] - tb[0]
    rstar = float(rstar) if np.isfinite(rstar) and rstar > 0 else 0.4
    mstar = float(mstar) if np.isfinite(mstar) and mstar > 0 else 0.4
    pmax = min(40.0, baseline / 2.0)
    periods = period_grid(0.3, pmax, baseline, rstar, mstar)
    rec["n_periods"] = int(len(periods))
    mask = np.ones(len(tb), bool)
    sigs = []
    for it in range(MAX_SIGNALS):
        tt, ff, ee = tb[mask], fb[mask], eb[mask]
        bls = BoxLeastSquares(tt, ff, ee)
        res = bls.power(periods, DURATIONS, objective="snr", method="fast")
        pw = np.asarray(res.power)
        # detrend the periodogram against period (running median) -> SDE
        from scipy.ndimage import median_filter
        trend = median_filter(pw, size=min(1001, (len(pw) // 2) * 2 - 1), mode="nearest")
        r = pw - trend
        sde = (r - np.mean(r)) / np.std(r)
        i = int(np.argmax(sde))
        P, t0, dur, depth = float(res.period[i]), float(res.transit_time[i]), float(res.duration[i]), float(res.depth[i])
        sig = dict(iter=it, period=P, t0=t0, duration=dur, depth=depth,
                   depth_snr=float(res.depth_snr[i]), bls_snr=float(pw[i]), sde=float(sde[i]))
        # second-best peak not harmonically related, for context
        sig.update(vet(tt, ff, ee, sb[mask], P, t0, dur, depth, rstar, mstar, scat))
        sigs.append(sig)
        if sde[i] < 7.0:
            break
        # mask generously: true duration can exceed the BLS box; pad by 15 min
        mask &= ~transit_mask(tb, P, t0, 0.75 * dur + 0.0104, 1.0)
    rec["signals"] = sigs
    return rec


def worker(args):
    tic, files, rstar, mstar = args
    t0 = time.time()
    try:
        rec = search_star(tic, files, rstar, mstar)
    except Exception as ex:
        rec = {"tic": int(tic), "error": repr(ex), "tb": traceback.format_exc()[-800:]}
    rec["secs"] = round(time.time() - t0, 1)
    return rec


def main():
    out_path = sys.argv[1]
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 14
    sel = pd.read_csv(sys.argv[3]) if len(sys.argv) > 3 else pd.read_csv(f"{DATA}/targets/selected_targets.csv")
    idx = pd.read_csv(f"{DATA}/targets/lc_index_87_105.csv")
    idx = idx[(idx.sector >= 93) & idx.tic.isin(sel.ID)]
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                done.add(json.loads(line)["tic"])
            except Exception:
                pass
    groups = {t: g for t, g in idx.groupby("tic")}
    from multiprocessing import Pool
    t0 = time.time()
    total = 0
    with Pool(nw) as pool, open(out_path, "a") as fo:
        while True:
            jobs = []
            for row in sel.itertuples():
                if row.ID in done or row.ID not in groups:
                    continue
                rows = groups[row.ID]
                files = [f"{DATA}/lc/s{r.sector:04d}/{r.fname}" for r in rows.itertuples()]
                if all(os.path.exists(p) for p in files):   # wait until the star is complete
                    jobs.append((row.ID, files, row.rad, row.mass))
            dl_done = os.path.exists(f"{DATA}/download.log") and "DONE" in open(f"{DATA}/download.log").read()
            if not jobs:
                if dl_done:
                    break
                time.sleep(30); continue
            print(f"batch: {len(jobs)} stars (done so far {len(done)})", flush=True)
            for rec in pool.imap_unordered(worker, jobs, chunksize=1):
                fo.write(json.dumps(rec) + "\n"); fo.flush()
                done.add(rec["tic"]); total += 1
                if total % 50 == 0:
                    print(f"{total} searched  {(time.time()-t0)/60:.1f} min", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
