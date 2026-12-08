"""Randomised injection-recovery for additional transiting planets in TIC 317801367 (S107-S110 block, planet b masked).

Same light curve, masking, detection statistic and recovery criterion as inject_system.py:
recovered = highest-SDE BLS peak with >= 3 transits containing data lies within 1 % of P_inj (or 0.5x / 2x) and SDE >= 7.
Injections: log-uniform P in [1, 25] d, Rp uniform in [2, 12] Earth radii, b uniform in [0, 0.8], random phase; trapezoid
profile with a 12 % ingress, diluted by the aperture flux fraction 0.80. Workers in parallel.
usage: inject_grid.py N_INJ N_PROC SEED
Output: results/inject_grid_317801367.json
"""
import json, sys, time, warnings
from multiprocessing import Pool
import numpy as np

warnings.filterwarnings("ignore")
PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"


def setup():
    from astropy.timeseries import BoxLeastSquares  # noqa: F401
    z = np.load(f"{PROJ}/results/system_lc_317801367.npz")
    eph = json.load(open(f"{PROJ}/results/ephem_317801367.json"))
    P_b, T0_b, T14_b = eph["P"], eph["T0_btjd"], 3.74 / 24
    T, F, S = z["t"], z["f"], z["s"]
    blk = (S >= 107) & (np.abs(((T - T0_b + 0.5 * P_b) % P_b) - 0.5 * P_b) > 0.75 * T14_b + 0.02)
    T, F = T[blk], F[blk]
    bi = np.floor(T / (10 / 1440)).astype(np.int64)
    _, inv = np.unique(bi, return_inverse=True)
    t10 = np.bincount(inv, T) / np.bincount(inv); f10 = np.bincount(inv, F) / np.bincount(inv)
    return t10, f10


T10, F10 = setup()
BASE = T10.max() - T10.min()
RS, RHO, FA = 1.30, 0.83 / 1.41, 0.80
DURS = np.array([1.5, 3.0, 5.0, 7.0]) / 24
FREQS = np.arange(1 / 33.0, 1 / 0.5, 0.5 * DURS.min() / BASE ** 2)


def one(args):
    from astropy.timeseries import BoxLeastSquares
    P, R, b, ph = args
    aR = 4.2 * P ** (2 / 3) * RHO ** (1 / 3)
    D = P / np.pi / aR * np.sqrt(1 - b ** 2)
    depth = (R / (RS * 109.1)) ** 2 * FA
    t0 = T10.min() + ph * P
    x = np.abs(((T10 - t0 + 0.5 * P) % P) - 0.5 * P)
    prof = np.clip((0.5 * D - x) / (0.12 * D), 0, 1)
    fi = F10 - depth * prof
    ntr_inj = int(np.sum([np.sum(np.abs(T10 - tt) < 0.5 * D) >= 3 for tt in t0 + P * np.arange(-1, int(BASE / P) + 2)]))
    bls = BoxLeastSquares(T10, fi)
    r = bls.power(1 / FREQS, DURS, objective="snr")
    sde = (r.power - np.median(r.power)) / np.std(r.power)
    best = None
    for j in np.argsort(-sde)[:50]:
        st = bls.compute_stats(r.period[j], r.duration[j], r.transit_time[j])
        ntr = int(np.sum([np.sum(np.abs(T10 - tt) < 0.5 * r.duration[j]) >= 3 for tt in st["transit_times"]]))
        if ntr >= 3:
            best = (float(r.period[j]), float(sde[j])); break
    hit = bool(best and best[1] >= 7 and any(abs(best[0] / (P * k) - 1) < 0.01 for k in (0.5, 1, 2)))
    return dict(P=P, Rp=R, b=b, depth_ppm=depth * 1e6, dur_h=D * 24, n_tr_data=ntr_inj, best=best, recovered=hit)


if __name__ == "__main__":
    N, NP, SEED = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    rng = np.random.default_rng(SEED)
    jobs = list(zip(10 ** rng.uniform(0, np.log10(25), N), rng.uniform(2, 12, N), rng.uniform(0, 0.8, N), rng.uniform(0, 1, N)))
    t0 = time.time()
    with Pool(NP) as pool:
        res = []
        for k, r in enumerate(pool.imap_unordered(one, jobs)):
            res.append(r)
            if (k + 1) % 20 == 0:
                print(f"{k + 1}/{N} done, {time.time() - t0:.0f} s", flush=True)
    out = f"{PROJ}/results/inject_grid_317801367_s{SEED}.json"
    json.dump(dict(n=N, seed=SEED, n_freq=int(len(FREQS)), base_d=float(BASE), n_points=int(len(T10)), runs=res), open(out, "w"), indent=1)
    print("written", out, f"{time.time() - t0:.0f} s")
