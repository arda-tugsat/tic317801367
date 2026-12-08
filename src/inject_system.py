"""Injection-recovery on the real TIC 317801367 light curve (2026 block S107-S110, planet b masked).
Validates the analytic detection limits in system_search.py.
Recovered = best BLS peak (>= 3 transits with data) within 1 % of P_inj (or 0.5x/2x) AND SDE >= 7.
"""
import json
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
from astropy.timeseries import BoxLeastSquares

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
z = np.load(f"{PROJ}/results/system_lc_317801367.npz")
eph = json.load(open(f"{PROJ}/results/ephem_317801367.json"))
P_b, T0_b, T14_b = eph["P"], eph["T0_btjd"], 3.74 / 24
T, F, S = z["t"], z["f"], z["s"]
blk = (S >= 107) & (np.abs(((T - T0_b + 0.5 * P_b) % P_b) - 0.5 * P_b) > 0.75 * T14_b + 0.02)
T, F = T[blk], F[blk]
bi = np.floor(T / (10 / 1440)).astype(np.int64)
u, inv = np.unique(bi, return_inverse=True)
t10 = np.bincount(inv, T) / np.bincount(inv); f10 = np.bincount(inv, F) / np.bincount(inv)
base = t10.max() - t10.min()
RS, RHO = 1.30, 0.83 / 1.41
fA = 0.80
durs = np.array([1.5, 3.0, 5.0, 7.0]) / 24
freqs = np.arange(1 / 33.0, 1 / 0.5, 0.5 * durs.min() / base ** 2)
rng = np.random.default_rng(42)
grid_P = [float(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [3.0, 8.0, 15.0, 25.0]
grid_R = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [3.0, 4.0, 5.0, 6.5]
res = []
for P in grid_P:
    for R in grid_R:
        aR = 4.2 * P ** (2 / 3) * RHO ** (1 / 3)
        b = rng.uniform(0, 0.7)
        D = P / np.pi / aR * np.sqrt(1 - b ** 2)
        depth = (R / (RS * 109.1)) ** 2 * fA
        t0 = t10.min() + rng.uniform(0, P)
        x = np.abs(((t10 - t0 + 0.5 * P) % P) - 0.5 * P)
        ing = 0.12 * D
        prof = np.clip((0.5 * D - x) / ing, 0, 1)
        fi = f10 - depth * prof
        bls = BoxLeastSquares(t10, fi)
        r = bls.power(1 / freqs, durs, objective="snr")
        sde = (r.power - np.median(r.power)) / np.std(r.power)
        hit = False; best = None
        for j in np.argsort(-sde)[:50]:
            st = bls.compute_stats(r.period[j], r.duration[j], r.transit_time[j])
            ntr = int(np.sum([np.sum(np.abs(t10 - tt) < 0.5 * r.duration[j]) >= 3 for tt in st["transit_times"]]))
            if ntr >= 3:
                best = (float(r.period[j]), float(sde[j])); break
        if best:
            hit = best[1] >= 7 and any(abs(best[0] / (P * k) - 1) < 0.01 for k in (0.5, 1, 2))
        res.append(dict(P=P, Rp=R, depth_ppm=depth * 1e6, dur_h=D * 24, b=b, best=best, recovered=hit))
        print(f"P={P:5.1f} d Rp={R:4.1f} Re depth {depth*1e6:5.0f} ppm dur {D*24:4.1f} h -> best {best[0]:.3f} d SDE {best[1]:.1f}  "
              f"{'RECOVERED' if hit else 'missed'}", flush=True)
json.dump(res, open(f"{PROJ}/results/inject_system_317801367.json", "w"), indent=1)
for R in grid_R:
    print(f"Rp={R} Re: recovered {sum(x['recovered'] for x in res if x['Rp']==R)}/{sum(1 for x in res if x['Rp']==R)}")
