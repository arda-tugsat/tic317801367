"""Discovery figure + individual transit times for TIC 317801367.

python discovery_fig.py   (run with .venv312: batman)
Panels: per-year folded transits (SPOC 2-min F-star aperture S6/S33/S107/S108; QLP FFI S87/S98),
O-C diagram of individual transit mid-times (template = global batman fit), per-event depth.
Writes results/ttimes_317801367.csv, figures/discovery_317801367.png
"""
import glob
import json
import sys
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import batman
import lightkurve as lk
from wotan import flatten

sys.path.insert(0, r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/src")
import search  # noqa: E402

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
CACHE = r"C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache"
fit = json.load(open(f"{PROJ}/results/fitF_317801367.json"))
P, T0 = fit["P"][1], fit["T0_btjd"][1]
k, b, aR = fit["k"][1], fit["b"][1], fit["aR"][1]
inc = np.degrees(np.arccos(b / aR))
D = fit["T14_h"][1] / 24


def model(tt, tc, scale=1.0, exp=2 / 1440):
    pm = batman.TransitParams()
    pm.t0, pm.per, pm.rp, pm.a, pm.inc, pm.ecc, pm.w = tc, P, k, aR, inc, 0.0, 90.0
    pm.u, pm.limb_dark = [0.22, 0.31], "quadratic"
    m = batman.TransitModel(pm, tt, supersample_factor=max(1, int(exp * 1440 / 2)), exp_time=exp).light_curve(pm)
    return 1 - scale * (1 - m)


# --- data sets: (label, t, f, cadence_days)
sets = []
for fn in sorted(glob.glob(f"{PROJ}/results/apA_317801367_s*.npz")):
    z = np.load(fn); ok = np.isfinite(z["f"])
    sec = int(fn.split("_s")[-1].split(".")[0])
    sets.append((f"S{sec} SPOC 2-min", z["t"][ok], 1 - (1 - z["f"][ok]) / float(z["fracA"]), 2 / 1440, sec))
sr = lk.search_lightcurve("TIC 317801367", mission="TESS", author="QLP")
for i in range(len(sr)):
    lc = sr[i].download(download_dir=CACHE, quality_bitmask="default").remove_nans().normalize()
    sec = int(lc.meta.get("SECTOR"))
    if sec not in (87, 98):
        continue
    t, f = lc.time.value, lc.flux.value
    f, _ = search.remove_rotation(t, f)
    fl = flatten(t, f, method="biweight", window_length=0.75, break_tolerance=0.4)
    ok = np.isfinite(fl)
    sets.append((f"S{sec} QLP FFI 200-s", t[ok], fl[ok], np.median(np.diff(t)), sec))
sets.sort(key=lambda x: x[4])

# --- individual transit times: grid in tc, linear depth scale, chi2 minimum
rows = []
for lab, t, f, cad, sec in sets:
    sig = 1.4826 * np.median(np.abs(f - np.median(f)))
    n0, n1 = int(np.floor((t.min() - T0) / P)), int(np.ceil((t.max() - T0) / P))
    for n in range(n0, n1 + 1):
        tc0 = T0 + n * P
        w = np.abs(t - tc0) < 0.45
        inn = np.abs(t - tc0) < 0.5 * D
        if inn.sum() * cad < 0.6 * D or w.sum() < 20:   # require >=60% in-transit coverage
            continue
        grid = tc0 + np.linspace(-0.06, 0.06, 241)
        chi = []
        for tc in grid:
            m = 1 - model(t[w], tc, 1.0, cad)
            s = np.sum(m * (1 - f[w])) / np.sum(m * m)   # best depth scale for this tc
            chi.append((np.sum((f[w] - (1 - s * m)) ** 2) / sig ** 2, s))
        chi2 = np.array([c for c, _ in chi]); j = int(np.argmin(chi2))
        # 1-sigma from delta-chi2 = 1
        okj = np.where(chi2 <= chi2[j] + 1)[0]
        err = 0.5 * (grid[okj.max()] - grid[okj.min()]) if len(okj) > 1 else 0.0025
        null = np.sum((f[w] - 1) ** 2) / sig ** 2
        rows.append(dict(set=lab, sector=sec, epoch=n, tc=float(grid[j]), tc_err=float(max(err, 0.0005)),
                         oc_min=float((grid[j] - tc0) * 1440), depth_scale=float(chi[j][1]), dchi2_vs_flat=float(null - chi2[j])))
import pandas as pd  # noqa: E402

tt = pd.DataFrame(rows)
tt.to_csv(f"{PROJ}/results/ttimes_317801367.csv", index=False)
print(tt.to_string(index=False))
# linear ephemeris refit on the individual times (weighted)
good = (tt.dchi2_vs_flat > 9).values
ep, tcs, ers = tt.epoch.values[good].astype(float), tt.tc.values[good], tt.tc_err.values[good]
A = np.vstack([np.ones(good.sum()), ep]).T
W = 1 / ers ** 2
cov = np.linalg.inv(A.T @ (A * W[:, None]))
sol = cov @ (A.T @ (W * tcs))
res = tcs - A @ sol
if np.sum(res ** 2 * W) / max(good.sum() - 2, 1) > 1:   # inflate errors for red noise / underestimated QLP timing
    cov = cov * np.sum(res ** 2 * W) / max(good.sum() - 2, 1)
chi2r = float(np.sum(res ** 2 * W) / max(good.sum() - 2, 1))
eph = dict(T0_btjd=float(sol[0]), T0_err=float(np.sqrt(cov[0, 0])), P=float(sol[1]), P_err=float(np.sqrt(cov[1, 1])),
           n_events=int(good.sum()), chi2_red=chi2r, span_years=float((tt.tc.max() - tt.tc.min()) / 365.25))
print("linear ephemeris from individual events:", eph)
json.dump(eph, open(f"{PROJ}/results/ephem_317801367.json", "w"), indent=1)

# --- figure
fig = plt.figure(figsize=(15, 9))
gs = fig.add_gridspec(2, len(sets))
for i, (lab, t, f, cad, sec) in enumerate(sets):
    a = fig.add_subplot(gs[0, i])
    ph = (((t - sol[0] + 0.5 * sol[1]) % sol[1]) - 0.5 * sol[1]) * 24
    m = np.abs(ph) < 8
    a.plot(ph[m], f[m], ".", color="0.8", ms=1.5)
    bw = max(0.25, cad * 24 * 1.01)
    bins = np.arange(-8, 8 + bw, bw); kk = np.digitize(ph[m], bins)
    yb = [np.mean(f[m][kk == j]) if np.sum(kk == j) > 2 else np.nan for j in range(1, len(bins))]
    a.plot(0.5 * (bins[1:] + bins[:-1]), yb, "k.", ms=5)
    tm = np.linspace(-8, 8, 800) / 24 + sol[0]
    a.plot((tm - sol[0]) * 24, model(tm, sol[0], 1.0, cad), "r-", lw=1.5)
    a.set_ylim(0.975, 1.012); a.set_title(lab, fontsize=9); a.set_xlabel("h from mid-transit", fontsize=8)
    if i:
        a.set_yticklabels([])
a = fig.add_subplot(gs[1, : len(sets) // 2])
g = tt[good]
a.errorbar(g.epoch, (g.tc - (sol[0] + sol[1] * g.epoch)) * 1440, yerr=g.tc_err * 1440, fmt="o", color="k")
a.axhline(0, color="r"); a.set_xlabel("epoch (orbits since 2018-12)"); a.set_ylabel("O - C [min]")
a.set_title(f"{good.sum()} individual transits, 2018-2026: P = {sol[1]:.6f} +- {np.sqrt(cov[1,1]):.6f} d, chi2_red = {chi2r:.2f}", fontsize=9)
a = fig.add_subplot(gs[1, len(sets) // 2:])
a.errorbar(g.epoch, g.depth_scale * k ** 2 * 1e6, fmt="s", color="C0")
a.axhline(k ** 2 * 1e6, color="r"); a.set_xlabel("epoch"); a.set_ylabel("transit depth [ppm] (dilution corrected)")
a.set_title("per-transit depth (SPOC: F-star aperture undiluted; QLP: QLP-deblended)", fontsize=9)
fig.suptitle("TIC 317801367 (Gaia DR3 2991678303464551808): transiting giant-planet candidate, P = 11.6245 d, Rp = 1.36 RJ", fontsize=12)
fig.tight_layout(); fig.savefig(f"{PROJ}/figures/discovery_317801367.png", dpi=110)
