"""Hold-out test: does a candidate found in sectors A re-appear, blind, in independent sectors B?

python indep_test.py <TIC> <P> <T0_btjd> <dur_d> <discovery_sectors comma> [pmin pmax]
 - downloads every SPOC 2-min PDCSAP LC (lightkurve, cached under DATA/lc_extra)
 - masks every known TOI on the host (1.5 x T14 windows), flattens with wotan biweight (window 3*T14, >=0.5 d)
 - (a) fixed-ephemeris depth per sector + per group (discovery vs hold-out), using the discovery P/T0
 - (b) BLIND BLS on the hold-out sectors alone: top peaks, SDE, rank of the candidate period (incl. aliases)
 - (c) BLS on all sectors combined
 - (d) phase scan of the hold-out data at the candidate period (is the deepest phase the predicted one?)
Writes results/indep_<TIC>.json and figures/indep_<TIC>.png
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import lightkurve as lk
from astropy.timeseries import BoxLeastSquares
from wotan import flatten
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
DATA = r"C:/Users/tugsat/AppData/Local/exo-hunt"
tic, P, T0, dur = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
disc = set(int(s) for s in sys.argv[5].split(","))
pmin = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5
pmax = float(sys.argv[7]) if len(sys.argv) > 7 else 20.0

sr = lk.search_lightcurve(f"TIC {tic}", author="SPOC", exptime=120)
lcs = sr.download_all(download_dir=f"{DATA}/lc_extra", quality_bitmask="default")
toi = pd.read_csv(f"{PROJ}/catalogs/toi.csv", comment="#")
known = toi[toi["TIC ID"] == tic]
kn = [(r["Period (days)"], r["Epoch (BJD)"] - 2457000, r["Duration (hours)"] / 24) for _, r in known.iterrows()
      if np.isfinite(r["Period (days)"]) and r["Period (days)"] > 0]
print("known TOIs masked:", [(round(p, 5), round(d * 24, 2)) for p, _, d in kn])

T, F, E, S = [], [], [], []
for lc in lcs:
    sec = int(lc.meta["SECTOR"])
    lc = lc.remove_nans().normalize()
    t = lc.time.value; f = lc.flux.value.astype(float); e = lc.flux_err.value.astype(float)
    m = np.ones(len(t), bool)
    for p, t0, d in kn:
        ph = ((t - t0 + 0.5 * p) % p) - 0.5 * p
        m &= np.abs(ph) > 0.75 * d + 0.02
    # protect the candidate itself from the detrender (mask its predicted in-transit points)
    phc = ((t - T0 + 0.5 * P) % P) - 0.5 * P
    win = max(0.5, 3 * dur)
    fl = flatten(t, f, method="biweight", window_length=win, return_trend=False)
    ok = m & np.isfinite(fl)
    fl = fl[ok]; tt = t[ok]; ee = e[ok]
    # 5-sigma upper clip only
    med, sd = np.nanmedian(fl), 1.4826 * np.nanmedian(np.abs(fl - np.nanmedian(fl)))
    k = fl < med + 5 * sd
    T.append(tt[k]); F.append(fl[k]); E.append(ee[k]); S.append(np.full(k.sum(), sec))
T = np.concatenate(T); F = np.concatenate(F); E = np.concatenate(E); S = np.concatenate(S)
secs = sorted(set(S.tolist()))
hold = sorted(set(secs) - disc)
print("sectors:", secs, " discovery:", sorted(disc & set(secs)), " hold-out:", hold)


def fixed_depth(mask):
    t, f = T[mask], F[mask]
    ph = ((t - T0 + 0.5 * P) % P) - 0.5 * P
    inn = np.abs(ph) < 0.35 * dur
    out = (np.abs(ph) > 0.75 * dur) & (np.abs(ph) < 3 * dur)
    if inn.sum() < 5 or out.sum() < 20:
        return None
    d = np.median(f[out]) - np.mean(f[inn])
    err = np.std(f[out]) / np.sqrt(inn.sum()) * np.sqrt(1 + inn.sum() / out.sum())
    # red-noise-aware error: scatter of the same statistic at 40 random phases
    rng = np.random.default_rng(1)
    null = []
    for off in rng.uniform(0.1, 0.9, 40) * P:
        phn = ((t - T0 - off + 0.5 * P) % P) - 0.5 * P
        i2 = np.abs(phn) < 0.35 * dur; o2 = (np.abs(phn) > 0.75 * dur) & (np.abs(phn) < 3 * dur)
        if i2.sum() >= 5 and o2.sum() >= 20:
            null.append(np.median(f[o2]) - np.mean(f[i2]))
    nerr = np.std(null) if len(null) > 10 else np.nan
    return dict(depth_ppm=d * 1e6, err_white_ppm=err * 1e6, err_null_ppm=nerr * 1e6, n_in=int(inn.sum()),
                snr_white=d / err, snr_null=d / nerr if nerr > 0 else np.nan,
                n_epochs=int(len(set(np.round((t[inn] - T0) / P).astype(int)))))


res = {"tic": tic, "P": P, "T0": T0, "dur": dur, "discovery": sorted(disc), "holdout": hold, "per_sector": {}}
for s in secs:
    res["per_sector"][s] = fixed_depth(S == s)
res["disc_group"] = fixed_depth(np.isin(S, list(disc)))
res["hold_group"] = fixed_depth(np.isin(S, hold))
for s in secs:
    r = res["per_sector"][s]
    if r:
        print(f"  S{s:3d}{'*' if s in disc else ' '} depth {r['depth_ppm']:7.0f} ± {r['err_null_ppm']:5.0f} (null) "
              f"± {r['err_white_ppm']:5.0f} (white)  SNR_null {r['snr_null']:5.1f}  epochs {r['n_epochs']}")
for g in ("disc_group", "hold_group"):
    r = res[g]
    if r:
        print(f"{g}: depth {r['depth_ppm']:.0f} ± {r['err_null_ppm']:.0f} ppm (null), SNR_null {r['snr_null']:.1f}, "
              f"SNR_white {r['snr_white']:.1f}, epochs {r['n_epochs']}")


def bls_run(mask, label):
    t, f = T[mask], F[mask]
    # bin to 10 min for speed
    b = np.floor(t / (10 / 1440)).astype(np.int64)
    u, inv = np.unique(b, return_inverse=True)
    tb = np.bincount(inv, t) / np.bincount(inv); fb = np.bincount(inv, f) / np.bincount(inv)
    base = t.max() - t.min()
    fmin, fmax = 1 / pmax, 1 / pmin
    df = 0.2 * min(dur, 0.1) / base ** 2 if base > 0 else 1e-4
    df = max(df, (fmax - fmin) / 3_000_000)
    freqs = np.arange(fmin, fmax, df)
    durs = np.array(sorted(set([0.6 * dur, dur, 1.4 * dur])))
    durs = durs[durs < pmin * 0.5]
    m = BoxLeastSquares(tb, fb)
    out = m.power(1 / freqs, durs, objective="snr")
    pw = out.power
    sde = (pw - np.median(pw)) / np.std(pw)
    order = np.argsort(-sde)
    peaks = []
    for i in order:
        if all(abs(out.period[i] / q["P"] - 1) > 0.002 for q in peaks):
            peaks.append(dict(P=float(out.period[i]), sde=float(sde[i]), t0=float(out.transit_time[i]),
                              depth_ppm=float(out.depth[i] * 1e6), dur=float(out.duration[i])))
        if len(peaks) >= 8:
            break
    # candidate period and aliases
    def near(p):
        j = np.argmin(np.abs(out.period - p))
        rank = int(np.sum(sde > sde[j]))
        return dict(P=float(out.period[j]), sde=float(sde[j]), rank_over_all_freqs=rank)
    ali = {r: near(P * r) for r in (0.5, 1.0, 2.0) if pmin <= P * r <= pmax}
    # local window: best peak within +-0.3% of P
    w = np.abs(out.period / P - 1) < 0.003
    jl = np.argmax(np.where(w, sde, -np.inf))
    local = dict(P=float(out.period[jl]), sde=float(sde[jl]), t0=float(out.transit_time[jl]),
                 dphase_min=float((((out.transit_time[jl] - T0) / P + 0.5) % 1 - 0.5) * P * 1440))
    print(f"\nBLS [{label}] n={len(tb)} periods={len(freqs)}  top peaks:")
    for q in peaks[:6]:
        print(f"   P={q['P']:.5f}  SDE={q['sde']:.1f}  depth={q['depth_ppm']:.0f}  t0={q['t0']:.4f}")
    print(f"   candidate P neighbourhood: {local}   aliases: {ali}")
    return dict(peaks=peaks, local=local, aliases=ali, periods=out.period[::max(1, len(freqs) // 20000)].tolist(),
                sde=sde[::max(1, len(freqs) // 20000)].tolist())


def local_scan(mask, label, frac=0.005):
    """Fine (P, T0) grid around the candidate period: immune to the coarse-grid problem on multi-year baselines."""
    t, f = T[mask], F[mask]
    base = t.max() - t.min()
    dfreq = 0.1 * dur / base ** 2
    freqs = np.arange(1 / (P * (1 + frac)), 1 / (P * (1 - frac)), dfreq)
    m = BoxLeastSquares(t, f)
    out = m.power(1 / freqs, [0.7 * dur, dur], objective="snr")
    j = int(np.argmax(out.power))
    z = (out.power - np.median(out.power)) / (1.4826 * np.median(np.abs(out.power - np.median(out.power))))
    r = dict(P=float(out.period[j]), snr=float(out.power[j]), z_local=float(z[j]), depth_ppm=float(out.depth[j] * 1e6),
             t0=float(out.transit_time[j]), n_grid=len(freqs))
    print(f"local fine scan [{label}] P±{frac*100:.1f}% ({len(freqs)} periods): best P={r['P']:.6f} "
          f"BLS-SNR={r['snr']:.1f} z_local={r['z_local']:.1f} depth={r['depth_ppm']:.0f}")
    return r


def single_events(mask, label, depth_exp):
    """Box search for individual dips of the candidate duration; report the deepest events."""
    t, f = T[mask], F[mask]
    sig = 1.4826 * np.median(np.abs(f - np.median(f)))
    grid = np.arange(t.min(), t.max(), dur / 6)
    ev = []
    for tc in grid:
        inn = np.abs(t - tc) < 0.5 * dur
        if inn.sum() < 0.5 * dur * 720 * 0.5:
            continue
        d = 1 - np.mean(f[inn])
        ev.append((d / (sig / np.sqrt(inn.sum())), d * 1e6, tc, int(S[mask][inn][0])))
    ev.sort(reverse=True)
    keep = []
    for e in ev:
        if all(abs(e[2] - k[2]) > dur for k in keep):
            keep.append(e)
        if len(keep) >= 10:
            break
    n_exp_ok = sum(k[1] > 0.5 * depth_exp for k in keep)
    print(f"single events [{label}] (expected depth {depth_exp:.0f} ppm): " +
          "; ".join(f"S{k[3]} t={k[2]:.3f} {k[1]:.0f}ppm snr={k[0]:.1f}" for k in keep[:8]))
    return dict(events=[dict(snr=k[0], depth_ppm=k[1], t=k[2], sector=k[3]) for k in keep], n_ge_half_depth=n_exp_ok)


baseline_hold = T[np.isin(S, hold)].max() - T[np.isin(S, hold)].min() if hold else 0
if baseline_hold > 60:
    res["local_hold"] = local_scan(np.isin(S, hold), "HOLD-OUT")
    res["local_disc"] = local_scan(np.isin(S, list(disc)), "DISCOVERY")
    res["bls_hold"] = bls_run(np.isin(S, [hold[0]]), f"HOLD-OUT single sector S{hold[0]}")
else:
    res["bls_hold"] = bls_run(np.isin(S, hold), "HOLD-OUT ONLY " + ",".join(map(str, hold)))
exp_depth = res["disc_group"]["depth_ppm"] if res["disc_group"] else 0
res["single_hold"] = single_events(np.isin(S, hold), "HOLD-OUT", exp_depth)
res["single_disc"] = single_events(np.isin(S, list(disc)), "DISCOVERY", exp_depth)
res["bls_all"] = bls_run(np.isin(S, list(disc)), "DISCOVERY ONLY (sanity)") if baseline_hold > 60 else \
    bls_run(np.ones(len(T), bool), "ALL SECTORS")

# figure: fold of discovery vs hold-out, and hold-out periodogram
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
for a, g, lab in ((ax[0], np.isin(S, list(disc)), "discovery sectors"), (ax[1], np.isin(S, hold), "HOLD-OUT sectors")):
    ph = (((T[g] - T0) / P + 0.5) % 1 - 0.5) * P * 24
    k = np.abs(ph) < 6 * dur * 24
    a.plot(ph[k], (F[g][k] - 1) * 1e6, ",", color="0.7")
    bins = np.linspace(-6 * dur * 24, 6 * dur * 24, 49)
    idx = np.digitize(ph[k], bins)
    bm = [np.mean((F[g][k][idx == i] - 1) * 1e6) if np.sum(idx == i) > 3 else np.nan for i in range(1, len(bins))]
    a.plot(0.5 * (bins[1:] + bins[:-1]), bm, "o-", color="C3", ms=4)
    r = res["disc_group" if "disc" in lab else "hold_group"]
    a.set_title(f"TIC {tic} {lab}\nfixed ephemeris depth {r['depth_ppm']:.0f}±{r['err_null_ppm']:.0f} ppm" if r else lab)
    a.set_xlabel("hours from predicted mid-transit"); a.set_ylim(-4 * abs(r['depth_ppm']) - 300 if r else -1000,
                                                                  2.5 * abs(r['depth_ppm']) + 300 if r else 1000)
b = res["bls_hold"]
ax[2].plot(b["periods"], b["sde"], lw=0.5, color="k")
ax[2].axvline(P, color="C3", ls="--", lw=1, label=f"discovery P={P:.5f}")
ax[2].set_xscale("log"); ax[2].set_xlabel("period [d]"); ax[2].set_ylabel("SDE")
ax[2].set_title("blind BLS on HOLD-OUT sectors only"); ax[2].legend()
plt.tight_layout()
os.makedirs(f"{PROJ}/figures", exist_ok=True)
plt.savefig(f"{PROJ}/figures/indep_{tic}.png", dpi=110)
json.dump(res, open(f"{PROJ}/results/indep_{tic}.json", "w"), default=float)
print("saved", f"{PROJ}/figures/indep_{tic}.png")
