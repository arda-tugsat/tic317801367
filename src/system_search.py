"""Search the TIC 317801367 system for additional transiting planets.

Photometry of the F star (host):
  2-min custom F-star apertures from the M-dwarf TPFs (results/apA_317801367_s{6,33,107,108}.npz)
  200-s TESScut FFI apertures built here for S87, S98, S109, S110 (S109/S110 = new, Oct-Nov 2026)
Steps
  1 remove the neighbour M dwarf's 0.45-d spot signal leaking into the aperture (per-segment phase-folded model)
  2 wotan biweight (1.0 d), clip flares (+3.5 sigma)
  3 BLIND test of planet b in S109/S110 (predicted epochs from results/ephem_317801367.json)
  4 mask b, BLS over the contiguous 2026 block (S107-S110), iterate; single-event scan of ALL data
  5 red-noise detection limits (minimum detectable radius vs period)
Writes results/system_317801367.json, figures/system_317801367.png
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import lightkurve as lk
from astropy.timeseries import BoxLeastSquares, LombScargle
from wotan import flatten
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
CACHE = r"C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache"
eph = json.load(open(f"{PROJ}/results/ephem_317801367.json"))
fit = json.load(open(f"{PROJ}/results/fitF_317801367.json"))
P_b, T0_b, sP, sT0 = eph["P"], eph["T0_btjd"], eph["P_err"], eph["T0_err"]
T14_b = fit["T14_h"][1] / 24
RAF, DECF = 89.1957802, -17.2489311
RAM, DECM = 89.19241, -17.25420  # TIC 317801371 (M dwarf, 21")
RS, RHO_SUN = 1.30, 0.83 / 1.41  # host radius [Rsun], density [solar]
out = {"sectors": {}}


def rot_clean(t, f, prot_guess=0.4518):
    """Subtract the neighbour's spot modulation: refine P_rot near 0.45 d, fold per ~orbit segment, 60-bin median."""
    ok = np.isfinite(f)
    freq = np.linspace(1 / 0.47, 1 / 0.43, 4000)
    pw = LombScargle(t[ok], f[ok]).power(freq)
    prot = 1 / freq[np.argmax(pw)]
    model = np.zeros_like(f)
    seg = np.r_[0, np.where(np.diff(t) > 0.5)[0] + 1, len(t)]
    for a, b in zip(seg[:-1], seg[1:]):
        # sub-segments of <= 4 d so the spot pattern can evolve
        edges = np.arange(t[a], t[b - 1] + 4, 4.0)
        for e0, e1 in zip(edges[:-1], edges[1:]):
            m = (t >= e0) & (t < e1)
            m[:a] = False; m[b:] = False
            if m.sum() < 50:
                continue
            ph = ((t[m] / prot) % 1 * 60).astype(int)
            med = np.array([np.nanmedian(f[m][ph == k]) if np.any(ph == k) else np.nan for k in range(60)])
            med = np.where(np.isfinite(med), med, np.nanmedian(f[m]))
            model[m] = med[ph] - np.nanmedian(f[m])
    return f - model, prot, float(np.nanstd(model))


def tesscut_lc(sector):
    tpf = lk.search_tesscut("TIC 317801367", sector=sector).download(cutout_size=11, download_dir=CACHE,
                                                                     quality_bitmask="hard")
    F = tpf.flux.value.astype(float); t = tpf.time.value
    ok = np.isfinite(t) & np.all(np.isfinite(F.reshape(len(t), -1)), axis=1)
    t, F = t[ok], F[ok]
    ny, nx = F.shape[1:]
    yy, xx = np.mgrid[0:ny, 0:nx]
    cf, rf = [float(np.atleast_1d(v)[0]) for v in tpf.wcs.world_to_pixel_values(RAF, DECF)]
    cm, rm = [float(np.atleast_1d(v)[0]) for v in tpf.wcs.world_to_pixel_values(RAM, DECM)]
    dF = np.hypot(xx - cf, yy - rf); dM = np.hypot(xx - cm, yy - rm)
    ap = (dF < 1.05) & (dF < dM)
    bk = (dF > 3.5) & (dM > 3.5)
    bkg = np.median(F[:, bk], axis=1)
    flux = (F[:, ap] - bkg[:, None]).sum(1)
    return t, flux / np.nanmedian(flux), int(ap.sum())


T, Fl, S = [], [], []
for s in (6, 33, 107, 108):
    z = np.load(f"{PROJ}/results/apA_{317801367}_s{s}.npz")
    t, f = z["t"], z["f"]
    ok = np.isfinite(f) & np.isfinite(t)
    t, f = t[ok], f[ok] / np.nanmedian(f[ok])
    f2, prot, amp = rot_clean(t, f)
    T.append(t); Fl.append(f2); S.append(np.full(len(t), s))
    out["sectors"][s] = dict(src="2-min custom F-star aperture", n=int(len(t)), prot=prot, rot_amp_removed=amp)
for s in (87, 98, 109, 110):
    try:
        t, f, nap = tesscut_lc(s)
    except Exception as e:
        print("TESScut S%d failed: %r" % (s, e)); continue
    f2, prot, amp = rot_clean(t, f)
    T.append(t); Fl.append(f2); S.append(np.full(len(t), s))
    out["sectors"][s] = dict(src=f"200-s TESScut FFI aperture ({nap} px)", n=int(len(t)), prot=prot, rot_amp_removed=amp)
T = np.concatenate(T); Fl = np.concatenate(Fl); S = np.concatenate(S)
o = np.argsort(T); T, Fl, S = T[o], Fl[o], S[o]

# detrend per sector, flare clip
FD = np.full_like(Fl, np.nan)
for s in np.unique(S):
    m = S == s
    FD[m] = flatten(T[m], Fl[m], method="biweight", window_length=1.0, return_trend=False)
good = np.isfinite(FD)
T, FD, S = T[good], FD[good], S[good]
for s in np.unique(S):
    m = S == s
    sd = 1.4826 * np.nanmedian(np.abs(FD[m] - np.nanmedian(FD[m])))
    bad = m & (FD > np.nanmedian(FD[m]) + 3.5 * sd)
    FD[bad] = np.nan
    # negative clip at -8 sigma: nothing in this system dims >1.2 %, so single points that deep are pointing /
    # momentum-dump artefacts (e.g. the 9.3 % S110 'dip' at BTJD 4360.25, where the M dwarf dips simultaneously)
    bad2 = m & (FD < np.nanmedian(FD[m]) - 8 * sd)  # nanmedian: the flare clip above already inserted NaNs
    FD[bad2] = np.nan
good = np.isfinite(FD); T, FD, S = T[good], FD[good], S[good]
np.savez(f"{PROJ}/results/system_lc_317801367.npz", t=T, f=FD, s=S)
for s in np.unique(S):
    m = S == s
    out["sectors"][int(s)]["rms_ppm"] = float(1e6 * 1.4826 * np.nanmedian(np.abs(FD[m] - np.nanmedian(FD[m]))))
    out["sectors"][int(s)]["span"] = [float(T[m].min()), float(T[m].max())]
print("sectors:", {k: (v["src"][:22], v["n"], round(v.get("rms_ppm", 0)), round(v["prot"], 4)) for k, v in out["sectors"].items()})

# ---- 3. blind test of planet b in the new sectors
print("\nBLIND TEST of b (ephemeris fixed from 2018-2026 data, before S109/S110 were used):")
blind = []
nmin, nmax = int(np.floor((T.min() - T0_b) / P_b)), int(np.ceil((T.max() - T0_b) / P_b))
for n in range(nmin, nmax + 1):
    tc = T0_b + n * P_b
    w = np.abs(T - tc) < 3 * T14_b
    if w.sum() < 30:
        continue
    sec = int(np.median(S[w]))
    inn = np.abs(T - tc) < 0.35 * T14_b
    oot = w & (np.abs(T - tc) > 0.6 * T14_b)
    if inn.sum() < 5:
        continue
    depth = 1 - np.mean(FD[inn]) / np.median(FD[oot])
    err = np.std(FD[oot]) / np.sqrt(inn.sum())
    # timing: chi2 scan of a trapezoid template (depth free) over +-90 min
    shifts = np.linspace(-0.0625, 0.0625, 251)
    chi = []
    tw, fw = T[w], FD[w]
    for dt in shifts:
        x = np.abs(tw - tc - dt)
        tmpl = np.clip((0.5 * T14_b - x) / (0.12 * T14_b), 0, 1)
        A = np.vstack([np.ones_like(tmpl), -tmpl]).T
        c, *_ = np.linalg.lstsq(A, fw, rcond=None)
        chi.append(np.sum((fw - A @ c) ** 2))
    chi = np.array(chi) / np.std(FD[oot]) ** 2
    j = int(np.argmin(chi))
    ok1 = chi < chi[j] + 1
    tim_err = 0.5 * (shifts[ok1].max() - shifts[ok1].min()) * 1440
    pred_err = np.sqrt(sT0 ** 2 + (n * sP) ** 2) * 1440
    rec = dict(epoch=n, sector=sec, tc_pred=tc, depth_ppm=depth * 1e6, depth_err_ppm=err * 1e6,
               oc_min=float(shifts[j] * 1440), oc_err_min=float(tim_err), pred_err_min=float(pred_err))
    blind.append(rec)
    tag = "NEW" if sec in (109, 110) else ""
    print(f"  E{n:3d} S{sec:3d} {tag:3s} depth {depth*1e6:7.0f} ± {err*1e6:4.0f} ppm   O-C {shifts[j]*1440:+6.1f} ± {tim_err:4.1f} min (prediction ±{pred_err:.0f})")
out["b_events"] = blind

# ---- 4. mask b and search
mask_b = np.abs(((T - T0_b + 0.5 * P_b) % P_b) - 0.5 * P_b) < 0.75 * T14_b + 0.02
Tm, Fm, Sm = T[~mask_b], FD[~mask_b], S[~mask_b]
blk = Sm >= 107
tb, fb = Tm[blk], Fm[blk]
# 10-min bins
bi = np.floor(tb / (10 / 1440)).astype(np.int64)
u, inv = np.unique(bi, return_inverse=True)
tb10 = np.bincount(inv, tb) / np.bincount(inv); fb10 = np.bincount(inv, fb) / np.bincount(inv)
base = tb10.max() - tb10.min()
print(f"\n2026 block S107-S110: {len(tb10)} 10-min bins over {base:.1f} d")
durs = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 5.5, 7.0]) / 24
res_bls = []
fwork = fb10.copy()
for it in range(3):
    fmin, fmax = 1 / 33.0, 1 / 0.5  # P <= 33 d -> >= 3 transits in the ~100-d block; longer = single-event scan
    df = 0.25 * durs.min() / base ** 2
    freqs = np.arange(fmin, fmax, df)
    bls = BoxLeastSquares(tb10, fwork)
    r = bls.power(1 / freqs, durs, objective="snr")
    pw = r.power
    sde = (pw - np.median(pw)) / np.std(pw)
    # best peak that is supported by >= 3 transits with data (single-event peaks are artefact-prone)
    for j in np.argsort(-sde)[:200]:
        st = bls.compute_stats(r.period[j], r.duration[j], r.transit_time[j])
        tts = np.array(st["transit_times"])
        ntr = int(np.sum([np.sum(np.abs(tb10 - x) < 0.5 * r.duration[j]) >= 3 for x in tts]))
        if ntr >= 3:
            break
    j = int(j)
    rec = dict(iter=it, P=float(r.period[j]), t0=float(r.transit_time[j]), dur_h=float(r.duration[j] * 24),
               depth_ppm=float(r.depth[j] * 1e6), snr=float(pw[j]), sde=float(sde[j]), n_transits=ntr,
               odd_even=[float(x * 1e6) for x in st["depth_odd"]] + [float(x * 1e6) for x in st["depth_even"]])
    res_bls.append(rec)
    print(f"  BLS iter {it}: P={rec['P']:.4f} d  SDE={rec['sde']:.1f}  SNR={rec['snr']:.1f}  depth={rec['depth_ppm']:.0f} ppm  "
          f"dur={rec['dur_h']:.1f} h  transits w/ data={ntr}")
    m = bls.transit_mask(tb10, r.period[j], 1.5 * r.duration[j], r.transit_time[j])
    fwork = np.where(m, np.nan, fwork)
    keep = np.isfinite(fwork); tb10, fwork = tb10[keep], fwork[keep]
out["bls_2026"] = res_bls

# single-event scan over ALL sectors (long-period / mono transits), red-noise calibrated
print("\nsingle-event scan, all sectors (b masked), durations 2-10 h:")
ev = []
for D in (2 / 24, 3.5 / 24, 5.5 / 24, 8 / 24, 10 / 24):
    for s in np.unique(Sm):
        m = Sm == s
        t, f = Tm[m], Fm[m]
        cad = np.median(np.diff(t))
        grid = np.arange(t.min() + D, t.max() - D, D / 4)
        vals = []
        for tc in grid:
            inn = np.abs(t - tc) < 0.5 * D
            if inn.sum() < 0.6 * D / cad:
                vals.append(np.nan); continue
            vals.append(1 - np.mean(f[inn]))
        vals = np.array(vals)
        sd = 1.4826 * np.nanmedian(np.abs(vals - np.nanmedian(vals)))  # empirical, includes red noise
        z = (vals - np.nanmedian(vals)) / sd
        for k in np.where(z > 5)[0]:
            ev.append((float(z[k]), float(vals[k] * 1e6), float(grid[k]), int(s), float(D * 24)))
ev.sort(reverse=True)
keep = []
for e in ev:
    if all(abs(e[2] - k[2]) > 0.3 for k in keep):
        keep.append(e)
for e in keep[:12]:
    print(f"   S{e[3]:3d} t={e[2]:.3f} dur {e[4]:.1f} h depth {e[1]:.0f} ppm  z={e[0]:.1f} (red-noise sigma)")
print(f"   events with z>5: {len(keep)}")
out["single_events"] = [dict(z=e[0], depth_ppm=e[1], t=e[2], sector=e[3], dur_h=e[4]) for e in keep[:30]]

# ---- 5. detection limits (red-noise, per period): 7.3-sigma, b=0.5 circular orbit, dilution-corrected
fA = 0.80  # fraction of aperture light from the F star (two_aperture.py: 0.65-0.87)
lims = []
print("\nminimum detectable planet (SNR 7.3 with the real noise at that duration; S107-S110 block + all sectors):")
for Pp in (1, 2, 3, 5, 7, 10, 15, 20, 30, 45):
    a_R = 4.2 * Pp ** (2 / 3) * RHO_SUN ** (1 / 3)  # a/R* = (G rho P^2 / 3pi)^(1/3), solar rho -> 4.2 at 1 d
    D = Pp / np.pi / a_R * np.sqrt(1 - 0.25)
    # empirical noise at duration D: std of D-binned means (all sectors, b masked)
    sig = []
    ntr_all = 0
    for s in np.unique(Sm):
        m = Sm == s
        t, f = Tm[m], Fm[m]
        nb = max(1, int(round(D / np.median(np.diff(t)))))
        k = (len(f) // nb) * nb
        bm = np.nanmean(f[:k].reshape(-1, nb), axis=1)
        sig.append((1.4826 * np.median(np.abs(bm - np.median(bm))), (t.max() - t.min()) * 0.9))
    s_eff = np.sqrt(1 / np.sum([1 / x[0] ** 2 * (x[1] / (t.max() - t.min() + 1e-9)) for x in sig]))  # placeholder
    # expected number of transits = total useful time / P ; noise per transit from sector sigma
    w = np.array([x[1] for x in sig]); sg = np.array([x[0] for x in sig])
    inv_var = np.sum((w / Pp) / sg ** 2)
    dmin = 7.3 / np.sqrt(inv_var) / fA
    rp = np.sqrt(dmin) * RS * 109.1
    lims.append(dict(P=Pp, dur_h=D * 24, n_tr=float(np.sum(w) / Pp), depth_min_ppm=dmin * 1e6, Rp_min_Re=rp))
    print(f"   P={Pp:4.0f} d  dur {D*24:4.1f} h  ~{np.sum(w)/Pp:5.1f} transits  -> depth >= {dmin*1e6:5.0f} ppm  Rp >= {rp:4.1f} R_earth")
out["limits"] = lims
json.dump(out, open(f"{PROJ}/results/system_317801367.json", "w"), indent=1, default=float)

# figure
fig, ax = plt.subplots(3, 1, figsize=(15, 10))
for s in np.unique(S):
    m = S == s
    ax[0].plot(T[m], (FD[m] - 1) * 1e3, ",", alpha=0.5)
for e in blind:
    ax[0].axvline(e["tc_pred"], color="r", lw=0.4, alpha=0.6)
ax[0].set_xlim(4262, 4375); ax[0].set_ylim(-16, 8)
ax[0].set_title("F star, 2026 block S107-S110 (rotation-cleaned, detrended); red = predicted transits of b (S109/S110 blind)")
ax[0].set_xlabel("BTJD"); ax[0].set_ylabel("ppt")
nb = [e for e in blind if e["sector"] in (109, 110)]
for i, e in enumerate(nb):
    m = np.abs(T - e["tc_pred"]) < 0.4
    ax[1].plot((T[m] - e["tc_pred"]) * 24, (FD[m] - 1) * 1e3 - 14 * i, ".", ms=2)
    ax[1].text(-9.3, -14 * i + 3, f"E{e['epoch']} S{e['sector']}: {e['depth_ppm']:.0f}±{e['depth_err_ppm']:.0f} ppm, O-C {e['oc_min']:+.0f} min", fontsize=8)
ax[1].set_xlim(-9.6, 9.6); ax[1].set_xlabel("hours from PREDICTED mid-transit"); ax[1].set_title("blind prediction test, new sectors")
ax[2].plot([l["P"] for l in lims], [l["Rp_min_Re"] for l in lims], "o-")
ax[2].set_xscale("log"); ax[2].set_xlabel("period [d]"); ax[2].set_ylabel("min detectable Rp [R_earth]")
ax[2].set_title("detection limit for additional transiting planets (SNR 7.3, b=0.5)"); ax[2].grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{PROJ}/figures/system_317801367.png", dpi=105)
print("saved figure")
