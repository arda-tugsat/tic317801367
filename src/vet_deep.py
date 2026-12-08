"""Deep vetting of one candidate signal. Run with the py3.12 venv (TRICERATOPS needs it).

python vet_deep.py <TIC> <period> <t0_btjd> <duration_days> <depth_frac> [--no-fpp]

Steps
 1. All SPOC 2-min light curves of the star (every sector, not only S93-S108).
 2. wotan-free detrend (lightkurve flatten with transit mask) -> TLS refit in a +-1% window.
 3. Diagnostics: per-sector depth, odd/even, secondary, per-transit SNR, old-sector prediction test.
 4. Pixel level: SPOC TPFs -> difference image (out - in) and in/out centroid shift.
 5. Gaia DR3 neighbours within 2.5' that could produce the depth if they were the eclipser.
 6. TRICERATOPS FPP / NFPP.
Writes <proj>/results/vet_<TIC>.json and figures/vet_<TIC>_*.png
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
CACHE = r"C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache"
os.makedirs(CACHE, exist_ok=True)

import lightkurve as lk  # noqa: E402


def fold(t, P, t0):
    return ((t - t0 + 0.5 * P) % P) - 0.5 * P


def box(t, f, e, P, t0, dur, sel=None, off=0.0):
    ph = fold(t, P, t0 + off * P)
    m = np.abs(ph) < 0.5 * dur
    o = (np.abs(ph) > 1.0 * dur) & (np.abs(ph) < 3 * dur)
    if sel is not None:
        m &= sel; o &= sel
    if m.sum() < 3 or o.sum() < 10:
        return np.nan, np.nan, int(m.sum())
    d = np.median(f[o]) - np.mean(f[m])
    err = np.std(f[o]) / np.sqrt(m.sum())
    return float(d), float(err), int(m.sum())


def main():
    tic = int(sys.argv[1]); P = float(sys.argv[2]); t0 = float(sys.argv[3])
    dur = float(sys.argv[4]); depth = float(sys.argv[5]); do_fpp = "--no-fpp" not in sys.argv
    out = dict(tic=tic, input=dict(P=P, t0=t0, dur=dur, depth=depth))
    figp = f"{PROJ}/figures/vet_{tic}"

    # ---------------------------------------------------------------- 1. all light curves
    sr = lk.search_lightcurve(f"TIC {tic}", mission="TESS", author="SPOC", exptime=120)
    out["all_sectors"] = sorted(set(int(m.split()[-1]) for m in sr.mission))
    lcc = sr.download_all(quality_bitmask="default", download_dir=CACHE)
    segs = []
    for lc in lcc:
        lc = lc.remove_nans().normalize()
        q = lc.quality.value == 0
        lc = lc[q]
        ph = fold(lc.time.value, P, t0)
        tmask = np.abs(ph) < 1.0 * dur
        flat = lc.flatten(window_length=int(round(0.5 / (2 / 1440))) | 1, mask=tmask)
        flat = flat[flat.flux.value < 1 + 4 * np.nanstd(flat.flux.value)]  # flare clip
        segs.append((int(lc.sector), flat))
    t = np.concatenate([s.time.value for _, s in segs])
    f = np.concatenate([s.flux.value for _, s in segs])
    e = np.concatenate([s.flux_err.value for _, s in segs])
    sec = np.concatenate([np.full(len(s), k) for k, s in segs])
    o = np.argsort(t); t, f, e, sec = t[o], f[o], e[o], sec[o]

    # ---------------------------------------------------------------- 2. TLS refit (narrow window)
    from transitleastsquares import transitleastsquares, catalog_info
    try:
        ab, ms, mlo, mhi, rs, rlo, rhi = catalog_info(TIC_ID=tic)
        kw = dict(u=ab, R_star=rs, R_star_min=max(0.08, rs - 3 * rlo), R_star_max=rs + 3 * rhi,
                  M_star=ms, M_star_min=max(0.08, ms - 3 * mlo), M_star_max=ms + 3 * mhi)
        out["star"] = dict(R=rs, M=ms, u=list(ab))
    except Exception as ex:
        kw = {}; rs = np.nan
        out["star_err"] = repr(ex)
    # bin to 4 min for TLS speed
    w = 4 / 1440.0
    k = np.floor((t - t[0]) / w).astype(np.int64)
    uk, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
    tb = np.bincount(inv, t) / cnt; fb = np.bincount(inv, f) / cnt
    eb = np.sqrt(np.bincount(inv, e ** 2)) / cnt
    tls_kw = dict(period_min=P * 0.99, period_max=P * 1.01, oversampling_factor=5, duration_grid_step=1.05,
                  use_threads=8, show_progress_bar=False, T0_fit_margin=0.01)
    try:
        res = transitleastsquares(tb, fb, eb).power(**tls_kw, **kw)
    except ValueError as ex:
        # TLS' physical (Roche) period floor can empty the grid for USPs with wide stellar bounds:
        # retry with only limb darkening and a nominal dense star, and record that we did.
        out["tls_fallback"] = repr(ex)
        res = transitleastsquares(tb, fb, eb).power(**tls_kw, u=kw.get("u", [0.4, 0.2]),
                                                     R_star=0.5, R_star_min=0.1, R_star_max=1.0,
                                                     M_star=0.6, M_star_min=0.1, M_star_max=1.0)
    tls = dict(P=float(res.period), P_err=float(res.period_uncertainty), T0=float(res.T0),
               depth_ppm=float((1 - res.depth) * 1e6), dur_h=float(res.duration * 24), SDE=float(res.SDE),
               SNR=float(res.snr), rp_rs=float(res.rp_rs), n_transits=int(res.distinct_transit_count),
               odd_even_mismatch=float(res.odd_even_mismatch), transit_count=int(res.transit_count))
    out["tls"] = tls
    if np.isfinite(rs):
        out["tls"]["Rp_earth"] = float(res.rp_rs * rs * 109.1)
    P2, T02, D2 = tls["P"], tls["T0"], tls["dur_h"] / 24
    # ---------------------------------------------------------------- 3. diagnostics
    persec = {}
    for s in np.unique(sec):
        d, de, n = box(t, f, e, P2, T02, D2, sel=sec == s)
        persec[int(s)] = dict(depth_ppm=d * 1e6 if np.isfinite(d) else None, snr=d / de if np.isfinite(d) else None, n_in=n)
    out["per_sector"] = persec
    ep = np.round((t - T02) / P2).astype(int)
    d_o = box(t, f, e, P2, T02, D2, sel=ep % 2 == 1); d_e = box(t, f, e, P2, T02, D2, sel=ep % 2 == 0)
    out["odd_even"] = dict(odd_ppm=d_o[0] * 1e6, even_ppm=d_e[0] * 1e6,
                           sigma=abs(d_o[0] - d_e[0]) / np.hypot(d_o[1], d_e[1]))
    d2 = box(t, f, e, P2, T02, D2, off=0.5)
    out["secondary"] = dict(depth_ppm=d2[0] * 1e6, snr=d2[0] / d2[1])
    evs = []
    for k_ in np.unique(ep[np.abs(fold(t, P2, T02)) < 0.5 * D2]):
        d, de, n = box(t, f, e, P2, T02, D2, sel=ep == k_)
        if n >= 3:
            evs.append((int(k_), d / de))
    out["per_event_snr"] = evs

    # ---------------------------------------------------------------- plots
    fig, ax = plt.subplots(3, 1, figsize=(12, 11))
    ax[0].plot(t, f, ",k", alpha=0.4)
    tt = T02 + P2 * np.arange(np.ceil((t.min() - T02) / P2), np.floor((t.max() - T02) / P2) + 1)
    ax[0].plot(tt, np.full(len(tt), np.nanpercentile(f, 0.5)), "^r", ms=3)
    ax[0].set_title(f"TIC {tic}  all SPOC sectors {out['all_sectors']}")
    ph = fold(t, P2, T02) * 24
    sel = np.abs(ph) < 6 * D2 * 24
    ax[1].plot(ph[sel], f[sel], ".", color="0.7", ms=1)
    bins = np.linspace(-6 * D2 * 24, 6 * D2 * 24, 60)
    idx = np.digitize(ph[sel], bins)
    bm = [np.mean(f[sel][idx == i]) if np.sum(idx == i) > 5 else np.nan for i in range(1, len(bins))]
    ax[1].plot(0.5 * (bins[1:] + bins[:-1]), bm, "o-r", ms=4)
    ax[1].set_ylim(1 - 3 * tls["depth_ppm"] * 1e-6 - 3 * np.std(f), 1 + 3 * np.std(f) / 2)
    ax[1].set_title(f"P={P2:.5f} d  depth={tls['depth_ppm']:.0f} ppm  dur={tls['dur_h']:.2f} h  SDE={tls['SDE']:.1f}  SNR={tls['SNR']:.1f}")
    ax[1].set_xlabel("hours from mid-transit")
    for parity, c in ((0, "b"), (1, "g")):
        s2 = sel & (ep % 2 == parity)
        idx2 = np.digitize(ph[s2], bins)
        bm2 = [np.mean(f[s2][idx2 == i]) if np.sum(idx2 == i) > 5 else np.nan for i in range(1, len(bins))]
        ax[2].plot(0.5 * (bins[1:] + bins[:-1]), bm2, "o-", color=c, ms=3, label=["even", "odd"][parity])
    ph2 = fold(t, P2, T02 + 0.5 * P2) * 24
    s3 = np.abs(ph2) < 6 * D2 * 24
    idx3 = np.digitize(ph2[s3], bins)
    bm3 = [np.mean(f[s3][idx3 == i]) if np.sum(idx3 == i) > 5 else np.nan for i in range(1, len(bins))]
    ax[2].plot(0.5 * (bins[1:] + bins[:-1]), bm3, "s-", color="m", ms=3, label="phase 0.5")
    ax[2].legend(); ax[2].set_title("odd / even / secondary")
    fig.tight_layout(); fig.savefig(figp + "_lc.png", dpi=110); plt.close(fig)

    # ---------------------------------------------------------------- 4. pixel level
    try:
        tsr = lk.search_targetpixelfile(f"TIC {tic}", mission="TESS", author="SPOC", exptime=120)
        pix = {}
        nshow = min(3, len(tsr))
        # prefer sectors with the strongest per-sector signal
        order = sorted(range(len(tsr)), key=lambda i: -(persec.get(int(tsr.mission[i].split()[-1]), {}).get("snr") or -99))
        fig, axs = plt.subplots(1, nshow, figsize=(5 * nshow, 4.5)); axs = np.atleast_1d(axs)
        for j, i in enumerate(order[:nshow]):
            tpf = tsr[i].download(quality_bitmask="default", download_dir=CACHE)
            s = int(tpf.sector)
            tm = tpf.time.value; fl = tpf.flux.value
            okc = np.isfinite(tm) & np.all(np.isfinite(fl.reshape(len(tm), -1)), axis=1)
            tm, fl = tm[okc], fl[okc]
            phs = fold(tm, P2, T02)
            intr = np.abs(phs) < 0.4 * D2
            oot = (np.abs(phs) > 1.0 * D2) & (np.abs(phs) < 2.5 * D2)
            if intr.sum() < 5:
                continue
            diff = np.nanmean(fl[oot], 0) - np.nanmean(fl[intr], 0)
            noise = np.nanstd(fl[oot], 0) * np.sqrt(1 / intr.sum() + 1 / oot.sum())
            dsnr = diff / noise
            ap = tpf.pipeline_mask
            # centroids (flux-weighted, aperture)
            rr, cc = np.mgrid[0:fl.shape[1], 0:fl.shape[2]]
            def cen(img):
                im = np.where(ap, img, 0)
                return (np.sum(im * cc) / np.sum(im), np.sum(im * rr) / np.sum(im))
            cin = cen(np.nanmean(fl[intr], 0)); cout = cen(np.nanmean(fl[oot], 0))
            # target pixel position
            try:
                cc0, rr0 = tpf.wcs.world_to_pixel_values(float(np.atleast_1d(tpf.ra)[0]), float(np.atleast_1d(tpf.dec)[0]))
                col0, row0 = float(np.atleast_1d(cc0)[0]), float(np.atleast_1d(rr0)[0])
            except Exception:
                col0, row0 = np.nan, np.nan
            peak = np.unravel_index(np.nanargmax(np.where(np.isfinite(dsnr), dsnr, -1e9)), dsnr.shape)
            pix[s] = dict(diff_peak_rowcol=[int(peak[0]), int(peak[1])], target_rowcol=[float(row0), float(col0)],
                          peak_offset_pix=float(np.hypot(peak[0] - row0, peak[1] - col0)),
                          diff_snr_peak=float(np.nanmax(dsnr)), diff_snr_at_target=float(dsnr[int(round(row0)), int(round(col0))]) if np.isfinite(row0) else None,
                          centroid_shift_pix=[float(cin[0] - cout[0]), float(cin[1] - cout[1])],
                          ap_pixels=[[int(tpf.column + c), int(tpf.row + r)] for r, c in zip(*np.where(ap))])
            a = axs[j]
            im = a.imshow(dsnr, origin="lower", cmap="viridis")
            a.contour(ap, levels=[0.5], colors="w", linewidths=1)
            a.plot(col0, row0, "rx", ms=10, mew=2)
            a.set_title(f"S{s} diff-image SNR (out-in); x = target"); plt.colorbar(im, ax=a)
        fig.tight_layout(); fig.savefig(figp + "_pix.png", dpi=110); plt.close(fig)
        out["pixel"] = pix
    except Exception as ex:
        out["pixel_err"] = repr(ex)

    # ---------------------------------------------------------------- 5. Gaia neighbours
    try:
        from astroquery.mast import Catalogs
        nb = Catalogs.query_object(f"TIC {tic}", radius=150 / 3600, catalog="TIC")
        nb = nb[np.argsort(nb["dstArcSec"])]
        tm0 = float(nb["Tmag"][0])
        dm_max = -2.5 * np.log10(max(tls["depth_ppm"] * 1e-6, 1e-6))
        cands = [dict(TIC=int(r["ID"]), sep=float(r["dstArcSec"]), Tmag=float(r["Tmag"]), dT=float(r["Tmag"] - tm0))
                 for r in nb[1:] if np.isfinite(r["Tmag"]) and r["Tmag"] - tm0 < dm_max]
        out["neighbours"] = dict(n_within_150as=int(len(nb) - 1), dmag_max_for_depth=float(dm_max),
                                 capable=cands[:15], target_contratio=float(nb["contratio"][0]) if "contratio" in nb.colnames else None,
                                 gaia_id=str(nb["GAIA"][0]))
    except Exception as ex:
        out["neighbours_err"] = repr(ex)

    # ---------------------------------------------------------------- 6. TRICERATOPS
    if do_fpp and "pixel" in out and out["pixel"]:
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import gaia_mirror  # noqa: F401  (ESA Gaia down -> AIP mirror, else background scenarios are skipped)
            import triceratops.triceratops as tr
            secs = np.array(sorted(out["pixel"].keys()))
            target = tr.target(ID=tic, sectors=secs, search_radius=10)
            aps = [np.array(out["pixel"][s]["ap_pixels"]) for s in secs]
            target.calc_depths(tdepth=tls["depth_ppm"] * 1e-6, all_ap_pixels=aps)
            phd = fold(t, P2, T02)
            selp = np.abs(phd) < 3 * D2
            # bin folded curve to 5-min for speed
            bw = 5 / 1440
            kk = np.floor((phd[selp] + 3 * D2) / bw).astype(int)
            cn = np.bincount(kk)
            good = cn > 0
            xb = (np.bincount(kk, phd[selp])[good] / cn[good])
            yb = (np.bincount(kk, f[selp])[good] / cn[good])
            err = float(np.std(f[selp & (np.abs(phd) > D2)]) / np.sqrt(np.median(cn[good])))
            np.savez(f"{PROJ}/results/fold_{tic}.npz", x=xb, y=yb, err=err, P=P2)
            nrep = int(os.environ.get("FPP_REPEATS", "1"))
            fpps, nfpps = [], []
            for _ in range(nrep):
                target.calc_probs(time=xb, flux_0=yb, flux_err_0=err, P_orb=P2, parallel=True)
                fpps.append(float(target.FPP)); nfpps.append(float(target.NFPP))
            out["triceratops"] = dict(FPP=float(np.mean(fpps)), FPP_std=float(np.std(fpps)),
                                      NFPP=float(np.mean(nfpps)), NFPP_std=float(np.std(nfpps)),
                                      runs=nrep, FPP_all=fpps, NFPP_all=nfpps)
            probs = target.probs.sort_values("prob", ascending=False).head(8)
            out["triceratops"]["top_scenarios"] = probs[["ID", "scenario", "prob"]].astype(str).values.tolist()
        except Exception as ex:
            import traceback
            out["triceratops_err"] = repr(ex) + traceback.format_exc()[-600:]

    json.dump(out, open(f"{PROJ}/results/vet_{tic}.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
