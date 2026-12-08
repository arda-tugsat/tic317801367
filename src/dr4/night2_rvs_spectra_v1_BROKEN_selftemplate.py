"""EXPLORATORY (2026-12-04; NOT pre-registered): radial velocities re-measured from Gaia's 69 epoch RVS spectra.

Why: the claim "b is a star" rests on Gaia's pipeline epoch RVs (error ~7 km/s each). Here the same claim is tested
without them. Two measurements from the published epoch spectra (846-870 nm, 0.025 nm pixels, S/N ~3 per pixel):
  1. per-epoch RV by chi-square template matching (template = Gaia's own mean RVS spectrum of this star, shifted;
     continuum = quadratic polynomial, fitted linearly at each trial velocity), then the same K fit as night2_rv.py;
  2. a differential stack: spectra co-added in the two quadrature halves of the 11.62-d orbit (phase 0-0.5 where the
     star should be blue-shifted, 0.5-1 red-shifted), each epoch first shifted only by the OUTER-orbit-free systemic
     frame (i.e. not at all), and the velocity difference between the two stacks measured directly. Expected for
     K = 8.2 km/s: v(second half) - v(first half) = (4/pi) K = +10.4 km/s; for a planet: 0.
Null for both: the same statistics with the orbital phases shuffled among the epochs.
"""
import glob, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_day_one as R
import night2_rv as V

LIVE = V.LIVE
PROJ = V.PROJ
C_KMS = 299792.458
VGRID = np.arange(-120.0, 230.1, 1.0)


def load():
    from astropy.table import Table
    ep = {}
    for f in sorted(glob.glob(f"{LIVE}/dlstd_target_EPOCH_SPECTRUM_RVS/*.xml")):
        tid = int(os.path.basename(f).split("-")[-1].split(".")[0])
        t = Table.read(f, format="votable")
        ep[tid] = (np.asarray(t["wavelength"], float), np.asarray(t["flux"], float), np.asarray(t["flux_error"], float))
    m = Table.read(glob.glob(f"{LIVE}/dl_target_MEAN_SPECTRUM_RVS/*.xml")[0], format="votable")[0]
    fl = np.asarray(np.ma.filled(np.ma.masked_invalid(np.asarray(m["flux"], float)), np.nan), float)
    wl = np.linspace(846.0, 870.0, len(fl))
    return ep, wl, fl


def chi2_curve(w, f, e, wt, ft, vgrid=VGRID):
    # fixed window 847.2-868.8 nm: every trial velocity (|v| <= 230 km/s = 0.66 nm) then uses the SAME pixels
    ok = np.isfinite(f) & np.isfinite(e) & (e > 0) & (w > 847.2) & (w < 868.8)
    w, f, e = w[ok], f[ok], e[ok]
    x = (w - 858.0) / 12.0
    out = np.full(len(vgrid), np.nan)
    good_t = np.isfinite(ft)
    for i, v in enumerate(vgrid):
        tm = np.interp(w / (1 + v / C_KMS), wt[good_t], ft[good_t], left=np.nan, right=np.nan)
        m = np.isfinite(tm)
        if m.sum() < 300:
            continue
        A = np.column_stack([tm[m], tm[m] * x[m], tm[m] * x[m] ** 2]) / e[m, None]
        c, *_ = np.linalg.lstsq(A, f[m] / e[m], rcond=None)
        r = f[m] / e[m] - A @ c
        out[i] = float(r @ r) if m.all() else np.nan                   # same pixels at every velocity, or no value
    return out, int(ok.sum())


def vmin(vgrid, c2, v0=52.0, half=70.0):
    m = np.isfinite(c2) & (np.abs(vgrid - v0) <= half)
    if m.sum() < 10:
        return np.nan, np.nan, np.nan
    vg, cc = vgrid[m], c2[m]
    i = int(np.argmin(cc))
    if i < 2 or i > len(vg) - 3:
        return np.nan, np.nan, np.nan
    sel = slice(max(i - 6, 0), min(i + 7, len(vg)))
    a2, a1, a0 = np.polyfit(vg[sel], cc[sel], 2)
    if a2 <= 0:
        return np.nan, np.nan, np.nan
    vb = -a1 / (2 * a2); cmin = a0 - a1 ** 2 / (4 * a2)
    return float(vb), float(1 / np.sqrt(a2)), float(cmin)


def main():
    ep, wt, ft = load()
    df = R.load_epoch_rv(LIVE, "target")
    rows = []
    for _, r in df.iterrows():
        tid = int(r["transit_id"])
        if tid not in ep:
            continue
        w, f, e = ep[tid]
        c2, npx = chi2_curve(w, f, e, wt, ft)
        v, sv, cmin = vmin(VGRID, c2)
        red = cmin / max(npx - 4, 1) if np.isfinite(cmin) else np.nan
        rows.append(dict(transit_id=tid, bjd=float(r["bjd_tdb"]), v_gaia=float(r["v"]), ev_gaia=float(r["ev"]), good_gaia=bool(r["good"]),
                         v=v, ev=float(sv * np.sqrt(max(red, 1.0))) if np.isfinite(sv) else np.nan, red_chi2=float(red), npix=npx,
                         snr=float(np.nanmedian(f / e))))
    n_all = len(rows)
    ok = [r for r in rows if np.isfinite(r["v"]) and np.isfinite(r["ev"]) and r["ev"] < 40]
    t = np.array([r["bjd"] for r in ok]); v = np.array([r["v"] for r in ok]); e = np.array([r["ev"] for r in ok])
    vg = np.array([r["v_gaia"] for r in ok]); gg = np.array([r["good_gaia"] for r in ok])
    out = dict(n_spectra=len(ep), n_matched=n_all, n_measured=len(ok), median_err=float(np.median(e)), median_snr=float(np.median([r["snr"] for r in ok])),
               corr_with_gaia=float(np.corrcoef(v[gg], vg[gg])[0, 1]), rms_diff_vs_gaia=float(np.std(v[gg] - vg[gg])), mean_diff_vs_gaia=float(np.mean(v[gg] - vg[gg])),
               epochs=rows)

    # ---- K from my own RVs: gamma + K at the TESS phase + outer orbit (same model as night2_rv headline)
    from astropy.table import Table
    nss = Table.read(LIVE + "/tab_nss_two_body_orbit.ecsv"); orb = nss[[str(x) == "Orbital" for x in nss["solution_type"]]][0]
    el = dict(P_d=float(orb["period"]), e=float(orb["eccentricity"]), tperi_d=float(orb["t_periastron"]), omega_deg=float(orb["arg_periastron"]),
              i_deg=float(orb["inclination"]), a0_mas=float(orb["semi_major_axis"]), plx_mas=float(orb["parallax"]))
    fits = {}
    for lab, m in (("all_measured", np.ones(len(t), bool)), ("gaia_good_only", gg), ("err_lt_15", e < 15)):
        tt, vv, ee = t[m], v[m], e[m]
        f1 = V.fit_model(tt, vv, ee, inner="fixed", outer=V.v_outer(tt, el)[0])
        f0 = V.fit_model(tt, vv, ee, inner="fixed")
        ff = V.fit_model(tt, vv, ee, inner="free", outer=V.v_outer(tt, el)[0])
        ks, kc = V.par(ff, "K_sin")[0], V.par(ff, "K_cos")[0]
        fits[lab] = dict(n=int(m.sum()), K_joint=V.par(f1, "K_b"), S=V.par(f1, "S"), jitter=f1["jitter"], K_no_outer=V.par(f0, "K_b"),
                         phase_offset_deg=float(np.degrees(np.arctan2(kc, ks))), amp_free=float(np.hypot(ks, kc)), gamma=V.par(f1, "gamma"))
    out["K_fits"] = fits
    # permutation null for K (all_measured, joint model)
    rng = np.random.default_rng(3)
    f1 = V.fit_model(t, v, e, inner="fixed", outer=V.v_outer(t, el)[0])
    s = np.sqrt(e ** 2 + f1["jitter"] ** 2); D = f1["_D"]; ik = f1["names"].index("K_b")
    D0 = np.delete(D, ik, axis=1); b0, _, _ = V.wls(D0, v, s); r0 = (v - D0 @ b0) / s
    Aw = D / s[:, None]; H = np.linalg.inv(Aw.T @ Aw) @ Aw.T
    Kobs = V.par(f1, "K_b")[0]; cnt = 0; n_perm = 100000
    base = (D0 @ b0) / s
    for k in range(0, n_perm, 20000):
        idx = np.argsort(rng.random((20000, len(t))), axis=1)
        cnt += int(np.sum((base[None, :] + r0[idx]) @ H[ik] >= Kobs))
    out["perm"] = dict(n=n_perm, n_ge=cnt, p_upper=(cnt + 1) / (n_perm + 1))

    # ---- differential stack
    ph = ((t - V.T0_B) / V.P_B) % 1.0
    tids = [r["transit_id"] for r in ok]

    def stack(mask):
        num = np.zeros(961); den = np.zeros(961)
        for k, tid in enumerate(tids):
            if not mask[k]:
                continue
            w, f, er = ep[tid]
            g = np.isfinite(f) & np.isfinite(er) & (er > 0)
            num[g] += f[g] / er[g] ** 2; den[g] += 1 / er[g] ** 2
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / den, np.nan), np.where(den > 0, 1 / np.sqrt(den), np.nan)

    w0 = ep[tids[0]][0]

    def dv_of(phases):
        a = (phases > 0.05) & (phases < 0.45)        # star approaching (v = gamma - K sin: negative)
        b = (phases > 0.55) & (phases < 0.95)        # star receding
        fa, ea = stack(a); fb, eb = stack(b)
        ca, _ = chi2_curve(w0, fa, ea, wt, ft); cb, _ = chi2_curve(w0, fb, eb, wt, ft)
        va, sa, _ = vmin(VGRID, ca); vb, sb, _ = vmin(VGRID, cb)
        return vb - va, np.hypot(sa, sb), int(a.sum()), int(b.sum()), va, vb, float(np.mean(np.sin(2 * np.pi * phases[a]))), float(np.mean(np.sin(2 * np.pi * phases[b])))

    dv, sdv, na, nb, va, vb, sa_, sb_ = dv_of(ph)
    nul = []
    for _ in range(300):
        d_, *_ = dv_of(rng.permutation(ph))
        if np.isfinite(d_):
            nul.append(d_)
    nul = np.array(nul)
    K_from_stack = dv / (sa_ - sb_) if (sa_ - sb_) != 0 else np.nan
    out["stack"] = dict(dv_kms=float(dv), formal_err=float(sdv), n_first_half=na, n_second_half=nb, v_first=float(va), v_second=float(vb),
                        mean_sin_first=sa_, mean_sin_second=sb_, K_equivalent=float(K_from_stack),
                        null_n=int(len(nul)), null_mean=float(nul.mean()), null_sd=float(nul.std()), null_max_abs=float(np.abs(nul).max()),
                        z_empirical=float((dv - nul.mean()) / nul.std()), frac_null_ge=float(np.mean(nul >= dv)),
                        K_equivalent_err=float(nul.std() / abs(sa_ - sb_)))
    json.dump(out, open(f"{PROJ}/results/dr4_night2_rvs_spectra.json", "w"), indent=1, default=float)

    # ---- figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    ax[0].errorbar(vg[gg], v[gg], e[gg], fmt="o", ms=3, color="k", alpha=0.6, lw=0.6)
    lim = [20, 95]; ax[0].plot(lim, lim, "r-", lw=0.8); ax[0].set_xlim(lim); ax[0].set_ylim(0, 115)
    ax[0].set_xlabel("Gaia pipeline epoch RV (km/s)"); ax[0].set_ylabel("RV re-measured from the epoch spectrum (km/s)")
    ax[0].set_title(f"Independent extraction: r = {out['corr_with_gaia']:.2f}")
    f1 = V.fit_model(t, v, e, inner="fixed", outer=V.v_outer(t, el)[0]); Kb, sKb = V.par(f1, "K_b"); S = V.par(f1, "S")[0]; gam = V.par(f1, "gamma")[0]
    s = np.sqrt(e ** 2 + f1["jitter"] ** 2)
    ax[1].errorbar(ph, v - gam - S * V.v_outer(t, el)[0], s, fmt="o", ms=3, color="k", alpha=0.6, lw=0.6)
    x = np.linspace(0, 1, 300); ax[1].plot(x, -Kb * np.sin(2 * np.pi * x), "r-", label=f"K = {Kb:.1f} ± {sKb:.1f} km/s")
    ax[1].set_ylim(-45, 45); ax[1].set_xlabel("orbital phase (0 = TESS mid-transit)"); ax[1].set_ylabel("RV − γ − outer orbit (km/s)"); ax[1].legend(fontsize=8)
    ax[1].set_title("My RVs folded on the TESS ephemeris")
    ax[2].hist(nul, bins=30, color="0.7"); ax[2].axvline(dv, color="r", lw=1.5, label=f"observed {dv:+.1f} km/s")
    ax[2].set_xlabel("v(phase 0.55–0.95) − v(phase 0.05–0.45) of the stacked spectra (km/s)"); ax[2].set_ylabel("shuffled-phase trials")
    ax[2].legend(fontsize=8); ax[2].set_title("Two stacked spectra, half an orbit apart")
    fig.tight_layout(); fig.savefig(f"{PROJ}/figures/dr4/night2_rvs_spectra.png", dpi=140); plt.close(fig)

    print(json.dumps({k: v_ for k, v_ in out.items() if k != "epochs"}, indent=1, default=float))


if __name__ == "__main__":
    main()
