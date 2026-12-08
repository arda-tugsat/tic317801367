"""EXPLORATORY (2026-12-04; NOT pre-registered): radial velocities re-measured from Gaia's 69 epoch RVS spectra.

Why: the claim "b is a star" rests on Gaia's pipeline epoch RVs (error ~7 km/s each). Here it is tested without them,
from the published epoch spectra (846-870 nm, 0.025 nm = 8.7 km/s pixels, S/N ~2.7 per pixel).

VERSION 2. Version 1 (kept as night2_rvs_spectra_v1_BROKEN_selftemplate.py) matched every epoch against Gaia's MEAN
spectrum of the same star and returned 52.7 +- 2.8 km/s for all 69 epochs (K = 0.8 km/s). That was an artefact, not a
measurement: the mean spectrum contains 1/69 of each epoch's own noise, which lines up with the epoch exactly at the
co-add shift and digs a chi-square dip of about 2 N_pix / N_epochs = 25 there, against ~1 from the real Doppler shift.
Rule: never match a spectrum against a template that contains it. This version uses templates that cannot contain the
epoch's noise:
  A  leave-one-out stack: the weighted mean of the OTHER 68 epochs (same pixel grid, unshifted), smoothed with a
     1-pixel Gaussian so that interpolating it does not modulate its noise with the trial velocity;
  B  a parametric template: three pseudo-Voigt Ca II triplet lines (vacuum 850.036, 854.444, 866.452 nm) whose depths
     and widths are fitted once to the stack of all epochs (8 numbers, no pixel noise).
A measures velocities relative to the mean of the others; B measures absolute velocities.
Checks: (1) injection-recovery - synthetic epochs built from template B at gamma - K_inj sin(phase) with each epoch's own
flux errors, pushed through the same code for K_inj = 0 and 8.2 km/s; (2) permutation nulls; (3) a differential test
with no external template at all: the stack of phase 0.05-0.45 against the stack of phase 0.55-0.95 (disjoint epochs).
"""
import glob, json, os, sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_day_one as R
import night2_rv as V

LIVE = V.LIVE
PROJ = V.PROJ
C_KMS = 299792.458
CA = (850.036, 854.444, 866.452)                 # Ca II triplet, vacuum wavelengths (nm)
WLO, WHI = 847.4, 868.6


def load():
    from astropy.table import Table
    ep = {}
    for f in sorted(glob.glob(f"{LIVE}/dlstd_target_EPOCH_SPECTRUM_RVS/*.xml")):
        tid = int(os.path.basename(f).split("-")[-1].split(".")[0])
        t = Table.read(f, format="votable")
        ep[tid] = (np.asarray(t["wavelength"], float), np.asarray(t["flux"], float), np.asarray(t["flux_error"], float))
    return ep


def pv(w, c, depth, fw, eta):
    """pseudo-Voigt absorption profile (fraction of the continuum removed)"""
    x = (w - c) / (fw / 2)
    return depth * (eta / (1 + x ** 2) + (1 - eta) * np.exp(-np.log(2) * x ** 2))


def tmpl_B(w, p, v=0.0):
    """p = (depth1, fwhm1, depth2, fwhm2, depth3, fwhm3, eta)"""
    z = 1 + v / C_KMS
    m = np.ones_like(w)
    for k, c in enumerate(CA):
        m = m - pv(w, c * z, p[2 * k], p[2 * k + 1], p[6])
    return m


def continuum_fit(model, f, e, x):
    A = np.column_stack([model, model * x, model * x ** 2]) / e[:, None]
    c, *_ = np.linalg.lstsq(A, f / e, rcond=None)
    r = f / e - A @ c
    return float(r @ r)


def measure(w, f, e, model_at_v, vgrid, v0, half=60.0):
    ok = np.isfinite(f) & np.isfinite(e) & (e > 0) & (w > WLO) & (w < WHI)
    if ok.sum() < 400:
        return np.nan, np.nan, np.nan, int(ok.sum())
    ww, ff, ee = w[ok], f[ok], e[ok]; x = (ww - 858.0) / 12.0
    c2 = np.array([continuum_fit(model_at_v(ww, v), ff, ee, x) for v in vgrid])
    m = np.abs(vgrid - v0) <= half
    vg, cc = vgrid[m], c2[m]
    i = int(np.argmin(cc))
    if i < 3 or i > len(vg) - 4:
        return np.nan, np.nan, float(cc.min()), int(ok.sum())
    sel = slice(max(i - 8, 0), min(i + 9, len(vg)))
    a2, a1, a0 = np.polyfit(vg[sel], cc[sel], 2)
    if a2 <= 0:
        return np.nan, np.nan, float(cc.min()), int(ok.sum())
    red = (a0 - a1 ** 2 / (4 * a2)) / (ok.sum() - 4)
    return float(-a1 / (2 * a2)), float(np.sqrt(max(red, 1.0) / a2)), float(red), int(ok.sum())


def K_fit(t, v, e, el):
    f1 = V.fit_model(t, v, e, inner="fixed", outer=V.v_outer(t, el)[0])
    f0 = V.fit_model(t, v, e, inner="fixed")
    ff = V.fit_model(t, v, e, inner="free", outer=V.v_outer(t, el)[0])
    ks, kc = V.par(ff, "K_sin")[0], V.par(ff, "K_cos")[0]
    return dict(n=int(len(t)), K_joint=V.par(f1, "K_b"), S=V.par(f1, "S"), jitter=f1["jitter"], K_no_outer=V.par(f0, "K_b"),
                phase_offset_deg=float(np.degrees(np.arctan2(kc, ks))), amp_free=float(np.hypot(ks, kc)), gamma=V.par(f1, "gamma"),
                rms=float(np.std(f1["_res"])), median_err=float(np.median(e)))


def perm_p(t, v, e, el, rng, n_perm=100000):
    f1 = V.fit_model(t, v, e, inner="fixed", outer=V.v_outer(t, el)[0])
    s = np.sqrt(e ** 2 + f1["jitter"] ** 2); D = f1["_D"]; ik = f1["names"].index("K_b")
    D0 = np.delete(D, ik, axis=1); b0, _, _ = V.wls(D0, v, s); r0 = (v - D0 @ b0) / s
    Aw = D / s[:, None]; H = np.linalg.inv(Aw.T @ Aw) @ Aw.T
    Kobs = V.par(f1, "K_b")[0]; cnt = 0; base = (D0 @ b0) / s
    for k in range(0, n_perm, 20000):
        idx = np.argsort(rng.random((20000, len(t))), axis=1)
        cnt += int(np.sum((base[None, :] + r0[idx]) @ H[ik] >= Kobs))
    return dict(n=n_perm, n_ge=cnt, p_upper=(cnt + 1) / (n_perm + 1))


def main():
    rng = np.random.default_rng(3)
    ep = load()
    df = R.load_epoch_rv(LIVE, "target")
    df = df[df["transit_id"].astype("int64").isin(list(ep))].sort_values("bjd_tdb").reset_index(drop=True)
    tids = [int(x) for x in df["transit_id"]]
    w = ep[tids[0]][0]
    assert all(np.allclose(ep[k][0], w) for k in tids), "epochs are not on one wavelength grid"
    F = np.array([ep[k][1] for k in tids]); E = np.array([ep[k][2] for k in tids])
    bad = ~np.isfinite(F) | ~np.isfinite(E) | (E <= 0)
    W = np.where(bad, 0.0, 1.0 / np.where(bad, 1.0, E) ** 2); Fz = np.where(bad, 0.0, F)
    t = df["bjd_tdb"].values.astype(float); vg = df["v"].values.astype(float); eg = df["ev"].values.astype(float); gg = df["good"].values.astype(bool)
    ph = ((t - V.T0_B) / V.P_B) % 1.0
    out = dict(n_spectra=len(tids), pixel_kms=float(C_KMS * 0.025 / 858.0), median_snr=float(np.nanmedian(np.where(bad, np.nan, F / np.where(bad, 1.0, E)))))

    # ---- template B: parametric Ca II triplet fitted to the full stack (7 shape numbers + one velocity)
    num, den = (Fz * W).sum(0), W.sum(0)
    stack = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan); stack_e = np.where(den > 0, 1 / np.sqrt(np.where(den > 0, den, 1)), np.nan)
    okS = np.isfinite(stack) & (w > WLO) & (w < WHI); xs = (w[okS] - 858.0) / 12.0

    def resB(p):
        m = tmpl_B(w[okS], p[:7], p[7])
        A = np.column_stack([m, m * xs, m * xs ** 2]) / stack_e[okS, None]
        c, *_ = np.linalg.lstsq(A, stack[okS] / stack_e[okS], rcond=None)
        return stack[okS] / stack_e[okS] - A @ c

    p0 = np.r_[0.45, 0.35, 0.55, 0.40, 0.50, 0.38, 0.5, 52.0]
    lo = np.r_[0.05, 0.08, 0.05, 0.08, 0.05, 0.08, 0.0, -50.0]; hi = np.r_[0.95, 1.5, 0.95, 1.5, 0.95, 1.5, 1.0, 150.0]
    solB = least_squares(resB, p0, bounds=(lo, hi), x_scale=np.r_[0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 5.0])
    pB = solB.x[:7]; v_stack = float(solB.x[7])
    out["template_B"] = dict(depths=[float(pB[0]), float(pB[2]), float(pB[4])], fwhm_nm=[float(pB[1]), float(pB[3]), float(pB[5])], eta=float(pB[6]),
                             v_of_full_stack_kms=v_stack, red_chi2=float(2 * solB.cost / (okS.sum() - 11)), stack_snr=float(np.nanmedian(stack / stack_e)))
    print("template B:", json.dumps(out["template_B"]), flush=True)

    vgridB = np.arange(v_stack - 75.0, v_stack + 75.1, 1.0)
    vgridA = np.arange(-70.0, 70.1, 1.0)
    modelB = lambda ww, v: tmpl_B(ww, pB, v)

    def run(Fm, Em):
        """per-epoch velocities with both templates for a (possibly synthetic) set of spectra"""
        badm = ~np.isfinite(Fm) | ~np.isfinite(Em) | (Em <= 0)
        Wm = np.where(badm, 0.0, 1.0 / np.where(badm, 1.0, Em) ** 2); Fzm = np.where(badm, 0.0, Fm)
        totn, totd = (Fzm * Wm).sum(0), Wm.sum(0)
        vA = np.full(len(Fm), np.nan); eA = np.full(len(Fm), np.nan); vB = np.full(len(Fm), np.nan); eB = np.full(len(Fm), np.nan)
        for k in range(len(Fm)):
            n_, d_ = totn - Fzm[k] * Wm[k], totd - Wm[k]
            g = d_ > 0
            Ts = gaussian_filter1d(n_[g] / d_[g], 1.0); wg = w[g]
            mA = lambda ww, v, Ts=Ts, wg=wg: np.interp(ww / (1 + v / C_KMS), wg, Ts)
            vA[k], eA[k], _, _ = measure(w, Fm[k], Em[k], mA, vgridA, 0.0, half=55.0)
            vB[k], eB[k], _, _ = measure(w, Fm[k], Em[k], modelB, vgridB, v_stack, half=60.0)
        return vA, eA, vB, eB

    vA, eA, vB, eB = run(F, E)
    from astropy.table import Table
    nss = Table.read(LIVE + "/tab_nss_two_body_orbit.ecsv"); orb = nss[[str(x) == "Orbital" for x in nss["solution_type"]]][0]
    el = dict(P_d=float(orb["period"]), e=float(orb["eccentricity"]), tperi_d=float(orb["t_periastron"]), omega_deg=float(orb["arg_periastron"]),
              i_deg=float(orb["inclination"]), a0_mas=float(orb["semi_major_axis"]), plx_mas=float(orb["parallax"]))
    vo = V.v_outer(t, el)[0]
    res = {}
    for lab, vv, ee in (("A_leave_one_out", vA, eA), ("B_parametric_CaT", vB, eB)):
        ok = np.isfinite(vv) & np.isfinite(ee) & (ee < 40)
        r = K_fit(t[ok], vv[ok], ee[ok], el)
        r["n_failed"] = int((~ok).sum())
        m = ok & gg & (np.abs(vg) < 300)
        r["corr_with_gaia"] = float(np.corrcoef(vv[m], vg[m])[0, 1]); r["rms_diff_vs_gaia"] = float(np.std(vv[m] - vg[m] - np.mean(vv[m] - vg[m])))
        r["slope_vs_gaia"] = float(np.polyfit(vg[m], vv[m], 1)[0]); r["sd"] = float(np.std(vv[ok]))
        r["perm"] = perm_p(t[ok], vv[ok], ee[ok], el, rng)
        res[lab] = r
        print(lab, json.dumps(r), flush=True)
    out["real"] = res
    out["epochs"] = [dict(transit_id=tids[k], bjd=float(t[k]), phase=float(ph[k]), v_gaia=float(vg[k]), ev_gaia=float(eg[k]), good_gaia=bool(gg[k]),
                          vA=float(vA[k]), eA=float(eA[k]), vB=float(vB[k]), eB=float(eB[k])) for k in range(len(tids))]

    # ---- injection-recovery through the same code
    inj = {}
    for K_inj in (0.0, 8.2):
        KA, KB, sdA, sdB = [], [], [], []
        for trial in range(10):
            vtrue = v_stack - K_inj * np.sin(2 * np.pi * ph) - 0.7 * vo
            Fs = np.array([tmpl_B(w, pB, vtrue[k]) for k in range(len(t))]) + rng.normal(0, 1, F.shape) * np.where(bad, 0.0, E)
            Fs[bad] = np.nan
            a, ea, b, eb = run(Fs, E)
            for vv, ee, KK, SS in ((a, ea, KA, sdA), (b, eb, KB, sdB)):
                ok = np.isfinite(vv) & np.isfinite(ee) & (ee < 40)
                f1 = V.fit_model(t[ok], vv[ok], ee[ok], inner="fixed", outer=vo[ok])
                KK.append(V.par(f1, "K_b")[0]); SS.append(float(np.std(vv[ok] - vtrue[ok] - np.mean(vv[ok] - vtrue[ok]))))
        inj[f"K_inj={K_inj}"] = dict(n_trials=10, A_K_mean=float(np.mean(KA)), A_K_sd=float(np.std(KA)), B_K_mean=float(np.mean(KB)), B_K_sd=float(np.std(KB)),
                                     A_per_epoch_error_kms=float(np.mean(sdA)), B_per_epoch_error_kms=float(np.mean(sdB)))
        print("injection", K_inj, json.dumps(inj[f"K_inj={K_inj}"]), flush=True)
    out["injection"] = inj

    # ---- differential test with no external template: two disjoint stacks half an orbit apart
    def stack_of(mask):
        n_, d_ = (Fz[mask] * W[mask]).sum(0), W[mask].sum(0)
        g = d_ > 0
        f_ = np.full(len(w), np.nan); e_ = np.full(len(w), np.nan); f_[g] = n_[g] / d_[g]; e_[g] = 1 / np.sqrt(d_[g])
        return f_, e_

    def dv_of(phases):
        a = (phases > 0.05) & (phases < 0.45); b = (phases > 0.55) & (phases < 0.95)
        fa, ea = stack_of(a); fb, eb = stack_of(b)
        g = np.isfinite(fa)
        Ts = gaussian_filter1d(fa[g], 1.0); wg = w[g]
        mA = lambda ww, v: np.interp(ww / (1 + v / C_KMS), wg, Ts)
        d, sd, _, _ = measure(w, fb, eb, mA, np.arange(-60.0, 60.1, 1.0), 0.0, half=50.0)
        return d, sd, int(a.sum()), int(b.sum()), float(np.mean(np.sin(2 * np.pi * phases[a]))), float(np.mean(np.sin(2 * np.pi * phases[b])))

    dv, sdv, na, nb, sa_, sb_ = dv_of(ph)
    nul = np.array([x for x in (dv_of(rng.permutation(ph))[0] for _ in range(400)) if np.isfinite(x)])
    out["stack_difference"] = dict(dv_kms=float(dv), formal_err=float(sdv), n_first_half=na, n_second_half=nb, mean_sin_first=sa_, mean_sin_second=sb_,
                                   K_equivalent=float(dv / (sa_ - sb_)), K_equivalent_err=float(nul.std() / abs(sa_ - sb_)),
                                   null_n=int(len(nul)), null_mean=float(nul.mean()), null_sd=float(nul.std()), null_max=float(nul.max()),
                                   z_empirical=float((dv - nul.mean()) / nul.std()), frac_null_ge=float(np.mean(nul >= dv)),
                                   expected_for_K_8p2=float(8.2 * (sa_ - sb_)))
    print("stack difference:", json.dumps(out["stack_difference"]), flush=True)
    json.dump(out, open(f"{PROJ}/results/dr4_night2_rvs_spectra.json", "w"), indent=1, default=float)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    ok = np.isfinite(vB) & np.isfinite(eB) & (eB < 40) & gg & (np.abs(vg) < 300)
    ax[0].errorbar(vg[ok], vB[ok], eB[ok], fmt="o", ms=3, color="k", alpha=0.6, lw=0.6)
    lim = [15, 100]; ax[0].plot(lim, lim, "r-", lw=0.8); ax[0].set_xlim(lim); ax[0].set_ylim(lim)
    ax[0].set_xlabel("Gaia pipeline epoch RV (km/s)"); ax[0].set_ylabel("RV re-measured from the epoch spectrum (km/s)")
    ax[0].set_title(f"Independent extraction (Ca II template): r = {res['B_parametric_CaT']['corr_with_gaia']:.2f}")
    okb = np.isfinite(vB) & np.isfinite(eB) & (eB < 40)
    f1 = V.fit_model(t[okb], vB[okb], eB[okb], inner="fixed", outer=vo[okb]); Kb, sKb = V.par(f1, "K_b"); S = V.par(f1, "S")[0]; gam = V.par(f1, "gamma")[0]
    s = np.sqrt(eB[okb] ** 2 + f1["jitter"] ** 2)
    ax[1].errorbar(ph[okb], vB[okb] - gam - S * vo[okb], s, fmt="o", ms=3, color="k", alpha=0.6, lw=0.6)
    x = np.linspace(0, 1, 300); ax[1].plot(x, -Kb * np.sin(2 * np.pi * x), "r-", label=f"K = {Kb:.1f} ± {sKb:.1f} km/s")
    ax[1].set_ylim(-45, 45); ax[1].set_xlabel("orbital phase (0 = TESS mid-transit)"); ax[1].set_ylabel("RV − γ − outer orbit (km/s)"); ax[1].legend(fontsize=8)
    ax[1].set_title("Re-measured RVs folded on the TESS ephemeris")
    ax[2].hist(nul, bins=30, color="0.7"); ax[2].axvline(dv, color="r", lw=1.5, label=f"observed {dv:+.1f} km/s")
    ax[2].axvline(out["stack_difference"]["expected_for_K_8p2"], color="b", lw=1, ls="--", label="expected for K = 8.2 km/s")
    ax[2].set_xlabel("velocity of the phase 0.55–0.95 stack relative to the phase 0.05–0.45 stack (km/s)"); ax[2].set_ylabel("shuffled-phase trials")
    ax[2].legend(fontsize=8); ax[2].set_title("Two disjoint stacks, half an orbit apart")
    fig.tight_layout(); fig.savefig(f"{PROJ}/figures/dr4/night2_rvs_spectra.png", dpi=140); plt.close(fig)
    print("written")


if __name__ == "__main__":
    main()
