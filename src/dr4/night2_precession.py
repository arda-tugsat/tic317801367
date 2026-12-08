"""EXPLORATORY (written 2026-12-03 after the DR4 release; NOT pre-registered, NOT hashed).

Question. DR4 gives the outer orbit completely: P = 790 d, i = 73.5 deg, M_c = 0.27 Msun. The inner (transiting) orbit
has i = 87.65 deg. The two planes therefore differ by AT LEAST 14 deg, and a tilted third body makes the inner plane
precess. How fast should the transit impact parameter b be changing, and do eight years of TESS transits show it?

  theory : direct 3-body integration (REBOUND) for every relative node angle dOmega = Omega_in - Omega_out
           -> d(cos i_in)/dt over the TESS years, compared with the secular formula
              d(cos i_in)/dt = -(3/4)(m3/M) (2 pi P_in/P_out^2) (1-e_out^2)^-3/2 cos(i_mut) sin(i_in) sin(i_out) sin(dOmega)
  lc     : the TESS transits re-fitted from the aperture light curves (NOT undetrended, as first written here: the four
           2-min curves on disk were rotation-filtered and flattened with the real transits masked, two_aperture.py:93-97;
           see night2_tdv_uniform.py for the reduction from raw pixels):
           (1) one transit at a time: duration T14 (depth, mid-time and a quadratic baseline free);
           (2) all 18 together: a/R*, b0 and a linear drift db/dt (per-sector dilution, per-transit mid-times and
               baselines free), profile likelihood in db/dt.
  both   : theory + lc, then the range of dOmega the data allow.
Outputs: results/dr4_night2_precession.json, figures/dr4/night2_precession.png
"""
import csv, glob, json, os, sys

import numpy as np

PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
CACHE = "C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache"
LIVE = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live"
P_B = 11.6245058
K_RR = 0.10736            # Rp/R* (paper v3.2 fit, median)
AR0 = 18.854              # a/R* (paper v3.2 fit, median)
U1, U2 = 0.22, 0.31       # limb darkening used in the paper's fit
RAF, DECF = 89.1957802, -17.2489311
RAM, DECM = 89.19241, -17.25420
BTJD0 = 2457000.0
# WRONG AND UNUSED (found by two advisors, confirmed 2026-12-04): the three numbers below are the 16/50/84 % quantiles of ONE
# depth posterior in fitF_317801367.json, not per-sector depths, and the prior built from them is never applied in any fit
# (d['dscale'] is set and never read). No result depends on these four dictionaries. Do not use them.
# Original comment: DEPTH_SCALE is only a weak PRIOR (2 %), used to stop a free depth from trading against duration in a 1.1-day window.
# It is the paper's per-sector depth (F-star aperture, fitF_317801367.json) divided by the undiluted k^2 = 11,527 ppm;
# the FFI sectors have no such fit, so they use the mean of the four 2-minute sectors and a 4 % error.
DEPTH_SCALE = {6: 10874.1 / 11527.1, 33: 11527.1 / 11527.1, 107: 12148.9 / 11527.1, 108: 12148.9 / 11527.1,
               87: 1.0, 98: 1.0, 109: 1.0, 110: 1.0}
DEPTH_FLOOR = {6: 0.0, 33: 0.0, 107: 0.0, 108: 0.0, 87: 0.0, 98: 0.0, 109: 0.0, 110: 0.0}   # never read
DEPTH_SCALE_ERR = {6: 0.02, 33: 0.02, 107: 0.02, 108: 0.02, 87: 0.04, 98: 0.04, 109: 0.04, 110: 0.04}
YEAR = 365.25


# ----------------------------------------------------------------------------------------------------------------- theory
def system_elements():
    """Elements of the outer orbit from the frozen report; masses from results/dr4_night3_masses.json (the adopted ones).

    Changed 2026-12-05 01:3x. Until then this function returned the masses of the first DR4 solution: m2 = 0.1065 (median of
    results/dr4_night2_rv.json, "adopted_1.25") and m3 = 0.2714 (frozen report, companion_mass), where the paper has 0.102 and
    0.263. Every script that integrates one fixed configuration took them from here (night2_planets.py, night3_planets_inner.py,
    night2_advisor_checks.py block D, night2_mimics.py, night2_ecc_mimic.py, and the secular rates of night2_drift_probability.py
    and night3_duration.py). Found by me when a result file held a mass ratio of 0.0785 and the paper printed 0.076; the check
    is night3_planets_masses.py, the record is in the working log (2026-12-05, 00:36 and 01:32). The first version of this file is
    kept as night2_precession_v1_first_solution_masses.py, and the outputs made with it as <name>_v1_first_solution_masses.json."""
    rep = json.load(open(f"{LIVE}/report/report.json"))
    k = rep["B"]["kep"]; post = rep["B"]["kep_posterior"]
    mas = json.load(open(f"{PROJ}/results/dr4_night3_masses.json")); mb = mas["M_Ab"]; mc = mas["branches"]["corr"]["M_B_dark"]
    assert abs(mas["inputs"]["M_star"][0] - 1.25) < 1e-3 and mas["quantiles"] == [2.5, 16, 50, 84, 97.5]
    return dict(P_out=k["P_d"], e_out=k["e"], i_out=k["i_deg"], w_out=k["omega_deg"], M0=k["M0"],
                i_out_q=post["i_deg"], m3=mc[2], m3_q=mc, m1=1.25, m2=mb[2], m2_q=mb)


def nbody_dcosi(dOm_deg, i_in_deg, el, t_span=(1.4, 9.4), n_yr=12.0, e_in=0.0):
    """Mean d(cos i_in)/dt [1/yr] over t_span (years after J2017.5), and i_mut, from a direct integration."""
    import rebound
    sim = rebound.Simulation(); sim.G = 4 * np.pi ** 2
    sim.integrator = "whfast"; sim.dt = (P_B / YEAR) / 40.0
    sim.add(m=el["m1"])
    sim.add(m=el["m2"], P=P_B / YEAR, e=e_in, inc=np.radians(i_in_deg), Omega=np.radians(dOm_deg), omega=0.0, M=0.3)
    sim.add(m=el["m3"], P=el["P_out"] / YEAR, e=el["e_out"], inc=np.radians(el["i_out"]), Omega=0.0,
            omega=np.radians(el["w_out"]), M=el["M0"])
    sim.move_to_com()
    ts = np.arange(0.0, n_yr, P_B / YEAR)
    ci = np.empty(len(ts))
    for j, t in enumerate(ts):
        sim.integrate(t)
        p = sim.particles
        r = np.array([p[1].x - p[0].x, p[1].y - p[0].y, p[1].z - p[0].z]); v = np.array([p[1].vx - p[0].vx, p[1].vy - p[0].vy, p[1].vz - p[0].vz])
        h = np.cross(r, v); ci[j] = h[2] / np.linalg.norm(h)
    m = (ts >= t_span[0]) & (ts <= t_span[1])
    slope = np.polyfit(ts[m], ci[m], 1)[0]
    wig = float(np.std(ci[m] - np.polyval(np.polyfit(ts[m], ci[m], 1), ts[m])))
    n1 = np.array([np.sin(np.radians(i_in_deg)) * np.sin(np.radians(dOm_deg)), -np.sin(np.radians(i_in_deg)) * np.cos(np.radians(dOm_deg)), np.cos(np.radians(i_in_deg))])
    n2 = np.array([0.0, -np.sin(np.radians(el["i_out"])), np.cos(np.radians(el["i_out"]))])
    return float(slope), float(np.degrees(np.arccos(np.clip(n1 @ n2, -1, 1)))), wig, ts, ci


def secular_dcosi(dOm_deg, i_in_deg, el):
    M = el["m1"] + el["m2"] + el["m3"]
    i1, i2, dO = np.radians(i_in_deg), np.radians(el["i_out"]), np.radians(dOm_deg)
    cim = np.cos(i1) * np.cos(i2) + np.sin(i1) * np.sin(i2) * np.cos(dO)
    rate = 0.75 * (el["m3"] / M) * 2 * np.pi * (P_B / YEAR) / (el["P_out"] / YEAR) ** 2 / (1 - el["e_out"] ** 2) ** 1.5
    # nodal regression: d n1/dt = -rate * cos(i_mut) * (n2 x n1)  ->  d(cos i1)/dt = -rate cos(i_mut) sin i1 sin i2 sin(dOmega)
    return -rate * cim * np.sin(i1) * np.sin(i2) * np.sin(dO), rate


def theory(out):
    el = system_elements()
    out["elements"] = {k: v for k, v in el.items()}
    grid = np.arange(0, 360, 5.0)
    res = {}
    for i_in in (87.65, 180 - 87.65):
        rows = []
        for d in grid:
            s, im, wig, _, _ = nbody_dcosi(d, i_in, el)
            sa, rate = secular_dcosi(d, i_in, el)
            sign = 1.0 if np.cos(np.radians(i_in)) > 0 else -1.0       # b = aR |cos i|
            rows.append(dict(dOmega=float(d), i_mut=im, dcosi_nbody=s, dcosi_secular=float(sa), dbdt_nbody=float(AR0 * s * sign),
                             didt_deg_nbody=float(-np.degrees(s) / np.sin(np.radians(i_in))), wiggle_cosi=wig))
        res[f"i_in={i_in:.2f}"] = rows
        a = np.array([[r["dcosi_nbody"], r["dcosi_secular"]] for r in rows])
        print(f"i_in {i_in:.2f}: N-body vs secular slope: max |diff| {np.max(np.abs(a[:, 0] - a[:, 1])):.2e} /yr, max |slope| {np.max(np.abs(a[:, 0])):.2e} /yr "
              f"(= {np.degrees(np.max(np.abs(a[:, 0]))):.3f} deg/yr, db/dt up to {AR0 * np.max(np.abs(a[:, 0])):.3f} /yr); short-period wiggle in cos i: {np.max([r['wiggle_cosi'] for r in rows]):.1e}")
    out["theory"] = res
    M = el["m1"] + el["m2"] + el["m3"]
    out["precession_rate_deg_per_yr_at_cos_imut_1"] = float(np.degrees(secular_dcosi(0, 87.65, el)[1]))
    out["nodal_period_yr_at_cos_imut_1"] = float(360.0 / out["precession_rate_deg_per_yr_at_cos_imut_1"])
    out["i_mut_min_deg"] = dict(i_in_87p65=float(87.65 - el["i_out"]), i_in_92p35=float(92.35 - el["i_out"]),
                                i_out_q=el["i_out_q"], min_q_87p65=[float(87.65 - x) for x in el["i_out_q"][::-1]])
    return el


# -------------------------------------------------------------------------------------------------------------- light curves
def rot_clean(t, f):
    """Same step as src/system_search.py: remove the neighbour M dwarf's 0.45-d spot signal (4-d segments, 60 phase bins)."""
    from astropy.timeseries import LombScargle
    ok = np.isfinite(f)
    freq = np.linspace(1 / 0.47, 1 / 0.43, 4000)
    prot = 1 / freq[np.argmax(LombScargle(t[ok], f[ok]).power(freq))]
    model = np.zeros_like(f)
    seg = np.r_[0, np.where(np.diff(t) > 0.5)[0] + 1, len(t)]
    for a, b in zip(seg[:-1], seg[1:]):
        edges = np.arange(t[a], t[b - 1] + 4, 4.0)
        for e0, e1 in zip(edges[:-1], edges[1:]):
            m = (t >= e0) & (t < e1); m[:a] = False; m[b:] = False
            if m.sum() < 50:
                continue
            ph = ((t[m] / prot) % 1 * 60).astype(int)
            med = np.array([np.nanmedian(f[m][ph == k]) if np.any(ph == k) else np.nan for k in range(60)])
            med = np.where(np.isfinite(med), med, np.nanmedian(f[m]))
            model[m] = med[ph] - np.nanmedian(f[m])
    return f - model, prot


def tesscut_lc(sector):
    import lightkurve as lk
    fn = sorted(glob.glob(f"{CACHE}/tesscut/tess-s{sector:04d}-*_11x11_astrocut.fits"))[0]
    tpf = lk.TessTargetPixelFile(fn, quality_bitmask="hard")
    F = tpf.flux.value.astype(float); t = tpf.time.value
    ok = np.isfinite(t) & np.all(np.isfinite(F.reshape(len(t), -1)), axis=1)
    t, F = t[ok], F[ok]
    ny, nx = F.shape[1:]; yy, xx = np.mgrid[0:ny, 0:nx]
    cf, rf = [float(np.atleast_1d(v)[0]) for v in tpf.wcs.world_to_pixel_values(RAF, DECF)]
    cm, rm = [float(np.atleast_1d(v)[0]) for v in tpf.wcs.world_to_pixel_values(RAM, DECM)]
    dF = np.hypot(xx - cf, yy - rf); dM = np.hypot(xx - cm, yy - rm)
    ap = (dF < 1.05) & (dF < dM); bk = (dF > 3.5) & (dM > 3.5)
    flux = (F[:, ap] - np.median(F[:, bk], axis=1)[:, None]).sum(1)
    return t, flux / np.nanmedian(flux)


def load_transits(half=0.55, clean=True):
    tt = list(csv.DictReader(open(f"{PROJ}/paper/data/transit_times.csv")))
    data = {}
    for s in (6, 33, 107, 108):
        z = np.load(f"{PROJ}/results/apA_317801367_s{s}.npz")
        t, f = z["t"], z["f"]; ok = np.isfinite(t) & np.isfinite(f)
        data[s] = (t[ok], f[ok] / np.nanmedian(f[ok]), 120.0)
    for s in (87, 98, 109, 110):
        t, f = tesscut_lc(s); data[s] = (t, f, 200.0)
    if 98 in data and not any(abs(data[98][0] - (float(r["tc_bjd_tdb"]) - BTJD0)).min() < 0.05 for r in tt if int(r["sector"]) == 98 and int(r["epoch"]) >= 220):
        try:                                                    # S98 in the paper's light curve spans two cutouts
            z = np.load(f"{PROJ}/results/system_lc_317801367.npz")
            print("note: cached S98 cutout does not cover epochs 220-221; those two transits are taken from the detrended system_lc")
            m = z["s"] == 98; data["98b"] = (z["t"][m], z["f"][m], 200.0)
        except Exception as e:
            print("S98 second half unavailable:", e)
    tr = []
    for r in tt:
        s = int(r["sector"]); tc = float(r["tc_bjd_tdb"]) - BTJD0
        key = s
        if s == 98 and np.abs(data[98][0] - tc).min() > 0.05 and "98b" in data:
            key = "98b"
        t, f, cad = data[key]
        w = np.abs(t - tc) < half
        if w.sum() < 60:
            print(f"epoch {r['epoch']} S{s}: only {w.sum()} points, skipped"); continue
        tr.append(dict(epoch=int(r["epoch"]), sector=s, key=str(key), tc0=tc, tc_mid=tc, t=t[w].copy(), f=f[w].copy(), cad=cad, predetrended=(key == "98b")))
    if clean:                                                   # spot-signal removal on the full sector, then re-cut
        cleaned = {}
        for key, (t, f, cad) in data.items():
            cleaned[key] = (t, f, cad) if key == "98b" else (t, rot_clean(t, f)[0], cad)
        for d in tr:
            t, f, cad = cleaned[int(d["key"]) if d["key"].isdigit() else d["key"]]
            w = np.abs(t - d["tc0"]) < half
            d["t"], d["f"] = t[w].copy(), f[w].copy()
    for d in tr:
        d["year"] = 2000.0 + (d["tc0"] + BTJD0 - 2451545.0) / YEAR
        # depth scale: measured photometric dilution of the transit relative to the F-star-only light curve.
        # 2-min apertures: undiluted in fit_fstar (f -> 1-(1-f)/fracA) so the scale is 1; the paper's fit gives
        # depth 11,527 ppm for the F star alone. For each sector i use the paper's per-sector depth_ppm / 11527.
        d["dscale"] = DEPTH_SCALE.get(d["sector"], 0.95); d["dscale_err"] = DEPTH_SCALE_ERR.get(d["sector"], 0.04)
    return tr


def shape(t, tc, b, aR, cad, k=K_RR):
    """Transit model minus 1 (<= 0), exposure-integrated."""
    import batman
    pm = batman.TransitParams()
    pm.t0, pm.per, pm.rp, pm.a, pm.ecc, pm.w = tc, P_B, k, aR, 0.0, 90.0
    pm.inc = np.degrees(np.arccos(np.clip(b / aR, -1, 1))); pm.u, pm.limb_dark = [U1, U2], "quadratic"
    return batman.TransitModel(pm, t, supersample_factor=5 if cad > 150 else 3, exp_time=cad / 86400.0).light_curve(pm) - 1.0


def t14_of(b, aR, k=K_RR):
    inc = np.arccos(np.clip(b / aR, -1, 1))
    return P_B / np.pi * np.arcsin(np.sqrt(np.clip((1 + k) ** 2 - b ** 2, 0, None)) / aR / np.sin(inc)) * 24.0


def lin_solve(cols, y):
    A = np.column_stack(cols)
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ c
    return c, r


def fit_single(d, b, aR):
    """Best chi2 over mid-time for a given b: linear in (c0, c1, c2, depth scale)."""
    from scipy.optimize import minimize_scalar
    x = d["t"] - d["tc0"]

    def chi(dtc):
        g = shape(d["t"], d["tc0"] + dtc, b, aR, d["cad"])
        c, r = lin_solve([np.ones_like(x), x, x ** 2, g], d["f"])
        return float(r @ r), c

    best = minimize_scalar(lambda z: chi(z)[0], bounds=(-0.03, 0.03), method="bounded", options=dict(xatol=2e-5))
    c2, c = chi(best.x)
    return c2, best.x, c


def beta_red(res, cad, t_bin_min=30.0):
    """Red-noise factor: binned rms / (white rms / sqrt(n))."""
    n = max(int(round(t_bin_min * 60 / cad)), 2)
    m = len(res) // n
    if m < 6:
        return 1.0
    binned = res[:m * n].reshape(m, n).mean(1)
    return float(max(1.0, np.std(binned) / (np.std(res) / np.sqrt(n)) * np.sqrt((m - 1) / m)))


def lc(out):
    tr = load_transits()
    print("transits loaded:", [(d["epoch"], d["sector"], len(d["t"]), d["predetrended"]) for d in tr])
    bgrid = np.arange(0.30, 1.085, 0.01)
    rows = []
    for d in tr:
        chi = np.array([fit_single(d, b, AR0)[0] for b in bgrid])
        ib = int(np.argmin(chi)); c2, dtc, c = fit_single(d, bgrid[ib], AR0)
        g = shape(d["t"], d["tc0"] + dtc, bgrid[ib], AR0, d["cad"])
        x = d["t"] - d["tc0"]; res = d["f"] - np.column_stack([np.ones_like(x), x, x ** 2, g]) @ c
        s2 = float(np.sum(res ** 2) / (len(res) - 5)); beta = beta_red(res, d["cad"])
        dchi = (chi - chi.min()) / (s2 * beta ** 2)
        T = t14_of(bgrid, AR0)
        ok = dchi < 1.0
        lo, hi = bgrid[ok].min(), bgrid[ok].max()
        d.update(sigma=np.sqrt(s2) * beta, beta=beta)
        rows.append(dict(epoch=d["epoch"], sector=d["sector"], year=d["year"], n=len(d["t"]), rms_ppm=float(np.sqrt(s2) * 1e6), beta=beta,
                         b=float(bgrid[ib]), b_lo=float(lo), b_hi=float(hi), T14_h=float(T[ib]), T14_lo=float(T[ok].min()), T14_hi=float(T[ok].max()),
                         depth_scale=float(c[3]), dtc_min=float(dtc * 1440), edge=bool(ib in (0, len(bgrid) - 1)), predetrended=d["predetrended"]))
        r = rows[-1]
        print(f"  E{r['epoch']:3d} S{r['sector']:3d} {r['year']:.2f}  T14 = {r['T14_h']:.2f} (+{r['T14_hi'] - r['T14_h']:.2f}/-{r['T14_h'] - r['T14_lo']:.2f}) h  b = {r['b']:.2f} [{r['b_lo']:.2f},{r['b_hi']:.2f}]"
              f"  depth scale {r['depth_scale']:.2f}  rms {r['rms_ppm']:.0f} ppm  beta {beta:.2f}  dtc {r['dtc_min']:+.1f} min")
    out["single"] = rows
    y = np.array([r["T14_h"] for r in rows]); e = np.array([max(0.5 * (r["T14_hi"] - r["T14_lo"]), 0.02) for r in rows]); yr = np.array([r["year"] for r in rows])
    x = yr - np.average(yr, weights=1 / e ** 2)
    A = np.column_stack([np.ones_like(x), x]) / e[:, None]
    cov = np.linalg.inv(A.T @ A); beta_ = cov @ (A.T @ (y / e)); chi2 = float(np.sum(((y - beta_[0] - beta_[1] * x) / e) ** 2))
    infl = max(1.0, np.sqrt(chi2 / (len(y) - 2)))
    out["single_trend"] = dict(T14_mean_h=float(beta_[0]), dT14dt_min_per_yr=float(beta_[1] * 60), sigma_min_per_yr=float(np.sqrt(cov[1, 1]) * 60 * infl),
                               chi2=chi2, dof=len(y) - 2, error_inflation=float(infl), chi2_const=float(np.sum(((y - np.average(y, weights=1 / e ** 2)) / e) ** 2)))
    print("single-transit durations, linear trend:", json.dumps(out["single_trend"]))

    # ---- global fit: a/R*, b0, db/dt shared; per-sector dilution; per-transit mid-time and quadratic baseline
    from scipy.optimize import least_squares
    groups = sorted({d["sector"] for d in tr})
    t_ref = float(np.mean([d["year"] for d in tr]))

    def resid(p, bdot, want=False):
        """Run-1 design (restored 23:39 after two failed variants, see 08 log): a/R*, b0 and the drift shared; ONE depth
        scale per sector (the dilution is constant within a sector); per-transit mid-time and quadratic baseline."""
        aR, b0 = p[0], p[1]; dtc = p[2:]
        rs, scales = [], {}
        for gsec in groups:
            members = [(j, d) for j, d in enumerate(tr) if d["sector"] == gsec]
            ntot = sum(len(d["t"]) for _, d in members); pos = 0
            G = np.zeros(ntot); B = np.zeros((ntot, 3 * len(members))); Y = np.zeros(ntot); S = np.zeros(ntot)
            for m_i, (j, d) in enumerate(members):
                n = len(d["t"]); x = d["t"] - d["tc0"]
                bj = b0 + bdot * (d["year"] - t_ref)
                G[pos:pos + n] = shape(d["t"], d["tc0"] + dtc[j], min(max(bj, 0.0), 1.2), aR, d["cad"])
                B[pos:pos + n, 3 * m_i:3 * m_i + 3] = np.column_stack([np.ones(n), x, x ** 2])
                Y[pos:pos + n] = d["f"]; S[pos:pos + n] = d["sigma"]; pos += n
            A = np.column_stack([B, G]) / S[:, None]
            c, *_ = np.linalg.lstsq(A, Y / S, rcond=None)
            rs.append(Y / S - A @ c); scales[gsec] = float(c[-1])
        r = np.concatenate(rs)
        return (r, scales) if want else r

    def fit(bdot, p0):
        lo = np.r_[14.0, 0.0, np.full(len(tr), -0.03)]; hi = np.r_[26.0, 1.08, np.full(len(tr), 0.03)]
        sol = least_squares(resid, np.clip(p0, lo + 1e-6, hi - 1e-6), args=(bdot,), bounds=(lo, hi),
                            x_scale=np.r_[1.0, 0.05, np.full(len(tr), 2e-3)], diff_step=1e-4)
        return sol

    p0 = np.r_[AR0, 0.77, np.array([r["dtc_min"] / 1440 for r in rows])]
    base = fit(0.0, p0)
    grid = np.arange(-0.060, 0.0601, 0.003)
    prof = []
    order = np.argsort(np.abs(grid))
    sols = {}
    for i in order:
        near = min(sols, key=lambda g_: abs(g_ - grid[i])) if sols else None
        sol = fit(grid[i], sols[near].x if near is not None else base.x)
        sols[grid[i]] = sol
    for gv in grid:
        sol = sols[gv]; prof.append(dict(bdot=float(gv), chi2=float(2 * sol.cost), aR=float(sol.x[0]), b0=float(sol.x[1])))
        print(f"  db/dt {gv:+.3f} /yr: chi2 {2 * sol.cost:9.2f}  a/R* {sol.x[0]:.2f}  b0 {sol.x[1]:.3f}", flush=True)
    c2 = np.array([p["chi2"] for p in prof]); n_pts = sum(len(d["t"]) for d in tr)
    j = int(np.argmin(c2))
    sel = slice(max(j - 2, 0), min(j + 3, len(grid)))
    a2, a1, a0 = np.polyfit(grid[sel], c2[sel], 2)
    best = -a1 / (2 * a2); sig = 1 / np.sqrt(a2) if a2 > 0 else float("nan")
    _, scales = resid(sols[grid[j]].x, grid[j], want=True)
    aR_b, b0_b = sols[grid[j]].x[:2]
    didt = -np.degrees(best / aR_b) / np.sin(np.arccos(min(b0_b / aR_b, 1.0)))
    out["global"] = dict(n_points=int(n_pts), n_transits=len(tr), t_ref_year=t_ref, profile=prof, bdot=float(best), bdot_sigma=float(sig),
                         chi2_min=float(c2.min()), chi2_at_zero=float(np.interp(0.0, grid, c2)), dchi2_zero=float(np.interp(0.0, grid, c2) - (a0 - a1 ** 2 / (4 * a2))),
                         aR=float(aR_b), b0=float(b0_b), dilution_scale=scales, d_abs_cosi_dt=float(best / aR_b), sigma_d_abs_cosi_dt=float(sig / aR_b),
                         didt_deg_per_yr=float(didt), sigma_didt_deg_per_yr=float(np.degrees(sig / aR_b)),
                         T14_h=float(t14_of(b0_b, aR_b)), constraints="a/R* (bounded 14-26), b0, one drift; one depth per sector; mid-time and quadratic baseline per transit")
    print("GLOBAL:", json.dumps({k: v for k, v in out["global"].items() if k != "profile"}))
    return tr


def combine(out):
    g = out["global"]; el = out["elements"]
    allowed = {}
    for key, rows in out["theory"].items():
        ok = []
        for r in rows:
            sign = 1.0 if "87.65" in key else -1.0
            pred = g["aR"] * r["dcosi_nbody"] * sign
            z = (pred - g["bdot"]) / g["bdot_sigma"]
            r["z_vs_tess"] = float(z); r["dbdt_pred"] = float(pred)
            if abs(z) < 2:
                ok.append((r["dOmega"], r["i_mut"]))
        allowed[key] = ok
        print(key, "dOmega allowed at 2 sigma:", [(int(a), round(b, 1)) for a, b in ok])
    out["allowed_2sigma"] = allowed
    n_tot = sum(len(v) for v in out["theory"].values()); n_ok = sum(len(v) for v in allowed.values())
    out["fraction_of_node_angles_allowed"] = n_ok / n_tot


def figure(out, tr):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    rows = out["single"]
    yr = np.array([r["year"] for r in rows]); y = np.array([r["T14_h"] for r in rows])
    ax[0].errorbar(yr, y, [y - np.array([r["T14_lo"] for r in rows]), np.array([r["T14_hi"] for r in rows]) - y], fmt="o", color="k", ms=4, lw=0.9)
    st = out["single_trend"]; xx = np.linspace(yr.min() - 0.3, yr.max() + 0.3, 50)
    xm = np.average(yr, weights=1 / np.array([max(0.5 * (r["T14_hi"] - r["T14_lo"]), 0.02) for r in rows]) ** 2)
    ax[0].plot(xx, st["T14_mean_h"] + st["dT14dt_min_per_yr"] / 60 * (xx - xm), "r-", label=f"trend {st['dT14dt_min_per_yr']:+.2f} ± {st['sigma_min_per_yr']:.2f} min/yr")
    ax[0].set_xlabel("year"); ax[0].set_ylabel("transit duration T14 (h)"); ax[0].set_title("18 TESS transits, fitted one at a time"); ax[0].legend(fontsize=8)
    g = out["global"]; pr = g["profile"]
    ax[1].plot([p["bdot"] for p in pr], np.array([p["chi2"] for p in pr]) - g["chi2_min"], "ko-", ms=3)
    ax[1].axvline(0, color="grey", lw=0.6); ax[1].set_ylim(-1, 40)
    ax[1].set_xlabel("db/dt (per year)"); ax[1].set_ylabel("Δχ²"); ax[1].set_title(f"All transits together: db/dt = {g['bdot']:+.4f} ± {g['bdot_sigma']:.4f} /yr")
    for key, rows_t in out["theory"].items():
        ax[2].plot([r["dOmega"] for r in rows_t], [r["dbdt_pred"] for r in rows_t], "-", label=f"3-body prediction, {key.replace('i_in=', 'i_in = ')}°")
    ax[2].axhspan(g["bdot"] - 2 * g["bdot_sigma"], g["bdot"] + 2 * g["bdot_sigma"], color="orange", alpha=0.35, label="TESS, ±2σ")
    ax[2].set_xlabel("ΔΩ = node of inner orbit − node of outer orbit (deg)"); ax[2].set_ylabel("db/dt (per year)"); ax[2].legend(fontsize=7)
    ax[2].set_title("Precession the third star should cause")
    fig.tight_layout(); os.makedirs(f"{PROJ}/figures/dr4", exist_ok=True); fig.savefig(f"{PROJ}/figures/dr4/night2_precession.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "both"
    out = {}
    if what in ("theory", "both"):
        theory(out)
    tr = None
    if what in ("lc", "both"):
        tr = lc(out)
    if what == "both":
        combine(out); figure(out, tr)
    json.dump(out, open(f"{PROJ}/results/dr4_night2_precession{'' if what == 'both' else '_' + what}.json", "w"), indent=1, default=float)
    print("written")
