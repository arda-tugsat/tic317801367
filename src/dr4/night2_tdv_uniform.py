"""EXPLORATORY (2026-12-04; NOT pre-registered): the duration drift once more, with ONE reduction for all sectors and a
joint fit whose significance is calibrated on fake transit trains. Written in answer to the referee's finding that the
2-min light curves used before were already flattened around the real transits, and to both critics' request that the
joint fit be calibrated.

Data, treated identically for all eight sectors and for real and fake transits:
  raw aperture sums - 2-min sectors (6, 33, 107, 108) from the target-pixel files with the paper's aperture pixels;
  200-s sectors (87, 98, 109, 110) from the FFI cutouts (1.05-pixel aperture, local background). No flattening.
  All 18 transits have enough coverage and are used.
Two treatments of the neighbour's 0.45-d spot signal, both run:
  "pre"   phase-binned spot model subtracted from the whole sector first (rot_clean), then a quadratic baseline;
  "harm"  nothing subtracted; quadratic baseline plus two harmonics of the spot period fitted WITH each transit.
Joint model: a/R*, b0 and db/dt shared by all transits; one depth per sector; mid-time and baseline per transit.
Calibration: fake trains (one fake transit per orbit in every sector, at a phase away from the real transits and from
phase 0.5), constant impact parameter -> the distribution of the fitted db/dt when nothing drifts; and trains with a
drift of -0.011 /yr -> is a real drift recovered? Fakes are multiplied into the raw flux before anything else is done.
Output: results/dr4_night2_tdv_uniform.json
"""
import csv, glob, json, os, sys, time

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N

PROJ = N.PROJ
LIVE = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live"
RAWNPZ = f"{LIVE}/night2_raw_lcs.npz"
AR0, B_MEAN = 18.85, 0.757
T0_BTJD = 2458475.81296 - N.BTJD0           # reference mid-transit (paper ephemeris)
HALF = 0.55
BGRID = np.arange(0.30, 1.085, 0.01)
PHASES = tuple(np.round(np.r_[np.arange(0.07, 0.431, 0.024), np.arange(0.57, 0.931, 0.024)], 4))
SECTORS = (6, 33, 87, 98, 107, 108, 109, 110)


def build_raw():
    import lightkurve as lk
    out = {}
    for s in (6, 33, 107, 108):
        fn = glob.glob(f"{N.CACHE}/mastDownload/TESS/*s{s:04d}-0000000317801371*/*_tp.fits")[0]
        tpf = lk.read(fn, quality_bitmask="hard")
        z = np.load(f"{PROJ}/results/apA_317801367_s{s}.npz")
        t = tpf.time.value; F = tpf.flux.value.astype(float)
        ok = np.isfinite(t) & np.all(np.isfinite(F.reshape(len(t), -1)), axis=1); t, F = t[ok], F[ok]
        m = np.zeros(F.shape[1:], bool)
        for c, r in z["ap_pixels"]:
            m[int(r - tpf.row), int(c - tpf.column)] = True
        f = F[:, m].sum(1)
        out[f"t{s}"], out[f"f{s}"], out[f"c{s}"] = t, f / np.nanmedian(f), 120.0
    for s in (87, 98, 109, 110):
        t, f = N.tesscut_lc(s)
        out[f"t{s}"], out[f"f{s}"], out[f"c{s}"] = t, f, 200.0
    np.savez(RAWNPZ, **out)


def load_raw():
    z = np.load(RAWNPZ)
    return {s: (z[f"t{s}"], z[f"f{s}"], float(z[f"c{s}"])) for s in SECTORS}


def spot_period(t, f):
    from astropy.timeseries import LombScargle
    ok = np.isfinite(f); freq = np.linspace(1 / 0.47, 1 / 0.43, 4000)
    return float(1 / freq[np.argmax(LombScargle(t[ok], f[ok]).power(freq))])


def base_cols(x, prot, mode):
    c = [np.ones_like(x), x, x ** 2]
    if mode == "harm":
        w = 2 * np.pi * x / prot
        c += [np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)]
    return c


def fit_single(d, b, aR, mode):
    x = d["t"] - d["tc0"]; cols = base_cols(x, d["prot"], mode)

    def chi(dtc):
        g = N.shape(d["t"], d["tc0"] + dtc, b, aR, d["cad"])
        A = np.column_stack(cols + [g]); c, *_ = np.linalg.lstsq(A, d["f"], rcond=None); r = d["f"] - A @ c
        return float(r @ r), c, r

    best = minimize_scalar(lambda z_: chi(z_)[0], bounds=(-0.03, 0.03), method="bounded", options=dict(xatol=2e-5))
    c2, c, r = chi(best.x)
    return c2, best.x, c, r


def singles(tr, mode):
    for d in tr:
        chi = np.array([fit_single(d, b, AR0, mode)[0] for b in BGRID]); i = int(np.argmin(chi))
        c2, dtc, c, r = fit_single(d, BGRID[i], AR0, mode)
        npar = len(c) + 2
        d.update(b_single=float(BGRID[i]), T14=float(N.t14_of(BGRID[i], AR0)), dtc=float(dtc), depth=float(c[-1]), edge=bool(i in (0, len(BGRID) - 1)),
                 sigma=float(np.sqrt(c2 / max(len(r) - npar, 1)) * N.beta_red(r, d["cad"])))
    return tr


def joint(tr, mode, starts=(0.0, -0.012)):
    groups = sorted({d["sector"] for d in tr}); t_ref = float(np.mean([d["year"] for d in tr]))

    def resid(p, want=False):
        aR, b0, bdot = p[0], p[1], p[2]; dtc = p[3:]; rs, sc = [], {}
        for gsec in groups:
            mem = [(j, d) for j, d in enumerate(tr) if d["sector"] == gsec]
            blocks, G, Y, S = [], [], [], []
            for j, d in mem:
                x = d["t"] - d["tc0"]; bj = min(max(b0 + bdot * (d["year"] - t_ref), 0.0), 1.2)
                G.append(N.shape(d["t"], d["tc0"] + dtc[j], bj, aR, d["cad"])); blocks.append(np.column_stack(base_cols(x, d["prot"], mode)))
                Y.append(d["f"]); S.append(np.full(len(x), d["sigma"]))
            ntot = sum(len(y) for y in Y); nb = blocks[0].shape[1]
            B = np.zeros((ntot, nb * len(mem))); pos = 0
            for k, bl in enumerate(blocks):
                B[pos:pos + len(bl), nb * k:nb * (k + 1)] = bl; pos += len(bl)
            Gc, Yc, Sc = np.concatenate(G), np.concatenate(Y), np.concatenate(S)
            A = np.column_stack([B, Gc]) / Sc[:, None]; c, *_ = np.linalg.lstsq(A, Yc / Sc, rcond=None)
            rs.append(Yc / Sc - A @ c); sc[gsec] = float(c[-1])
        r = np.concatenate(rs)
        return (r, sc) if want else r

    n = len(tr); lo = np.r_[14.0, 0.0, -0.08, np.full(n, -0.03)]; hi = np.r_[26.0, 1.08, 0.08, np.full(n, 0.03)]
    best = None
    for b_start in starts:
        p0 = np.r_[AR0, 0.77, b_start, np.clip([d["dtc"] for d in tr], -0.029, 0.029)]
        sol = least_squares(resid, np.clip(p0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), x_scale=np.r_[1.0, 0.05, 0.005, np.full(n, 2e-3)], diff_step=1e-4)
        if best is None or sol.cost < best.cost:
            best = sol
    J = best.jac; cov = np.linalg.pinv(J.T @ J)
    # the same fit with the drift forced to zero, for the chi-square difference
    def resid0(q):
        return resid(np.r_[q[0], q[1], 0.0, q[2:]])
    s0 = least_squares(resid0, np.r_[best.x[0], best.x[1], best.x[3:]], bounds=(np.r_[lo[:2], lo[3:]], np.r_[hi[:2], hi[3:]]), x_scale=np.r_[1.0, 0.05, np.full(n, 2e-3)], diff_step=1e-4)
    _, sc = resid(best.x, want=True)
    return dict(aR=float(best.x[0]), b0=float(best.x[1]), bdot=float(best.x[2]), bdot_formal=float(np.sqrt(cov[2, 2])), chi2=float(2 * best.cost), dchi2_zero=float(2 * s0.cost - 2 * best.cost),
                n_transits=n, n_points=int(sum(len(d["t"]) for d in tr)), t_ref=t_ref, depth_scale=sc, at_bound=bool(abs(abs(best.x[2]) - 0.08) < 1e-4 or best.x[0] < 14.05 or best.x[0] > 25.95))


def year_of(tc):
    return 2000.0 + (tc + N.BTJD0 - 2451545.0) / N.YEAR


def windows(data, tcs, prots):
    """cut +-HALF around each (sector, tc); keep those with enough coverage"""
    tr = []
    for s, tc, tag in tcs:
        t, f, cad = data[s]
        w = np.abs(t - tc) < HALF
        n_exp = 2 * HALF * 86400 / cad
        ing = np.sum(np.abs(t - (tc - 0.079)) < 0.02); egr = np.sum(np.abs(t - (tc + 0.079)) < 0.02)
        if w.sum() < 0.6 * n_exp or ing < 3 or egr < 3:
            continue
        tr.append(dict(sector=s, tc0=float(tc), t=t[w].copy(), f=f[w].copy(), cad=cad, year=year_of(tc), prot=prots[s], tag=tag))
    return tr


def real_tcs(data):
    out = []
    for r in csv.DictReader(open(f"{PROJ}/paper/data/transit_times.csv")):
        s = int(r["sector"]); tc = float(r["tc_bjd_tdb"]) - N.BTJD0
        if np.abs(data[s][0] - tc).min() < 0.05:
            out.append((s, tc, int(r["epoch"])))
    return out


def reduce_(data, mode):
    """apply the chosen spot treatment to whole sectors"""
    if mode == "pre":
        return {s: (t, N.rot_clean(t, f)[0], cad) for s, (t, f, cad) in data.items()}
    return data


def train(args):
    """one fake train: returns the joint-fit result (runs in a worker process)"""
    phase, bdot_true, mode, depth_scale, prots, t_ref = args
    data = load_raw(); tcs = []; inj = {}
    for s, (t, f, cad) in data.items():
        mult = np.ones_like(f)
        e0 = np.ceil((t.min() - T0_BTJD) / N.P_B - phase)
        for n in range(int(e0), int(e0) + 4):
            tc = T0_BTJD + (n + phase) * N.P_B
            if not (t.min() + 0.6 < tc < t.max() - 0.6):
                continue
            b = B_MEAN + bdot_true * (year_of(tc) - t_ref)
            w = np.abs(t - tc) < 0.3
            mult[w] *= 1.0 + depth_scale[s] * N.shape(t[w], tc, b, AR0, cad)
            tcs.append((s, tc, f"fake{n}"))
        inj[s] = (t, f * mult, cad)
    tr = singles(windows(reduce_(inj, mode), tcs, prots), mode)
    if len(tr) < 8:
        return None
    j = joint(tr, mode)
    yr = np.array([d["year"] for d in tr]); T = np.array([d["T14"] for d in tr]); true = np.array([N.t14_of(B_MEAN + bdot_true * (y - t_ref), AR0) for y in yr])
    j.update(phase=float(phase), bdot_true=float(bdot_true), mode=mode, single_dT14_min=[float(x) for x in (T - true) * 60], single_sector=[int(d["sector"]) for d in tr],
             single_slope_min_per_yr=float(np.polyfit(yr, (T - true) * 60, 1)[0]) if np.ptp(yr) > 1 else float("nan"))
    return j


def main():
    from multiprocessing import Pool
    t0 = time.time()
    if not os.path.exists(RAWNPZ):
        build_raw()
    data = load_raw()
    prots = {s: spot_period(t, f) for s, (t, f, cad) in data.items()}
    print("spot periods (d):", {s: round(p, 4) for s, p in prots.items()}, f"[{time.time() - t0:.0f}s]", flush=True)
    out = dict(prots=prots, phases=list(map(float, PHASES)), modes={})
    with Pool(6) as pool:
        for mode in ("pre", "harm"):
            tr = singles(windows(reduce_(data, mode), real_tcs(data), prots), mode)
            jr = joint(tr, mode)
            rows = [dict(epoch=d["tag"], sector=d["sector"], year=d["year"], T14_h=d["T14"], b=d["b_single"], depth=d["depth"], sigma_ppm=d["sigma"] * 1e6, edge=d["edge"]) for d in tr]
            print(f"[{mode}] REAL joint: db/dt {jr['bdot']:+.4f} (formal {jr['bdot_formal']:.4f}), a/R* {jr['aR']:.2f}, b0 {jr['b0']:.3f}, dchi2 vs no drift {jr['dchi2_zero']:.1f}, "
                  f"{jr['n_transits']} transits, depth per sector {json.dumps({k: round(v, 3) for k, v in jr['depth_scale'].items()})}  [{time.time() - t0:.0f}s]", flush=True)
            print(f"[{mode}] single T14 (h):", " ".join(f"E{r['epoch']}:{r['T14_h']:.2f}" for r in rows), flush=True)
            ds = {s: float(jr["depth_scale"].get(s, 0.85)) for s in SECTORS}
            jobs = [(ph, 0.0, mode, ds, prots, jr["t_ref"]) for ph in PHASES] + [(ph, -0.011, mode, ds, prots, jr["t_ref"]) for ph in PHASES]
            res = [r for r in pool.map(train, jobs) if r is not None]
            nul = [r for r in res if r["bdot_true"] == 0.0]; drf = [r for r in res if r["bdot_true"] != 0.0]
            bn = np.array([r["bdot"] for r in nul]); bd = np.array([r["bdot"] for r in drf]); dc = np.array([r["dchi2_zero"] for r in nul])
            # per-sector scatter of single fake durations (constant-b trains), for the per-transit trend
            sec_sd = {}
            for s in SECTORS:
                x = np.array([v for r in nul for v, ss in zip(r["single_dT14_min"], r["single_sector"]) if ss == s])
                if len(x) > 5:
                    sec_sd[s] = (float(np.median(x)), float(1.4826 * np.median(np.abs(x - np.median(x)))), float(np.std(x)), int(len(x)))
            yr = np.array([r["year"] for r in rows]); T = np.array([r["T14_h"] - sec_sd[r["sector"]][0] / 60 for r in rows]); e = np.array([max(sec_sd[r["sector"]][2], 3.0) / 60 for r in rows])
            x0 = np.average(yr, weights=1 / e ** 2); A = np.column_stack([np.ones_like(yr), yr - x0]) / e[:, None]; C = np.linalg.inv(A.T @ A); bb = C @ (A.T @ (T / e))
            chi2l = float(np.sum(((T - bb[0] - bb[1] * (yr - x0)) / e) ** 2))
            slopes_null = np.array([r["single_slope_min_per_yr"] for r in nul])
            n_eff = (PHASES[len(PHASES) // 2 - 1] - PHASES[0] + PHASES[-1] - PHASES[len(PHASES) // 2]) / (2 * HALF / N.P_B) + 2
            z = (jr["bdot"] - bn.mean()) / bn.std(ddof=1)
            M = dict(real=jr, rows=rows, null=dict(n=int(len(bn)), n_effective=float(n_eff), bdot_mean=float(bn.mean()), bdot_sd=float(bn.std(ddof=1)), bdot_min=float(bn.min()), bdot_max=float(bn.max()),
                                                   bdot_all=bn.tolist(), dchi2_median=float(np.median(dc)), dchi2_max=float(dc.max()), frac_dchi2_ge_real=float(np.mean(dc >= jr["dchi2_zero"])),
                                                   frac_bdot_le_real=float(np.mean(bn <= jr["bdot"])), at_bound=int(sum(r["at_bound"] for r in nul))),
                     drift=dict(n=int(len(bd)), injected=-0.011, recovered_mean=float(bd.mean()), recovered_sd=float(bd.std(ddof=1)), bdot_all=bd.tolist()),
                     z_joint=float(z), bdot_calibrated=[float(jr["bdot"] - bn.mean()), float(bn.std(ddof=1))],
                     single=dict(slope_min_per_yr=float(bb[1] * 60), sigma=float(np.sqrt(C[1, 1]) * 60), z=float(bb[1] / np.sqrt(C[1, 1])), chi2_line=chi2l, dof=int(len(T) - 2),
                                 sector_bias_sd_min={str(k): v for k, v in sec_sd.items()}, null_slope_sd=float(np.nanstd(slopes_null)), null_slope_mean=float(np.nanmean(slopes_null))))
            out["modes"][mode] = M
            print(f"[{mode}] NULL ({len(bn)} trains, ~{n_eff:.0f} independent): fitted db/dt mean {bn.mean():+.4f}, sd {bn.std(ddof=1):.4f}, range {bn.min():+.4f}..{bn.max():+.4f}; dchi2 median {np.median(dc):.1f}, max {dc.max():.1f}; "
                  f"trains with dchi2 >= real: {np.mean(dc >= jr['dchi2_zero']):.3f}; trains with db/dt <= real: {np.mean(bn <= jr['bdot']):.3f}", flush=True)
            print(f"[{mode}] DRIFT trains (injected -0.0110): recovered {bd.mean():+.4f} +- {bd.std(ddof=1):.4f}", flush=True)
            print(f"[{mode}] => joint db/dt = {jr['bdot'] - bn.mean():+.4f} +- {bn.std(ddof=1):.4f} /yr  (z = {z:+.2f});  per-transit durations: {bb[1] * 60:+.2f} +- {np.sqrt(C[1, 1]) * 60:.2f} min/yr (z {bb[1] / np.sqrt(C[1, 1]):+.2f}), "
                  f"line chi2 {chi2l:.1f}/{len(T) - 2}; slope of the fake trains' own durations: mean {np.nanmean(slopes_null):+.2f}, sd {np.nanstd(slopes_null):.2f} min/yr  [{time.time() - t0:.0f}s]", flush=True)
            json.dump(out, open(f"{PROJ}/results/dr4_night2_tdv_uniform.json", "w"), indent=1, default=float)
    print("written")


if __name__ == "__main__":
    main()
