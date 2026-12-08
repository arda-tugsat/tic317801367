"""EXPLORATORY (2026-12-04; NOT pre-registered): is there a FOURTH star? A search of Gaia's own raw images.

Gaia DR4 publishes, per transit, the raw one-dimensional image of the star on each astrometric CCD ("EPOCH_IMAGE":
18 samples of 58.9 mas along the scan direction, summed over 2.1 arcsec across it), together with the scan position
angle. 132 transits x 8 CCDs (AF2-AF9) = ~1,050 cuts through the star at many angles. A companion at separation rho and
position angle theta shows up in each cut as a small copy of the star's profile displaced by rho*cos(theta - psi).

Method
  1. background-subtract each window (catalogue background x 12 pixels x 4.4167 s);
  2. empirical line-spread function (LSF) per CCD strip and field of view from the star itself (spline through all windows,
     each shifted to its own centroid and scaled to its own flux; three iterations of centroid/flux refits);
  3. convention check: the fitted centroids must follow the star's known proper motion and parallax along the scan
     (slope +1 against the prediction) - this verifies the angle and sign conventions used for the companion model;
  4. matched filter: for every (rho, theta) the least-squares flux ratio f of a displaced copy of the LSF in the residuals;
  5. empirical noise: the scatter of f over position angle at fixed rho (contains photon noise AND LSF systematics);
  6. injection-recovery: fake companions added to the RAW windows and pushed through steps 1-4 (the empirical LSF and the
     centroid fits absorb part of a real companion; the recovered fraction corrects the limits).
Output: results/dr4_night2_gaia_image.json, figures/dr4/night2_gaia_image.png
"""
import glob, json, os, sys

import numpy as np
from scipy.interpolate import LSQUnivariateSpline
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

LIVE = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live"
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
T_EXP, N_AC = 4.4167, 12
XMAX = 520.0
KNOTS = np.r_[np.arange(-480, -150, 40.0), np.arange(-150, 151, 15.0), np.arange(190, 481, 40.0)]
RHO = np.arange(90.0, 701.0, 15.0)      # beyond 0.7 arcsec only a few scan angles keep the companion inside the 1-D window: the sky mapper takes over
THETA = np.arange(0.0, 360.0, 5.0)
# Sky Mapper windows: 20 samples of 235.7 mas along the scan (4.7 arcsec), 3 x 707 mas across; summed across here
SM_XMAX = 2250.0
SM_KNOTS = np.r_[np.arange(-2100, -400, 170.0), np.arange(-360, 361, 60.0), np.arange(420, 2101, 170.0)]
SM_RHO = np.arange(700.0, 2001.0, 50.0)
AC_HALF = 1060.0          # half-width of the window across the scan (12 pixels of 176.8 mas)


REJECTED = []


def load():
    from astropy.io.votable import parse
    t = parse(glob.glob(f"{LIVE}/dl_target_EPOCH_IMAGE/*.xml")[0]).get_first_table().to_table()
    W = []
    for r in t:
        tid = int(r["transit_id"]); ns = np.asarray(r["n_samp_al"]); nac = np.asarray(r["n_samp_ac"])
        a = np.asarray(r["af19_samples"], float); pos = 0
        for c in range(1, 10):
            n = int(ns[c] * nac[c]); s = a[pos:pos + n]; pos += n
            if c == 1 or n != 18 or not np.all(np.isfinite(s)):
                continue
            x = float(np.asarray(r["sample_pos_al"])[c]) + np.arange(n) * float(np.asarray(r["sample_size_al"])[c])
            bkg = float(np.asarray(r["background"])[c]) * N_AC * T_EXP
            d = s - bkg; ipk = int(np.argmax(d))
            core = d[max(ipk - 3, 0):ipk + 4].sum()
            x0 = np.sum(x * np.clip(d, 0, None) ** 2) / np.sum(np.clip(d, 0, None) ** 2) if np.all(np.isfinite(x)) else np.nan
            # usable window: geometry present, star within 100 mas of the reference point (a few transits carry a
            # drifting window geometry), peak near the window centre, and no second bright block (charge artefacts)
            if not (np.isfinite(x0) and abs(x0) < 100 and 6 <= ipk <= 11 and core > 0.80 * d.sum() and np.isfinite(bkg)):
                REJECTED.append((tid, c, "nan geometry" if not np.isfinite(x0) else "geometry/artefact"))
                continue
            W.append(dict(tid=tid, fov=int((tid >> 15) & 3), strip=c, x=x, raw=s.copy(), bkg=bkg, psi=float(np.asarray(r["scan_pos_angle"])[c]),
                          pf_al=float(r["parallax_factor_al"]), ac0=float(np.asarray(r["sample_pos_ac"])[c]), obmt_d=(tid >> 17) * 204800e-9 / 86400.0))
    return W


def obs_times(W):
    """years from J2017.5 for every window, by matching transit_id to the epoch astrometry (ns from J2010.0, TCB)"""
    from astropy.table import Table
    ea = Table.read(glob.glob(f"{LIVE}/dl_target_EPOCH_ASTROMETRY/*.xml")[0], format="votable")
    m = {}
    for r in ea:
        v = np.asarray(r["obs_time_tcb"]).ravel()
        v = np.array([float(x) for x in v if x is not None and float(x) > 0])
        if len(v):
            m[int(r["transit_id"])] = float(np.median(v)) / 1e9 / 86400.0
    vals = np.array([m.get(w["tid"], np.nan) for w in W]); ok = np.isfinite(vals)
    ob = np.array([w["obmt_d"] for w in W])
    p = np.polyfit(ob[ok], vals[ok], 1)
    tt = np.where(ok, vals, np.polyval(p, ob))
    return (tt - 2739.375) / 365.25, f"obs_time_tcb matched for {int(ok.sum())}/{len(W)} windows; OBMT slope {p[0]:.6f}"


def load_sm():
    from astropy.io.votable import parse
    t = parse(glob.glob(f"{LIVE}/dl_target_EPOCH_IMAGE/*.xml")[0]).get_first_table().to_table()
    W = []
    for r in t:
        tid = int(r["transit_id"]); sm = np.asarray(r["sm_samples"], float)
        if len(sm) != 60 or not np.all(np.isfinite(sm)):
            continue
        s = sm.reshape(20, 3).sum(1)
        x = float(np.asarray(r["sample_pos_al"])[0]) + np.arange(20) * float(np.asarray(r["sample_size_al"])[0])
        ipk = int(np.argmax(s))
        if not (np.all(np.isfinite(x)) and 7 <= ipk <= 12 and abs(x[ipk]) < 400):
            continue
        W.append(dict(tid=tid, fov=int((tid >> 15) & 3), strip=0, x=x, raw=s.copy(), bkg=0.0, psi=float(np.asarray(r["scan_pos_angle"])[0]),
                      pf_al=float(r["parallax_factor_al"]), ac0=float(np.asarray(r["sample_pos_ac"])[0]) + 707.1, obmt_d=(tid >> 17) * 204800e-9 / 86400.0))
    return W


class Pipeline:
    def __init__(self, W, raws=None, xmax=XMAX, knots=KNOTS, free_bkg=False, dx_bound=25.0, margin=60.0, model_err=0.012):
        self.xmax, self.knots, self.free_bkg, self.dx_bound, self.margin, self.model_err = xmax, knots, free_bkg, dx_bound, margin, model_err
        self.b0 = np.zeros(len(W))
        self.W = W
        self.raw = [w["raw"] if raws is None else raws[i] for i, w in enumerate(W)]
        self.d = [self.raw[i] - w["bkg"] for i, w in enumerate(W)]
        self.groups = sorted({(w["strip"], w["fov"]) for w in W})
        self.gi = np.array([self.groups.index((w["strip"], w["fov"])) for w in W])
        self.A = np.array([d.sum() for d in self.d])
        self.x0 = np.array([np.sum(w["x"] * np.clip(d, 0, None) ** 2) / np.sum(np.clip(d, 0, None) ** 2) for w, d in zip(W, self.d)])
        self.lsf = {}
        self.good = np.ones(len(W), bool)

    def build_lsf(self):
        for g in range(len(self.groups)):
            idx = np.where((self.gi == g) & self.good)[0]
            u = np.concatenate([self.W[i]["x"] - self.x0[i] for i in idx]); y = np.concatenate([(self.d[i] - self.b0[i]) / self.A[i] for i in idx])
            m = np.abs(u) < self.xmax
            u, y = u[m], y[m]; o = np.argsort(u); u, y = u[o], y[o]
            keep = np.ones(len(u), bool)
            for _ in range(3):
                sp = LSQUnivariateSpline(u[keep], y[keep], self.knots, k=3)
                res = y - sp(u); s = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
                # tolerance grows with the local signal (LSF shape changes scale with the flux)
                keep = np.abs(res) < 6 * np.hypot(s, 0.03 * np.abs(sp(u)))
            self.lsf[g] = sp

    def model(self, i, shift=0.0):
        u = self.W[i]["x"] - self.x0[i] - shift
        v = self.lsf[self.gi[i]](np.clip(u, -self.xmax, self.xmax))
        return np.where(np.abs(u) < self.xmax, v, 0.0)

    def refit(self):
        for i in range(len(self.W)):
            d = self.d[i]; sig = np.sqrt(np.clip(d, 50, None) + 25.0 ** 2)
            x0_old = self.x0[i]

            def chi(dx):
                self.x0[i] = x0_old + dx
                m = self.model(i) / sig
                if self.free_bkg:
                    B = np.column_stack([m, 1.0 / sig]); c = np.linalg.lstsq(B, d / sig, rcond=None)[0]
                    r = d / sig - B @ c
                    return float(r @ r), float(c[0]), float(c[1])
                A = float(m @ (d / sig)) / float(m @ m)
                r = d / sig - A * m
                return float(r @ r), A, 0.0

            b = minimize_scalar(lambda z: chi(z)[0], bounds=(-self.dx_bound, self.dx_bound), method="bounded", options=dict(xatol=0.01))
            c2, A, b0 = chi(b.x)
            self.x0[i] = x0_old + b.x; self.A[i] = A; self.b0[i] = b0

    def run(self, n_iter=3):
        for _ in range(n_iter):
            self.build_lsf(); self.refit()
            c2 = self.chi2()
            self.good = c2 < np.median(c2) + 6 * 1.4826 * np.median(np.abs(c2 - np.median(c2)))
        self.build_lsf(); self.refit()
        self.res = [self.d[i] - self.b0[i] - self.A[i] * self.model(i) for i in range(len(self.W))]
        # empirical per-sample error: photon noise + a model-error term proportional to the local signal (fitted per group)
        self.sig = []
        for i in range(len(self.W)):
            self.sig.append(np.sqrt(np.clip(self.d[i], 50, None) + 25.0 ** 2 + (self.model_err * self.A[i] * self.model(i)) ** 2))
        return self.prepare()

    def chi2(self):
        out = np.empty(len(self.W))
        for i in range(len(self.W)):
            d = self.d[i]; sig = np.sqrt(np.clip(d, 50, None) + 25.0 ** 2 + (self.model_err * self.A[i] * self.model(i)) ** 2)
            out[i] = np.sum(((d - self.b0[i] - self.A[i] * self.model(i)) / sig) ** 2)
        return out

    def prepare(self):
        """per-group arrays for the matched filter (the part of a companion that the centroid/flux refit would absorb -
        a copy of the star's own profile and its derivative - is projected out of the template)"""
        self.G = []
        h = 2.0
        for g in range(len(self.groups)):
            idx = np.where(self.gi == g)[0]
            X = np.array([self.W[i]["x"] - self.x0[i] for i in idx]); A = self.A[idx]; S = np.array([self.sig[i] for i in idx])
            lsf = self.lsf[g]
            xm = self.xmax
            ev = lambda U, lsf=lsf, xm=xm: np.where(np.abs(U) < xm, lsf(np.clip(U, -xm, xm).ravel()).reshape(U.shape), 0.0)
            B0 = ev(X) / S; B1 = (ev(X - h) - ev(X + h)) / (2 * h) / S
            Q = [B0 / np.linalg.norm(B0, axis=1, keepdims=True)]
            for Bk in ([B1, 1.0 / S] if self.free_bkg else [B1]):
                for Qk in Q:
                    Bk = Bk - np.sum(Bk * Qk, axis=1, keepdims=True) * Qk
                Q.append(Bk / np.linalg.norm(Bk, axis=1, keepdims=True))
            RR = np.array([self.res[i] for i in idx]) / S
            for Qk in Q:
                RR = RR - np.sum(RR * Qk, axis=1, keepdims=True) * Qk
            self.G.append(dict(idx=idx, X=X, A=A, S=S, Q=Q, RR=RR, ev=ev, psi=np.array([self.W[i]["psi"] for i in idx]), good=self.good[idx],
                               ac0=np.array([self.W[i]["ac0"] for i in idx])))
        return self

    def matched(self, rho, theta, sel=None):
        """least-squares flux ratio of a displaced copy of the LSF at (rho [mas], theta [deg E of N])"""
        num = den = 0.0
        for G in self.G:
            dal = rho * np.cos(np.radians(theta - G["psi"]))
            dac = rho * np.sin(np.radians(theta - G["psi"]))
            # the companion must lie inside the window across the scan as well; the sign convention of the across-scan
            # axis is not verified, so BOTH signs are required to be inside (conservative), with a 150-mas margin
            inside = (np.abs(dac - G["ac0"]) < AC_HALF - 150) & (np.abs(-dac - G["ac0"]) < AC_HALF - 150)
            ok = G["good"] & (np.abs(dal) < self.xmax - self.margin) & inside
            if sel is not None:
                ok = ok & np.isin(G["idx"], sel)
            if not ok.any():
                continue
            M = G["A"][ok, None] * G["ev"](G["X"][ok] - dal[ok, None]) / G["S"][ok]
            for Qk in G["Q"]:
                M = M - np.sum(M * Qk[ok], axis=1, keepdims=True) * Qk[ok]
            num += float(np.sum(M * G["RR"][ok])); den += float(np.sum(M * M))
        return (num / den, 1 / np.sqrt(den)) if den > 0 else (np.nan, np.nan)

    def map(self, sel=None, RHO=RHO):
        F = np.full((len(RHO), len(THETA)), np.nan); S = np.full_like(F, np.nan)
        for a, rho in enumerate(RHO):
            for b, th in enumerate(THETA):
                F[a, b], S[a, b] = self.matched(rho, th, sel)
        return F, S


def inject(W, P, rho, theta, f):
    """add a companion of flux ratio f to the RAW windows, using the fitted LSF, centroids and fluxes of pipeline P
    (only in the windows that contain it across the scan)"""
    raws = []
    for i, w in enumerate(W):
        dal = rho * np.cos(np.radians(theta - w["psi"])); dac = rho * np.sin(np.radians(theta - w["psi"]))
        inside = abs(dac - w["ac0"]) < AC_HALF
        raws.append(w["raw"] + (f * P.A[i] * P.model(i, dal) if inside else 0.0))
    return raws


def analyse(W, kw, RHO, inj_rho, label, rng, yr=None):
    """search + empirical noise + injection-recovery for one set of windows; returns (dict, pipeline, Z, limit)"""
    P = Pipeline(W, **kw).run()
    F, S = P.map(RHO=RHO)
    med = np.nanmedian(F, axis=1, keepdims=True)
    semp = 1.4826 * np.nanmedian(np.abs(F - med), axis=1)
    Z = (F - med) / semp[:, None]
    ia, ib = np.unravel_index(np.nanargmax(Z), Z.shape)
    res = dict(label=label, n_windows=len(W), n_good=int(P.good.sum()), n_transits=len({w["tid"] for w in W}), median_flux_e=float(np.median(P.A)),
               median_red_chi2=float(np.median(P.chi2()) / (len(W[0]["x"]) - 2)), rho_mas=RHO.tolist(), empirical_sigma_f=semp.tolist(),
               formal_sigma_f=np.nanmedian(S, axis=1).tolist(), max_z=float(Z[ia, ib]), max_at=dict(rho_mas=float(RHO[ia]), theta_deg=float(THETA[ib]), f=float(F[ia, ib])),
               min_z=float(np.nanmin(Z)), n_cells=int(np.isfinite(Z).sum()), frac_abs_z_gt3=float(np.nanmean(np.abs(Z) > 3)), n_z_gt5=int(np.nansum(Z > 5)),
               max_abs_dev_f=np.nanmax(np.abs(F - med), axis=1).tolist())
    print(label, "search:", json.dumps({k: v for k, v in res.items() if not isinstance(v, list)}), flush=True)
    idx = np.where(P.good)[0]
    sp = {}
    splits = [("fov0", [i for i in idx if W[i]["fov"] == 0]), ("fov1", [i for i in idx if W[i]["fov"] == 1])]
    if yr is not None:
        splits += [("first_half", [i for i in idx if yr[i] < np.median(yr)]), ("second_half", [i for i in idx if yr[i] >= np.median(yr)])]
    for lab, sel in splits:
        f_, s_ = P.matched(RHO[ia], THETA[ib], sel); sp[lab] = dict(f=float(f_), n=len(sel))
    res["strongest_cell_splits"] = sp
    print(label, "splits of the strongest cell:", json.dumps(sp), flush=True)
    inj = []
    for rho in inj_rho:
        rec = []
        for th in rng.uniform(0, 360, 4):
            f = 2e-3
            Pi = Pipeline(W, inject(W, P, rho, th, f), **kw).run()
            fi, _ = Pi.matched(rho, th); f0, _ = P.matched(rho, th)
            rec.append((fi - f0) / f)
        inj.append(dict(rho_mas=float(rho), f_inj=2e-3, recovered_fraction=float(np.mean(rec)), sd=float(np.std(rec)), n=len(rec)))
        print("  ", label, "injection", json.dumps(inj[-1]), flush=True)
    res["injection"] = inj
    rec_of = np.interp(RHO, [i["rho_mas"] for i in inj], np.clip([i["recovered_fraction"] for i in inj], 0.05, 1.5))
    lim5 = 5 * semp / rec_of
    cons = np.maximum(5 * semp, np.array(res["max_abs_dev_f"])) / rec_of        # never below the largest excursion seen (of either sign)
    res["limit_5sigma"] = dict(rho_mas=RHO.tolist(), flux_ratio=lim5.tolist(), flux_ratio_conservative=cons.tolist(),
                               delta_G_mag=(-2.5 * np.log10(lim5)).tolist(), delta_G_mag_conservative=(-2.5 * np.log10(cons)).tolist(), recovered_fraction=rec_of.tolist())
    return res, P, Z, cons


def main():
    import collections
    rng = np.random.default_rng(11)
    W = load()
    yr, tnote = obs_times(W)
    out = dict(time_source=tnote, n_rejected_at_load=dict(collections.Counter(r[2] for r in REJECTED)))
    kw_af = dict(xmax=XMAX, knots=KNOTS, free_bkg=False, dx_bound=25.0, margin=60.0)
    af, P, Z, cons = analyse(W, kw_af, RHO, (120.0, 180.0, 250.0, 350.0, 500.0, 650.0), "AF", rng, yr)

    # ---- convention check: centroid vs the star's known motion along the scan
    from astropy.table import Table
    nss = Table.read(f"{LIVE}/tab_nss_two_body_orbit.ecsv"); o = nss[[str(x) == "Orbital" for x in nss["solution_type"]]][0]
    pmra, pmdec, plx = float(o["pmra"]), float(o["pmdec"]), float(o["parallax"])
    psi = np.radians([w["psi"] for w in W]); pf = np.array([w["pf_al"] for w in W])
    pred = (pmra * np.sin(psi) + pmdec * np.cos(psi)) * yr + plx * pf
    g = P.good
    co = np.linalg.lstsq(np.column_stack([pred[g], np.ones(g.sum())]), P.x0[g], rcond=None)[0]
    alt = (pmra * np.cos(psi) + pmdec * np.sin(psi)) * yr + plx * pf           # the wrong angle convention, for contrast
    out["convention_check"] = dict(slope=float(co[0]), offset_mas=float(co[1]), rms_mas=float(np.std(P.x0[g] - co[0] * pred[g] - co[1])),
                                   corr=float(np.corrcoef(pred[g], P.x0[g])[0, 1]), corr_wrong_convention=float(np.corrcoef(alt[g], P.x0[g])[0, 1]),
                                   pred_range_mas=[float(pred.min()), float(pred.max())],
                                   note="slope +1 and corr ~1 = samples run along the scan direction at position angle scan_pos_angle (east of north)")
    print("convention:", json.dumps(out["convention_check"]), flush=True)
    out["AF"] = af

    # ---- Sky Mapper windows: wider field, coarser sampling
    Ws = load_sm()
    kw_sm = dict(xmax=SM_XMAX, knots=SM_KNOTS, free_bkg=True, dx_bound=120.0, margin=250.0, model_err=0.02)
    sm, Ps, Zs, cons_s = analyse(Ws, kw_sm, SM_RHO, (800.0, 1100.0, 1400.0, 1700.0, 2000.0), "SM", rng)
    out["SM"] = sm
    for r_ in (120, 180, 255, 345, 495, 645):
        k = int(np.argmin(np.abs(RHO - r_)))
        print(f"  AF 5-sigma limit at {RHO[k]:.0f} mas ({RHO[k] * 0.741:.0f} au): dG > {af['limit_5sigma']['delta_G_mag'][k]:.1f} (conservative {af['limit_5sigma']['delta_G_mag_conservative'][k]:.1f}), recovery {af['limit_5sigma']['recovered_fraction'][k]:.2f}")
    for r_ in (800, 1000, 1250, 1500, 1750, 2000):
        k = int(np.argmin(np.abs(SM_RHO - r_)))
        print(f"  SM 5-sigma limit at {SM_RHO[k]:.0f} mas ({SM_RHO[k] * 0.741:.0f} au): dG > {sm['limit_5sigma']['delta_G_mag'][k]:.1f} (conservative {sm['limit_5sigma']['delta_G_mag_conservative'][k]:.1f}), recovery {sm['limit_5sigma']['recovered_fraction'][k]:.2f}")
    json.dump(out, open(f"{PROJ}/results/dr4_night2_gaia_image.json", "w"), indent=1, default=float)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.9))
    g0 = 0; idx0 = np.where((P.gi == g0) & P.good)[0]
    u = np.concatenate([W[i]["x"] - P.x0[i] for i in idx0]); y = np.concatenate([P.d[i] / P.A[i] for i in idx0])
    ax[0].semilogy(u, np.clip(y, 1e-5, None), ".", ms=2, color="0.5"); uu = np.linspace(-XMAX, XMAX, 600); ax[0].semilogy(uu, np.clip(P.lsf[g0](uu), 1e-5, None), "r-", lw=1)
    ax[0].set_xlabel("offset along the scan (mas)"); ax[0].set_ylabel("fraction of the star's light per 58.9-mas sample")
    ax[0].set_title(f"Gaia's raw 1-D image of the star (CCD strip AF{P.groups[g0][0]}, {len(idx0)} transits)", fontsize=10)
    for RR_, ZZ, sz in ((RHO, Z, 7), (SM_RHO, Zs, 22)):
        TH, R2 = np.meshgrid(np.radians(THETA), RR_)
        pc = ax[1].scatter((-R2 * np.sin(TH)).ravel(), (R2 * np.cos(TH)).ravel(), c=ZZ.ravel(), s=sz, cmap="RdBu_r", vmin=-5, vmax=5)
    plt.colorbar(pc, ax=ax[1], label="signal / empirical noise")
    ax[1].set_aspect("equal"); ax[1].set_xlabel("east ← offset (mas)"); ax[1].set_ylabel("north offset (mas)"); ax[1].set_title("Companion search map (F star at the centre)", fontsize=10)
    ax[2].plot(RHO, af["limit_5sigma"]["delta_G_mag_conservative"], "k-", label="astrometric-field windows (59-mas samples)")
    ax[2].plot(SM_RHO, sm["limit_5sigma"]["delta_G_mag_conservative"], "-", color="C1", label="sky-mapper windows (236-mas samples)")
    ax[2].invert_yaxis(); ax[2].legend(fontsize=7, loc="lower right")
    ax[2].set_xlabel("separation (mas)"); ax[2].set_ylabel("companions brighter than this are excluded: ΔG (mag)")
    ax2 = ax[2].twiny(); ax2.set_xlim(np.array(ax[2].get_xlim()) * 0.741); ax2.set_xlabel("projected separation (au) at 741 pc")
    for mg, lab in ((7.4, "0.27 M$_\\odot$ M dwarf"), (5.2, "0.45 M$_\\odot$"), (3.0, "0.65 M$_\\odot$")):
        ax[2].axhline(mg, color="b", lw=0.6, ls=":"); ax[2].text(SM_RHO[-1], mg - 0.08, lab, ha="right", fontsize=7, color="b")
    fig.tight_layout(); fig.savefig(f"{PROJ}/figures/dr4/night2_gaia_image.png", dpi=140); plt.close(fig)
    print("written")


if __name__ == "__main__":
    main()
