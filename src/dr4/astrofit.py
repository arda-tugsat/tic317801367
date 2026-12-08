"""Fit Gaia DR4 along-scan epoch astrometry with single-star, acceleration, jerk and Keplerian photocentre models.

Observable (CCD level): w_i = sum_k beta_k * D_ik + noise, sigma_eff^2 = sigma_i^2 + jitter^2.
Linear design columns (theta = scan position angle, t in Julian years from J2017.5):
  5p:      sin, cos, f_plx, t*sin, t*cos
  accel:   + 0.5 t^2 sin, 0.5 t^2 cos            (7p)
  jerk:    + t^3/6 sin, t^3/6 cos                 (9p)
  orbit:   + X cos (A), X sin (B), Y cos (F), Y sin (G)   with X = cosE - e, Y = sqrt(1-e^2) sinE
Thiele-Innes convention of Gaia DR3/DR4 NSS (Halbwachs et al. 2023):
  d_alpha* = B X + G Y,  d_delta = A X + F Y.
The nonlinear Keplerian parameters are (P [d], e, M0 [rad] = mean anomaly at t = 0); the 9 linear parameters are
profiled (least squares) or analytically marginalised (flat priors) for the posterior.
"""
import numpy as np
from scipy.optimize import minimize

DAYS_PER_YEAR = 365.25


def kepler_E(M, e, tol=1e-12, itmax=60):
    M = np.mod(M, 2 * np.pi)
    E = np.where(e < 0.8, M, np.pi * np.ones_like(M))
    for _ in range(itmax):
        f = E - e * np.sin(E) - M
        dE = -f / (1 - e * np.cos(E))
        E = E + dE
        if np.max(np.abs(dE)) < tol:
            break
    return E


def base_columns(d, model="5p"):
    s, c, t, pf = d["sin_t"].values, d["cos_t"].values, d["t_yr"].values, d["pf"].values
    cols = [s, c, pf, t * s, t * c]
    names = ["ra", "dec", "plx", "pmra", "pmdec"]
    if model in ("accel", "jerk"):
        cols += [0.5 * t ** 2 * s, 0.5 * t ** 2 * c]; names += ["acc_ra", "acc_dec"]
    if model == "jerk":
        cols += [t ** 3 / 6 * s, t ** 3 / 6 * c]; names += ["jerk_ra", "jerk_dec"]
    return np.vstack(cols).T, names


def orbit_columns(d, P, e, M0):
    t_d = d["t_yr"].values * DAYS_PER_YEAR
    M = M0 + 2 * np.pi * t_d / P
    E = kepler_E(M, e)
    X = np.cos(E) - e
    Y = np.sqrt(1 - e ** 2) * np.sin(E)
    s, c = d["sin_t"].values, d["cos_t"].values
    return np.vstack([X * c, X * s, Y * c, Y * s]).T  # A, B, F, G


def wls(Dm, w, sig_eff):
    """Weighted least squares. Returns beta, cov, chi2, logdet(normal matrix)."""
    iw = 1.0 / sig_eff
    Aw = Dm * iw[:, None]
    bw = w * iw
    N = Aw.T @ Aw
    try:
        L = np.linalg.cholesky(N)
    except np.linalg.LinAlgError:
        return None, None, np.inf, np.inf
    beta = np.linalg.solve(N, Aw.T @ bw)
    r = bw - Aw @ beta
    cov = np.linalg.inv(N)
    return beta, cov, float(r @ r), 2 * np.sum(np.log(np.diag(L)))


class Fitter:
    def __init__(self, d, jitter=0.0, clip=5.0):
        self.d = d.reset_index(drop=True)
        self.w = self.d["w"].values
        self.sig = self.d["sig"].values
        self.jitter = jitter
        self.clip = clip
        self.mask = np.ones(len(self.d), bool)
        self.phys_cap = None        # (M1, Mmax): reject photocentre orbits larger than a dark Mmax companion allows

    def sig_eff(self, jitter=None):
        j = self.jitter if jitter is None else jitter
        return np.sqrt(self.sig ** 2 + j ** 2)

    # ---------------- linear models
    def fit_linear(self, model="5p", jitter=None, extra=None):
        D, names = base_columns(self.d, model)
        if extra is not None:
            D = np.hstack([D, extra])
        m = self.mask
        beta, cov, chi2, ld = wls(D[m], self.w[m], self.sig_eff(jitter)[m])
        res = self.w - D @ beta if beta is not None else None
        return {"beta": beta, "cov": cov, "chi2": chi2, "logdet": ld, "names": names, "res": res, "k": D.shape[1]}

    def robust(self, model="5p", n_iter=5):
        """AGIS-like outlier rejection on the given model (iterative clip at self.clip sigma)."""
        for _ in range(n_iter):
            f = self.fit_linear(model)
            z = np.abs(f["res"]) / self.sig_eff()
            new = z < self.clip
            if np.array_equal(new, self.mask):
                break
            self.mask = new
        return self.mask

    def fit_jitter(self, model="5p", extra=None):
        """Maximum-likelihood jitter for a linear model."""
        def nll(lj):
            j = np.exp(lj)
            se = self.sig_eff(j)[self.mask]
            f = self.fit_linear(model, jitter=j, extra=extra)
            return 0.5 * f["chi2"] + np.sum(np.log(se))
        grid = np.linspace(np.log(1e-4), np.log(50.0), 120)
        v = [nll(x) for x in grid]
        x0 = grid[int(np.argmin(v))]
        r = minimize(lambda x: nll(x[0]), [x0], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-6})
        return float(np.exp(r.x[0])), float(r.fun)

    # ---------------- Keplerian
    def chi2_orbit(self, P, e, M0, model="5p", jitter=None):
        Do = orbit_columns(self.d, P, e, M0)
        f = self.fit_linear(model, jitter=jitter, extra=Do)
        if self.phys_cap is not None and f["beta"] is not None:
            M1, Mmax = self.phys_cap
            b = f["beta"]; plx = b[2]
            a0 = campbell(b[5], b[6], b[7], b[8])[0]
            if plx <= 0 or a0 > amax_dark(P, plx, M1, Mmax):
                return np.inf, f
        return f["chi2"], f

    def grid_search(self, Pmin=20.0, Pmax=20000.0, nP=400, e_grid=(0.0, 0.2, 0.4, 0.6, 0.8, 0.9), nM=24, jitter=None):
        Ps = np.exp(np.linspace(np.log(Pmin), np.log(Pmax), nP))
        best = (np.inf, None)
        chi2P = np.full(nP, np.inf)
        for i, P in enumerate(Ps):
            for e in e_grid:
                for M0 in np.linspace(0, 2 * np.pi, nM, endpoint=False):
                    c, _ = self.chi2_orbit(P, e, M0, jitter=jitter)
                    if c < chi2P[i]:
                        chi2P[i] = c
                    if c < best[0]:
                        best = (c, (P, e, M0))
        return best, Ps, chi2P

    def refine(self, P, e, M0, jitter=None):
        def obj(x):
            lP, ee, M = x
            if not (0 <= ee < 0.98):
                return 1e30
            c, _ = self.chi2_orbit(np.exp(lP), ee, M, jitter=jitter)
            return c if np.isfinite(c) else 1e30
        best = None
        for start in ([np.log(P), e, M0], [np.log(P), min(e + 0.1, 0.95), M0], [np.log(P), max(e - 0.1, 0.0), M0 + 0.3]):
            r = minimize(obj, start, method="Nelder-Mead",
                         options={"xatol": 1e-7, "fatol": 1e-6, "maxiter": 6000, "maxfev": 12000})
            if best is None or r.fun < best.fun:
                best = r
        lP, ee, M = best.x
        c, f = self.chi2_orbit(np.exp(lP), ee, M, jitter=jitter)
        return {"P": float(np.exp(lP)), "e": float(ee), "M0": float(np.mod(M, 2 * np.pi)), "chi2": c, "fit": f}

    def log_marg(self, P, e, M0, jitter):
        """log marginal likelihood over the 9 linear parameters (flat priors), up to a constant."""
        Do = orbit_columns(self.d, P, e, M0)
        f = self.fit_linear("5p", jitter=jitter, extra=Do)
        se = self.sig_eff(jitter)[self.mask]
        return -0.5 * f["chi2"] - np.sum(np.log(se)) - 0.5 * f["logdet"]


def campbell(A, B, F, G):
    """Thiele-Innes (Gaia convention) -> a0, i, omega, Omega (deg). Returns omega/Omega in [0,360), [0,180)."""
    u = (A ** 2 + B ** 2 + F ** 2 + G ** 2) / 2.0
    v = A * G - B * F
    a0 = np.sqrt(u + np.sqrt(max(u ** 2 - v ** 2, 0.0)))
    wpW = np.arctan2(B - F, A + G)   # omega + Omega
    wmW = np.arctan2(-B - F, A - G)  # omega - Omega
    w = (wpW + wmW) / 2.0
    W = (wpW - wmW) / 2.0
    if W < 0:
        W += np.pi; w += np.pi
    if W >= np.pi:
        W -= np.pi; w -= np.pi
    cosi = v / a0 ** 2
    i = np.degrees(np.arccos(np.clip(cosi, -1, 1)))
    return float(a0), float(i), float(np.degrees(w) % 360.0), float(np.degrees(W) % 180.0)


def ti_from_campbell(a0, i_deg, w_deg, W_deg):
    i, w, W = np.radians([i_deg, w_deg, W_deg])
    A = a0 * (np.cos(w) * np.cos(W) - np.sin(w) * np.sin(W) * np.cos(i))
    B = a0 * (np.cos(w) * np.sin(W) + np.sin(w) * np.cos(W) * np.cos(i))
    F = -a0 * (np.sin(w) * np.cos(W) + np.cos(w) * np.sin(W) * np.cos(i))
    G = -a0 * (np.sin(w) * np.sin(W) - np.cos(w) * np.cos(W) * np.cos(i))
    return A, B, F, G


def bic(chi2, k, n):
    return chi2 + k * np.log(n)


def mcmc_orbit(f, P0, e0, M00, nwalkers=32, nsteps=1500, burn=500, seed=1, Pmin=50.0, Pmax=36525.0, jitter=None, M1=None, Mmax=1.4):
    """Posterior over the nonlinear Keplerian parameters (log P, e, M0) with the 9 linear parameters profiled
    (conditional least squares, i.e. likelihood exp(-chi2_min/2)). Priors: log-uniform P in [Pmin, Pmax] d,
    uniform e in [0, 0.95), uniform M0. Returns an (n, 3) chain of (P, e, M0) and the matching linear solutions
    (n, 9) so that Campbell elements and masses can be derived per sample."""
    import emcee
    rng = np.random.default_rng(seed)

    def lnp(x):
        lP, e, M0 = x
        if not (np.log(Pmin) < lP < np.log(Pmax) and 0 <= e < 0.95):
            return -np.inf
        c, fit = f.chi2_orbit(np.exp(lP), e, M0, jitter=jitter)   # honours f.phys_cap (inf if unphysical)
        return -0.5 * c if np.isfinite(c) else -np.inf

    if M1 is not None:
        f.phys_cap = (M1, Mmax)
    if not np.isfinite(f.chi2_orbit(P0, e0, M00, jitter=jitter)[0]):
        raise ValueError("mcmc_orbit: starting point violates the physical cap; refine with f.phys_cap set first")
    p0 = np.column_stack([np.log(P0) + 1e-3 * rng.standard_normal(nwalkers),
                          np.clip(e0 + 1e-3 * rng.standard_normal(nwalkers), 0, 0.94),
                          M00 + 1e-3 * rng.standard_normal(nwalkers)])
    sam = emcee.EnsembleSampler(nwalkers, 3, lnp)
    sam.run_mcmc(p0, nsteps, progress=False)
    ch = sam.get_chain(discard=burn, thin=10, flat=True)
    lin = []
    for lP, e, M0 in ch:
        _, fit = f.chi2_orbit(np.exp(lP), e, M0, jitter=jitter)
        lin.append(fit["beta"])
    return np.column_stack([np.exp(ch[:, 0]), ch[:, 1], np.mod(ch[:, 2], 2 * np.pi)]), np.array(lin), float(np.mean(sam.acceptance_fraction))


def collapse_transits(d):
    """One along-scan point per FoV transit (weighted mean over its CCDs). All CCDs of a transit share the scan angle
    and are taken within ~40 s, so nothing is lost for orbits; it lets a per-transit jitter absorb attitude/calibration
    noise that is correlated across the CCDs of one transit (the pessimistic-noise lesson of 2026-12-01)."""
    rows = []
    for tid, g in d.groupby("transit_id"):
        wgt = 1.0 / g["sig"].values ** 2
        rows.append(dict(transit_id=tid, t_yr=float(np.average(g["t_yr"], weights=wgt)), sin_t=float(g["sin_t"].mean()),
                         cos_t=float(g["cos_t"].mean()), pf=float(np.average(g["pf"], weights=wgt)),
                         w=float(np.sum(wgt * g["w"].values) / wgt.sum()), sig=float(1.0 / np.sqrt(wgt.sum())), n_ccd=len(g)))
    import pandas as pd
    return pd.DataFrame(rows)


class TL:
    """Transit-level likelihood: one point per FoV transit, with the jitter profiled per model over a fixed grid
    (likelihood = -0.5 chi2 - sum(log sigma_eff), sigma_eff = sqrt(sig^2 + jitter^2)).

    Decision (2026-12-01 04:45, after the referee review): the pre-registered detection statistic lives HERE, not at CCD
    level, and NOTHING is clipped: a 5-sigma clip against any model that lacks the orbit censors the orbit itself (on
    synthetic S1 the clip removed 97 CCDs and 9 transits and pushed a0 from 1.00 to 0.59 mas, truth 1.19); the per-model
    ML jitter absorbs outliers instead. CCD-level numbers are diagnostics only."""

    JG = np.exp(np.linspace(np.log(3e-4), np.log(5.0), 7))

    def __init__(self, d_ccd):
        self.d = collapse_transits(d_ccd).reset_index(drop=True)
        self.w = self.d["w"].values
        self.sig = self.d["sig"].values
        self.D5, _ = base_columns(self.d, "5p")
        self.phys_cap = None

    def _nll(self, D, j):
        s = np.sqrt(self.sig ** 2 + j ** 2)
        beta, cov, chi2, ld = wls(D, self.w, s)
        if beta is None:
            return np.inf, None, None
        return 0.5 * chi2 + np.sum(np.log(s)), beta, cov

    def nll(self, model="5p", extra=None):
        """Profiled -lnL of a linear model (5p / accel / jerk, optionally + extra columns); returns (nll, jitter)."""
        D, _ = base_columns(self.d, model)
        if extra is not None:
            D = np.hstack([D, extra])
        best = (np.inf, 0.0)
        for j in self.JG:
            v, _, _ = self._nll(D, j)
            if v < best[0]:
                best = (v, j)
        return best

    def nll_kep(self, P, e, M0):
        """Profiled -lnL of the Keplerian model with the physical cap (photocentre orbit of a <= Mmax companion)."""
        D = np.hstack([self.D5, orbit_columns(self.d, P, e, M0)])
        best = (np.inf, None, None, None)
        for j in self.JG:
            v, beta, cov = self._nll(D, j)
            if beta is None:
                continue
            if self.phys_cap is not None:
                _, Mmax = self.phys_cap
                plx = beta[2]
                a0 = campbell(beta[5], beta[6], beta[7], beta[8])[0]
                if plx <= 0 or a0 > amax_dark(P, plx, self.phys_cap[0], Mmax):
                    continue
            if v < best[0]:
                best = (v, j, beta, cov)
        return best

    def grid_search(self, Pmin=40.0, Pmax=40000.0, nP=300, e_grid=(0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.88), nM=16):
        Ps = np.exp(np.linspace(np.log(Pmin), np.log(Pmax), nP))
        best = (np.inf, None)
        chi2P = np.full(nP, np.inf)
        for i, P in enumerate(Ps):
            for e in e_grid:
                for M0 in np.linspace(0, 2 * np.pi, nM, endpoint=False):
                    v = self.nll_kep(P, e, M0)[0]
                    if v < chi2P[i]:
                        chi2P[i] = v
                    if v < best[0]:
                        best = (v, (P, e, M0))
        return best, Ps, chi2P

    def refine(self, P, e, M0):
        def obj(x):
            lP, ee, M = x
            if not (0 <= ee < 0.95):
                return 1e30
            v = self.nll_kep(np.exp(lP), ee, M)[0]
            return v if np.isfinite(v) else 1e30
        best = None
        for start in ([np.log(P), e, M0], [np.log(P), min(e + 0.12, 0.93), M0], [np.log(P), max(e - 0.12, 0.0), M0 + 0.4]):
            r = minimize(obj, start, method="Nelder-Mead",
                         options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 8000, "maxfev": 20000})
            if best is None or r.fun < best.fun:
                best = r
        lP, ee, M = best.x
        v, j, beta, cov = self.nll_kep(np.exp(lP), ee, M)
        return {"P": float(np.exp(lP)), "e": float(ee), "M0": float(np.mod(M, 2 * np.pi)), "nll": float(v), "jitter": j,
                "beta": beta, "cov": cov}

    def dbic(self, nll0, nll1, k_diff):
        n = len(self.d)
        return 2.0 * (nll0 - nll1) - k_diff * np.log(n)


def transit_level_tests(d_ccd, P=None, e=None, M0=None, nP=120):
    """Delta-BIC of accel (2 new params) / jerk (4) / Keplerian (7) against 5p, at transit level, jitter profiled.
    All models carry their own jitter, which cancels in the differences. Pass P/e/M0 to evaluate the orbit; otherwise
    the Keplerian is searched here (nP grid points)."""
    tl = TL(d_ccd)
    n5, j5 = tl.nll("5p")
    na, ja = tl.nll("accel")
    nj, jj = tl.nll("jerk")
    if P is None:
        best, Ps, _ = tl.grid_search(nP=nP, nM=10, e_grid=(0.0, 0.3, 0.6, 0.85))
        r = tl.refine(*best[1]) if best[1] is not None else None
        P, e, M0 = (r["P"], r["e"], r["M0"]) if r else (None, None, None)
        nk, jk, per = (r["nll"], r["jitter"], r) if r else (np.inf, np.nan, None)
    else:
        nk, jk, per = tl.nll_kep(P, e, M0)[:3]
    out = dict(n_transits=len(tl.d), jitter_5p=j5, jitter_accel=ja, jitter_jerk=jj, jitter_kep=jk,
               dbic_accel=tl.dbic(n5, na, 2), dbic_jerk=tl.dbic(n5, nj, 4),
               dbic_kep=tl.dbic(n5, nk, 7) if np.isfinite(nk) else np.nan,
               dbic_kep_vs_jerk=tl.dbic(nj, nk, 3) if np.isfinite(nk) else np.nan,
               kep_params=(None if per is None else dict(P=per["P"], e=per["e"], M0=per["M0"])))
    return out


def amax_dark(P_d, plx_mas, M1, Mmax=1.4):
    """Largest photocentre semi-major axis (mas) a companion of mass <= Mmax can produce at period P (dark companion,
    beta = 0, maximises alpha for a given mass)."""
    a_rel = ((M1 + Mmax) * (P_d / 365.25) ** 2) ** (1.0 / 3.0)
    return a_rel * plx_mas * Mmax / (M1 + Mmax)
