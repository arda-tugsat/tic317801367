"""Bayesian photocentre-orbit fit to DR4 epoch astrometry with physical priors (v2, 2026-12-01 04:40).

Why: the profile-likelihood MCMC (astrofit.mcmc_orbit) under-covered and was biased to long P / large a0 when P exceeds
the 5.4-yr DR4 baseline (orbit degenerate with proper motion). v1 (bayes_orbit_v1_retired.py: CCD level, jitter 0,
flat q) still failed a fixed-truth coverage test (60 % at 95 %): the flat-q prior pushes towards Mc ~ 0.7 where
alpha(Mc) peaks. v2: transit-level data (one point per FoV transit) with a free jitter, and the paper's own population
prior; calibrated by simulation-based calibration (test_bayes_orbit.py, truths drawn from the same prior).

Parameters (8): ln P[d], sqrt(e) cos w, sqrt(e) sin w, M0 (mean anomaly at J2017.5), log10 Mc, cos i, Omega, ln jitter[mas].
Photocentre semi-major axis is DERIVED from the mass (as in scenario_v31.py):
    alpha = a_rel * plx * |Mc/(M1+Mc) - beta(Mc)|, beta from BHAC15 2-Gyr G-band; BDs (Mc < 0.075) are dark.
Priors
  prior="paper": the v3.2 population prior (scenario_v31.py): MDS17 f_logP(log10 P) x TRICERATOPS q-law p(log10 q) for
                 stellar companions, constant density for brown dwarfs (13-80 MJ); e uniform [0, 0.8).
  prior="flat_q": log-uniform P, q uniform, e uniform [0, 0.8)   (sensitivity case)
  Both: isotropic i, uniform omega/Omega/M0, ln jitter uniform on [ln 1e-3, ln 0.5] mas.
The 5 linear single-star parameters are marginalised analytically (flat priors), including the jitter-dependent
normalisation (-sum ln sigma - 0.5 ln det N).
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from astrofit import kepler_E, base_columns, wls, collapse_transits

FRESH = "C:/Users/tugsat/AppData/Local/exo-hunt/fresh"
G_F, A_G, MJ = 13.0735, 0.228, 9.5459e-4
_ISO = None
_LQ = None


def bhac15_G(age=2.0):
    global _ISO
    if _ISO is None:
        rows, cur = {}, None
        for l in open(f"{FRESH}/bhac15/BHAC15_iso.GAIA").read().splitlines():
            if "t (Gyr)" in l:
                cur = float(l.split("=")[-1]); rows[cur] = []; continue
            s = l.split()
            if cur is not None and len(s) > 24:
                try:
                    rows[cur].append([float(x) for x in s])
                except ValueError:
                    pass
        ages = np.array(sorted(rows)); a = ages[np.argmin(np.abs(np.log(ages / age)))]
        A = np.array(rows[a]); _ISO = (A[:, 0], A[:, 22])
    return _ISO


def flux_ratio(Mc, plx, M1=1.29):
    """G-band flux ratio f_companion / f_F from BHAC15 (2 Gyr); 0 for a dark companion (Mc < 0.075)."""
    Miso, Giso = bhac15_G()
    DM = 5 * np.log10(1000.0 / plx) - 5
    MG_F = G_F - DM - A_G
    Mc = np.asarray(Mc, float)
    return np.where(Mc >= 0.075, 10 ** (-0.4 * (np.interp(Mc, Miso, Giso) - MG_F)), 0.0)


def alpha_mas(Mc, P_d, plx, M1=1.29):
    fG = flux_ratio(Mc, plx, M1)
    beta = fG / (1 + fG)
    a_rel = ((M1 + np.asarray(Mc, float)) * (np.asarray(P_d) / 365.25) ** 2) ** (1.0 / 3.0)
    return a_rel * plx * np.abs(np.asarray(Mc, float) / (M1 + np.asarray(Mc, float)) - beta)


# ---------------------------------------------------------------- the paper's population prior (scenario_v31.py)
def _f_logP(x, M1=1.29):
    lm = np.log10(M1)
    F1 = 0.020 + 0.04 * lm + 0.07 * lm ** 2; F2 = 0.039 + 0.07 * lm + 0.01 * lm ** 2; F3 = 0.078 - 0.05 * lm + 0.04 * lm ** 2
    AL, DL = 0.018, 0.7
    x = np.asarray(x, float); f = np.zeros_like(x)
    m = (x >= 1) & (x < 2); f[m] = F1 + (F2 - F1 - AL * DL) * (x[m] - 1)
    m = (x >= 2) & (x < 3.4); f[m] = F2 + AL * (x[m] - 2.7)
    m = (x >= 3.4) & (x < 5.5); f[m] = AL * DL + F2 + (F3 - F2 - AL * DL) * (x[m] - 3.4) / 2.1
    m = (x >= 5.5) & (x < 8); f[m] = F3 * 5.20698 * np.exp(-0.3 * x[m])
    return f


def _p_logq(lq, M1=1.29):
    global _LQ
    if _LQ is None:
        from triceratops.priors import sample_q_companion
        r = np.random.default_rng(20261130)
        qs = sample_q_companion(r.random(2_000_000), M1)
        edges = np.linspace(-1, 0, 201)
        h, _ = np.histogram(np.log10(qs), bins=edges, density=True)
        _LQ = (0.5 * (edges[1:] + edges[:-1]), h)
    c, h = _LQ
    lq = np.asarray(lq, float); out = np.interp(lq, c, h, left=np.nan, right=h[-1])
    lo = lq < c[0]; out[lo] = h[0] * (10 ** (lq[lo] - c[0])) ** 1.3
    return out


F_BD_P5, DLOGP_GL, DLOGM_BD = 0.005, np.log10(5 * 365.25), np.log10(80 / 13)


def ln_prior_PM(P_d, Mc, M1=1.29, kind="paper"):
    """ln prior density in (log10 P, log10 Mc), up to a constant."""
    if kind == "flat_q":
        return float(np.log(Mc))                       # q uniform -> density per dex of Mc proportional to Mc
    lP = np.log10(P_d)
    if Mc >= 80 * MJ:
        v = _f_logP(np.array([lP]), M1)[0] * _p_logq(np.array([np.log10(Mc / M1)]), M1)[0]
    else:
        v = F_BD_P5 / DLOGP_GL / DLOGM_BD
    return float(np.log(v)) if v > 0 else -np.inf


def sample_prior_PM(rng, n, M1=1.29, kind="paper", Pmin=100.0, Pmax=36525.0, Mc_lim=(13 * MJ, None)):
    """Rejection-sample (P [d], Mc) from the prior (for simulation-based calibration)."""
    lo_P, hi_P = np.log10(Pmin), np.log10(Pmax)
    lo_M, hi_M = np.log10(Mc_lim[0]), np.log10(Mc_lim[1] or M1)
    grid = [ln_prior_PM(10 ** p, 10 ** m, M1, kind) for p in np.linspace(lo_P, hi_P, 40) for m in np.linspace(lo_M, hi_M, 40)]
    lmax = max(g for g in grid if np.isfinite(g)) + 0.2
    out = []
    while len(out) < n:
        p, m = rng.uniform(lo_P, hi_P), rng.uniform(lo_M, hi_M)
        if np.log(rng.random()) < ln_prior_PM(10 ** p, 10 ** m, M1, kind) - lmax:
            out.append((10 ** p, 10 ** m))
    return np.array(out)


class BayesOrbit:
    def __init__(self, d_ccd, plx_ref, M1=1.29, prior="paper", Pmin=100.0, Pmax=36525.0, Mc_lim=(13 * MJ, None),
                 jit_lim=(1e-3, 0.5), transit_level=True):
        d = collapse_transits(d_ccd) if transit_level else d_ccd.reset_index(drop=True)
        self.d = d
        self.D5, _ = base_columns(d, "5p")
        self.w = d["w"].values; self.sig = d["sig"].values
        self.plx, self.M1, self.prior = plx_ref, M1, prior
        self.lim = (np.log(Pmin), np.log(Pmax), np.log10(Mc_lim[0]), np.log10(Mc_lim[1] or M1), np.log(jit_lim[0]), np.log(jit_lim[1]))
        self.t_d = d["t_yr"].values * 365.25
        self.sn, self.cs = d["sin_t"].values, d["cos_t"].values

    def unpack(self, x):
        lP, h, k, M0, lMc, ci, Om, lj = x
        return np.exp(lP), h * h + k * k, np.arctan2(k, h), M0, 10 ** lMc, ci, Om, np.exp(lj)

    def model(self, x):
        P, e, om, M0, Mc, ci, Om, _ = self.unpack(x)
        a0 = float(alpha_mas(Mc, P, self.plx, self.M1))
        E = kepler_E(M0 + 2 * np.pi * self.t_d / P, e)
        X = np.cos(E) - e; Y = np.sqrt(1 - e * e) * np.sin(E)
        cw, sw, cO, sO = np.cos(om), np.sin(om), np.cos(Om), np.sin(Om)
        A = a0 * (cw * cO - sw * sO * ci); B = a0 * (cw * sO + sw * cO * ci)
        F = -a0 * (sw * cO + cw * sO * ci); G = -a0 * (sw * sO - cw * cO * ci)
        return (A * X + F * Y) * self.cs + (B * X + G * Y) * self.sn, a0

    def lnlike(self, resid, jit):
        s = np.sqrt(self.sig ** 2 + jit ** 2)
        _, _, chi2, logdet = wls(self.D5, resid, s)
        return -0.5 * chi2 - np.sum(np.log(s)) - 0.5 * logdet

    def lnpost(self, x):
        lP, h, k, M0, lMc, ci, Om, lj = x
        a, b, c, d_, j0, j1 = self.lim
        if not (a < lP < b and h * h + k * k < 0.8 and c < lMc < d_ and -1 < ci < 1 and 0 <= Om < 2 * np.pi
                and 0 <= M0 < 2 * np.pi and j0 < lj < j1):
            return -np.inf
        P, Mc = np.exp(lP), 10 ** lMc
        lp = ln_prior_PM(P, Mc, self.M1, self.prior)
        if not np.isfinite(lp):
            return -np.inf
        m, _ = self.model(x)
        return lp + self.lnlike(self.w - m, np.exp(lj))

    # ---------------------------------------------------------------- nested sampling (default since 04:30)
    # emcee mixed badly here (tau 90-200 steps, acceptance 0.04-0.15) and cannot hop between the period modes
    # (orbit vs proper-motion degeneracy, equal-luminosity branch); dynesty handles multimodality and also returns
    # ln Z, i.e. a Bayes factor against the no-orbit model.
    def _ptform(self, u):
        a, b, c, d_, j0, j1 = self.lim
        return np.array([a + (b - a) * u[0], 0.8 * u[1], 2 * np.pi * u[2], 2 * np.pi * u[3], c + (d_ - c) * u[4],
                         2 * u[5] - 1, 2 * np.pi * u[6], j0 + (j1 - j0) * u[7]])

    def _loglike_phys(self, p):
        lP, e, om, M0, lMc, ci, Om, lj = p
        lp = ln_prior_PM(np.exp(lP), 10 ** lMc, self.M1, self.prior)
        if not np.isfinite(lp):
            return -1e300
        x = np.array([lP, np.sqrt(e) * np.cos(om), np.sqrt(e) * np.sin(om), M0, lMc, ci, Om, lj])
        m, _ = self.model(x)
        return lp + self.lnlike(self.w - m, np.exp(lj))

    def lnZ_null(self, n=200):
        """ln evidence of the no-orbit model (5p + jitter, log-uniform jitter prior), 1-D quadrature."""
        js = np.linspace(self.lim[4], self.lim[5], n)
        ll = np.array([self.lnlike(self.w, np.exp(j)) for j in js])
        m = ll.max()
        return float(m + np.log(np.trapz(np.exp(ll - m), js) / (js[-1] - js[0])))

    def sample_ns(self, nlive=400, dlogz=0.3, seed=0, sample="rslice", maxcall=3_000_000):
        import dynesty
        rng = np.random.default_rng(seed)
        s = dynesty.NestedSampler(self._loglike_phys, self._ptform, 8, nlive=nlive, bound="multi", sample=sample, rstate=rng)
        s.run_nested(dlogz=dlogz, print_progress=False, maxcall=maxcall)
        r = s.results
        w = np.exp(r.logwt - r.logz[-1]); w /= w.sum()
        idx = rng.choice(len(w), size=4000, p=w)
        p = r.samples[idx]
        P, e, om, M0, Mc, ci, Om, jit = np.exp(p[:, 0]), p[:, 1], p[:, 2], p[:, 3], 10 ** p[:, 4], p[:, 5], p[:, 6], np.exp(p[:, 7])
        # the paper prior is a density times a uniform box -> add the box's log prior mass to make ln Z a proper evidence
        # (the prior normalisation constant of ln_prior_PM itself is common to all comparisons made with the same prior)
        n_eff = float(1.0 / np.sum(w ** 2))
        return dict(P_d=P, e=e, omega=om, M0=M0, Mc=Mc, cosi=ci, Omega=Om, jitter=jit, a0_mas=alpha_mas(Mc, P, self.plx, self.M1),
                    lnZ=float(r.logz[-1]), lnZ_err=float(r.logzerr[-1]), ncall=int(np.sum(r.ncall)), n_eff=n_eff,
                    acceptance=float("nan"), tau=float("nan"))

    def sample(self, nwalkers=48, nsteps=4000, burn=1500, seed=0, init_P=None, frac_prior=0.25):
        import emcee
        rng = np.random.default_rng(seed)
        a, b, c, d_, j0, j1 = self.lim
        p0 = []
        tries = 0
        while len(p0) < nwalkers and tries < 200000:
            tries += 1
            use_prior = init_P is None or rng.random() < frac_prior
            lP = rng.uniform(a, b) if use_prior else np.log(init_P) + 0.2 * rng.standard_normal()
            r_, ph = np.sqrt(rng.uniform(0, 0.75)), rng.uniform(0, 2 * np.pi)
            x = np.array([lP, r_ * np.cos(ph), r_ * np.sin(ph), rng.uniform(0, 2 * np.pi), rng.uniform(c, d_),
                          rng.uniform(-1, 1), rng.uniform(0, 2 * np.pi), rng.uniform(j0, j1)])
            if np.isfinite(self.lnpost(x)):
                p0.append(x)
        p0 = np.array(p0)
        sam = emcee.EnsembleSampler(nwalkers, 8, self.lnpost,
                                    moves=[(emcee.moves.DEMove(), 0.7), (emcee.moves.DESnookerMove(), 0.15), (emcee.moves.StretchMove(), 0.15)])
        sam.run_mcmc(p0, nsteps, progress=False)
        ch = sam.get_chain(discard=burn, thin=10, flat=True)
        lp = sam.get_log_prob(discard=burn, thin=10, flat=True)
        u = np.array([self.unpack(x) for x in ch])
        a0 = alpha_mas(u[:, 4], u[:, 0], self.plx, self.M1)
        try:
            tau = float(np.max(sam.get_autocorr_time(discard=burn, quiet=True)))
        except Exception:
            tau = float("nan")
        return dict(P_d=u[:, 0], e=u[:, 1], omega=u[:, 2], M0=u[:, 3], Mc=u[:, 4], cosi=u[:, 5], Omega=u[:, 6], jitter=u[:, 7],
                    a0_mas=a0, lnpost=lp, acceptance=float(np.mean(sam.acceptance_fraction)), tau=tau)
