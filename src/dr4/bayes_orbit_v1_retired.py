"""Physical-prior Bayesian fit of a photocentre orbit to DR4 epoch astrometry (replaces the profile-likelihood MCMC,
which under-covered and was biased to long P / large a0 when P exceeds the 5.4-yr DR4 baseline; 2026-12-01 04:05).

Parameters (7 nonlinear): log P, sqrt(e) cos w, sqrt(e) sin w, M0 (mean anomaly at J2017.5), Mc, cos i, Omega.
The photocentre semi-major axis is DERIVED, not free:
    alpha = a_rel * plx * |Mc / (M1 + Mc) - beta(Mc)|,  beta = L_G,c / (L_G,F + L_G,c) from BHAC15 (2 Gyr) G-band,
    a_rel = ((M1 + Mc) P^2)^(1/3) [au, yr, Msun]
exactly as in the paper's scenario model, so the prior on the orbit size follows from a prior on the MASS.
Priors (data-independent, standard for solar-type binaries): log P uniform on [100 d, 100 yr]; e uniform [0, 0.95)
(uniform in the sqrt(e)-disk); omega, Omega, M0 uniform; cos i uniform (isotropic); q = Mc/M1 uniform on
[0.075/M1, 1] (Raghavan et al. 2010; Moe & Di Stefano 2017: flat q for solar-type primaries).
The 5 linear single-star parameters are marginalised analytically (flat priors; their normal matrix does not depend
on the orbit parameters, so the marginal equals the profile up to a constant).
Parallax used inside alpha: plx_ref (from the best Keplerian fit; 1 % precision, negligible next to the mass).
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from astrofit import kepler_E, base_columns, wls

FRESH = "C:/Users/tugsat/AppData/Local/exo-hunt/fresh"
G_F, A_G = 13.0735, 0.228          # F star apparent G and extinction (paper)
_ISO = None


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


def alpha_mas(Mc, P_d, plx, M1=1.29):
    Miso, Giso = bhac15_G()
    DM = 5 * np.log10(1000.0 / plx) - 5
    MG_F = G_F - DM - A_G
    fG = np.where(Mc >= 0.075, 10 ** (-0.4 * (np.interp(Mc, Miso, Giso) - MG_F)), 0.0)
    beta = fG / (1 + fG)
    a_rel = ((M1 + Mc) * (P_d / 365.25) ** 2) ** (1.0 / 3.0)
    return a_rel * plx * np.abs(Mc / (M1 + Mc) - beta)


class BayesOrbit:
    def __init__(self, d, plx_ref, M1=1.29, Pmin=100.0, Pmax=36525.0, Mc_min=0.075, jitter=0.0):
        self.d = d.reset_index(drop=True)
        self.D5, _ = base_columns(self.d, "5p")
        self.w = self.d["w"].values
        self.s = np.sqrt(self.d["sig"].values ** 2 + jitter ** 2)
        self.plx, self.M1 = plx_ref, M1
        self.lim = (np.log(Pmin), np.log(Pmax), Mc_min, M1)
        self.t_d = self.d["t_yr"].values * 365.25
        self.sn, self.cs = self.d["sin_t"].values, self.d["cos_t"].values
        _, _, self.chi2_null, _ = wls(self.D5, self.w, self.s)

    def unpack(self, x):
        lP, h, k, M0, Mc, ci, Om = x
        e = h * h + k * k; om = np.arctan2(k, h)
        return np.exp(lP), e, om, M0, Mc, ci, Om

    def model(self, x):
        P, e, om, M0, Mc, ci, Om = self.unpack(x)
        a0 = alpha_mas(Mc, P, self.plx, self.M1)
        E = kepler_E(M0 + 2 * np.pi * self.t_d / P, e)
        X = np.cos(E) - e; Y = np.sqrt(1 - e * e) * np.sin(E)
        si = np.sqrt(max(1 - ci * ci, 0.0))
        cw, sw, cO, sO = np.cos(om), np.sin(om), np.cos(Om), np.sin(Om)
        A = a0 * (cw * cO - sw * sO * ci); B = a0 * (cw * sO + sw * cO * ci)
        F = -a0 * (sw * cO + cw * sO * ci); G = -a0 * (sw * sO - cw * cO * ci)
        return (A * X + F * Y) * self.cs + (B * X + G * Y) * self.sn, a0

    def lnpost(self, x):
        lP, h, k, M0, Mc, ci, Om = x
        lo, hi, mlo, mhi = self.lim
        if not (lo < lP < hi and h * h + k * k < 0.95 and mlo < Mc < mhi and -1 < ci < 1 and 0 <= Om < 2 * np.pi and 0 <= M0 < 2 * np.pi):
            return -np.inf
        m, _ = self.model(x)
        _, _, chi2, _ = wls(self.D5, self.w - m, self.s)
        return -0.5 * chi2

    def sample(self, start=None, nwalkers=40, nsteps=4000, burn=1500, seed=0, init_P=None):
        """Initialise from the prior restricted to a period window around init_P (if given), run emcee."""
        import emcee
        rng = np.random.default_rng(seed)
        lo, hi, mlo, mhi = self.lim
        p0 = []
        while len(p0) < nwalkers:
            lP = np.log(init_P) + 0.3 * rng.standard_normal() if init_P else rng.uniform(lo, hi)
            r, ph = np.sqrt(rng.uniform(0, 0.8)), rng.uniform(0, 2 * np.pi)
            x = np.array([lP, r * np.cos(ph), r * np.sin(ph), rng.uniform(0, 2 * np.pi), rng.uniform(mlo, mhi), rng.uniform(-1, 1), rng.uniform(0, 2 * np.pi)])
            if np.isfinite(self.lnpost(x)):
                p0.append(x)
        p0 = np.array(p0)
        # short optimisation stage: keep the best half and jitter around them (emcee needs a non-degenerate ball)
        lp = np.array([self.lnpost(x) for x in p0])
        mv = [emcee.moves.DEMove(), emcee.moves.DESnookerMove()]
        sam = emcee.EnsembleSampler(nwalkers, 7, self.lnpost, moves=[(mv[0], 0.8), (mv[1], 0.2)])
        sam.run_mcmc(p0, nsteps, progress=False)
        ch = sam.get_chain(discard=burn, thin=10, flat=True)
        lpc = sam.get_log_prob(discard=burn, thin=10, flat=True)
        out = np.array([self.unpack(x) for x in ch])          # P, e, om, M0, Mc, ci, Om
        a0 = alpha_mas(out[:, 4], out[:, 0], self.plx, self.M1)
        return dict(P_d=out[:, 0], e=out[:, 1], omega=out[:, 2], M0=out[:, 3], Mc=out[:, 4], cosi=out[:, 5], Omega=out[:, 6],
                    a0_mas=a0, lnpost=lpc, acceptance=float(np.mean(sam.acceptance_fraction)),
                    dchi2_best=float(self.chi2_null + 2 * lpc.max()))
