"""Fit Gaia DR4 epoch radial velocities of TIC 317801367 at the TESS ephemeris.

Circular orbit, phase fixed by the transits. With phase phi = (t - T0)/P (T0 = mid-transit), the F star recedes from
us before the transit and approaches after it, so its radial velocity is
    v(t) = gamma - K sin(2 pi phi) + c1 (t - tm) + c2 (t - tm)^2
(the trend terms absorb the slow reflex motion from the possible outer companion, K_c ~ 2-5 km/s over ~6 yr).
Sign check: at phi = 0.25 the companion is moving away from us, so the star moves towards us (v < gamma).

Also fitted: a free-phase sinusoid (a sin + b cos) as a consistency check on the phase, and a jitter term.
Decision statistic for 'star vs not': the likelihood ratio Lambda = L(K = K_star) / L(K = 0), with K_star from the
mass of a 0.112 Msun eclipser (8.4 km/s, paper macro nKvlms); and the K posterior -> mass of b (sin i = sin 87.65 deg).
"""
import numpy as np

P_B = 11.6245058
T0_B = 2458475.81296      # BJD_TDB
SIN_I = np.sin(np.radians(87.65))
M_STAR = 1.29             # Msun
G = 6.674e-11; MSUN = 1.989e30; MJUP = 1.898e27; DAY = 86400.0


def K_of_mass(mb_msun, mstar=M_STAR, P=P_B, sini=SIN_I):
    mb = mb_msun * MSUN; ms = mstar * MSUN
    return (2 * np.pi * G / (P * DAY)) ** (1 / 3) * mb * sini / (ms + mb) ** (2 / 3) / 1e3   # km/s


def mass_of_K(K_kms, mstar=M_STAR, P=P_B, sini=SIN_I):
    """Invert K(M_b) numerically (Msun)."""
    K_kms = np.atleast_1d(np.asarray(K_kms, float))
    grid = np.logspace(-5, 0, 4000)
    kg = K_of_mass(grid, mstar, P, sini)
    return np.interp(K_kms, kg, grid, left=0.0, right=np.nan)


def design(t, trend=2, free_phase=False, P=P_B, T0=T0_B):
    ph = 2 * np.pi * (t - T0) / P
    tm = np.mean(t)
    cols = [np.ones_like(t)]
    names = ["gamma"]
    if trend >= 1:
        cols.append((t - tm) / 365.25); names.append("c1")
    if trend >= 2:
        cols.append(((t - tm) / 365.25) ** 2); names.append("c2")
    if free_phase:
        cols += [-np.sin(ph), -np.cos(ph)]; names += ["K_sin", "K_cos"]
    else:
        cols.append(-np.sin(ph)); names.append("K")
    return np.vstack(cols).T, names


def wls(D, v, s):
    Aw = D / s[:, None]; bw = v / s
    N = Aw.T @ Aw
    beta = np.linalg.solve(N, Aw.T @ bw)
    cov = np.linalg.inv(N)
    r = bw - Aw @ beta
    return beta, cov, float(r @ r)


def fit(t, v, sig, jitter=0.0, trend=2, P=P_B, T0=T0_B, K_star=None):
    """Return dict with K, sigma_K, chi2 with/without the orbit, Delta chi2, likelihood ratio star vs zero, and the
    free-phase amplitude/phase."""
    s = np.sqrt(sig ** 2 + jitter ** 2)
    D, names = design(t, trend, False, P, T0)
    beta, cov, chi2 = wls(D, v, s)
    D0 = D[:, :-1]
    b0, c0, chi20 = wls(D0, v, s)
    K, sK = beta[-1], np.sqrt(cov[-1, -1])
    out = dict(K=float(K), sigma_K=float(sK), chi2_orbit=chi2, chi2_null=chi20, dchi2=chi20 - chi2, n=len(t),
               dof=len(t) - D.shape[1], gamma=float(beta[0]))
    if K_star is None:
        K_star = K_of_mass(0.112)
    # profile likelihood at fixed K values (linear Gaussian -> quadratic in K)
    out["lnLR_star_vs_zero"] = float(-0.5 * ((K_star - K) / sK) ** 2 + 0.5 * (K / sK) ** 2)
    Df, nf = design(t, trend, True, P, T0)
    bf, cf, chi2f = wls(Df, v, s)
    out["amp_free"] = float(np.hypot(bf[-2], bf[-1]))
    out["phase_offset_deg"] = float(np.degrees(np.arctan2(bf[-1], bf[-2])))   # 0 = as predicted by the transits
    out["mass_b_Msun"] = float(mass_of_K(max(K, 0.0))[0]) if K > 0 else 0.0
    return out


def fit_robust(t, v, sig, jitter=0.0, trend=2, P=P_B, T0=T0_B, nu=4.0, iters=8):
    """Student-t (nu = 4) version of fit(): IRLS on the same linear design, so a few bad epochs cannot drive K.
    Returns K, sigma_K (with the t variance factor nu/(nu-2)) and the number of epochs with weight < 0.5."""
    s = np.sqrt(sig ** 2 + jitter ** 2)
    D, _ = design(t, trend, False, P, T0)
    beta, cov, _ = wls(D, v, s)
    w = np.ones_like(v)
    for _ in range(iters):
        r = (v - D @ beta) / s
        w_new = (nu + 1.0) / (nu + r ** 2)
        if np.max(np.abs(w_new - w)) < 1e-6:
            break
        w = w_new
        W = w / s ** 2
        N = D.T @ (D * W[:, None])
        try:
            cov = np.linalg.inv(N)
        except np.linalg.LinAlgError:
            break
        beta = cov @ (D.T @ (W * v))
    K = float(beta[-1]); sK = float(np.sqrt(cov[-1, -1] * nu / (nu - 2.0)))
    return dict(K=K, sigma_K=sK, n_downweighted=int(np.sum(w < 0.5)), weights=w.tolist())


def null_test(t, v, sig, jitter=0.0, trend=2, nP=200, seed=0, Pmin=2.0, Pmax=400.0):
    """Empirical null for 'K at a trial ephemeris': fit K at random periods far from the transit ephemeris and its
    first two harmonics. Returns the distribution of K/sigma_K: mean, sd, 99th and max (a data-driven significance)."""
    rng = np.random.default_rng(seed)
    out = []
    tries = 0
    while len(out) < nP and tries < 20 * nP:
        tries += 1
        P = float(np.exp(rng.uniform(np.log(Pmin), np.log(Pmax))))
        if min(abs(P - P_B), abs(P - P_B / 2), abs(P - 2 * P_B), abs(P - P_B / 3)) < 0.02 * P_B:
            continue
        r = fit(t, v, sig, jitter=jitter, trend=trend, P=P, T0=T0_B)
        out.append(r["K"] / r["sigma_K"])
    z = np.array(out)
    return dict(n=len(z), mean=float(z.mean()), sd=float(z.std()), z99=float(np.percentile(z, 99)), zmax=float(z.max()))


def ml_jitter(t, v, sig, trend=2, P=P_B, T0=T0_B):
    """Maximum-likelihood extra scatter for the orbit model at the given ephemeris (P, T0)."""
    best = (np.inf, 0.0)
    for j in np.r_[0, np.logspace(-2, 1.7, 200)]:
        s = np.sqrt(sig ** 2 + j ** 2)
        D, _ = design(t, trend, False, P, T0)
        _, _, chi2 = wls(D, v, s)
        nll = 0.5 * chi2 + np.sum(np.log(s))
        if nll < best[0]:
            best = (nll, j)
    return best[1]
