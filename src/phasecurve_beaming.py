"""Doppler-beaming test of TIC 317801367 b with the TESS 2-min pixels we already have (night shift 2026-12-01).

A 0.112 Msun companion makes the F star move with K = 8.4 km/s; relativistic beaming then modulates its flux as
    dF/F = +A_beam sin(2 pi phi),  A_beam = alpha_beam * 4 K / c,
phi = phase from mid-transit (the star approaches us at phi = 0.25). For T_eff = 6300 K in the TESS band
(blackbody, lambda_eff = 800 nm) alpha_beam = x e^x / (4 (e^x - 1)) = 0.76, so A_beam = 85 ppm. A planet gives ~1 ppm.
Reflection (-A_ref cos 2 pi phi) and ellipsoidal (-A_ell cos 4 pi phi, ~22 ppm for the star case) are fitted alongside.

Data: aperture A (pixels nearest the F star, two_aperture.py) of the four SPOC 2-min TPFs of the red dwarf
TIC 317801371 (Sectors 6, 33, 107, 108), NOT flattened; the red dwarf's 0.452-d spot signal is divided out per
segment (search.remove_rotation); flares clipped; transits and secondary eclipses masked; 30-min bins.
Systematics model: per-segment (TESS orbit) quadratic in time. Observed amplitudes are diluted by fracA.

Calibration (do-not-sabotage): (1) empirical null distribution of the fitted A_beam at false ephemerides
(P' = 7-17 d excluding 11.1-12.1 d, random phase), (2) injection of an 85 ppm x fracA beaming signal into the
raw aperture flux at the true ephemeris and recovery through the identical pipeline.
"""
import glob, json, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
import lightkurve as lk
sys.path.insert(0, r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/src")
import search  # noqa: E402

PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
CACHE = "C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache/mastDownload/TESS"
P, T0_BTJD, T14 = 11.6245058, 2458475.81296 - 2457000.0, 3.74 / 24
x = 6.626e-34 * 2.998e8 / (800e-9 * 1.381e-23 * 6300.0)
ALPHA_B = x * np.exp(x) / (4 * (np.exp(x) - 1))
A_STAR = ALPHA_B * 4 * 8.397 / 299792.458        # 0.112 Msun


def raw_aperture(sec):
    fn = glob.glob(f"{CACHE}/*s{sec:04d}-0000000317801371*/*_tp.fits")[0]
    tpf = lk.read(fn, quality_bitmask="hard")
    z = np.load(f"{PROJ}/results/apA_317801367_s{sec}.npz")
    t = tpf.time.value; F = tpf.flux.value.astype(float)
    ok = np.isfinite(t) & np.all(np.isfinite(F.reshape(len(t), -1)), axis=1)
    t, F = t[ok], F[ok]
    m = np.zeros(F.shape[1:], bool)
    for c, r in z["ap_pixels"]:
        m[int(r - tpf.row), int(c - tpf.column)] = True
    lc = F[:, m].sum(1)
    return t, lc / np.nanmedian(lc), float(z["fracA"])


def prep(t, f):
    f, _ = search.remove_rotation(t, f)
    ph = ((t - T0_BTJD) / P) % 1.0
    dph = np.minimum(ph, 1 - ph) * P
    dsec = np.abs(ph - 0.5) * P
    keep = (dph > 0.75 * T14) & (dsec > 0.75 * T14)
    # flares: iterative upper clip on a 0.5-d running median residual
    from scipy.ndimage import median_filter
    r = f - median_filter(f, size=361, mode="nearest")
    s = 1.4826 * np.median(np.abs(r - np.median(r)))
    keep &= r < 4 * s
    t, f = t[keep], f[keep]
    # 30-min bins
    k = np.floor((t - t[0]) / (30 / 1440)).astype(int)
    u, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
    tb = np.bincount(inv, t) / cnt; fb = np.bincount(inv, f) / cnt
    good = cnt >= 8
    return tb[good], fb[good]


def segments(t):
    g = np.where(np.diff(t) > 0.5)[0]
    b = np.r_[0, g + 1, len(t)]
    return [(b[i], b[i + 1]) for i in range(len(b) - 1)]


def fit_all(data, Pp=P, T0p=T0_BTJD, order=2):
    """data: list of (t, f, fracA). Returns intrinsic (A_beam, A_ref, A_ell) and the formal errors scaled by rms."""
    cols_sys, cols_ph, y = [], [], []
    nsys = sum(len(segments(t)) * (order + 1) for t, _, _ in data)
    rows = sum(len(t) for t, _, _ in data)
    X = np.zeros((rows, nsys + 3)); Y = np.zeros(rows)
    i0, j0 = 0, 0
    for t, f, fa in data:
        n = len(t)
        for a, b in segments(t):
            tc = (t[a:b] - t[a:b].mean()) / 13.0
            for p in range(order + 1):
                X[i0 + a:i0 + b, j0] = tc ** p; j0 += 1
        ph = 2 * np.pi * ((t - T0p) / Pp)
        X[i0:i0 + n, nsys] = fa * np.sin(ph)
        X[i0:i0 + n, nsys + 1] = -fa * np.cos(ph)
        X[i0:i0 + n, nsys + 2] = -fa * np.cos(2 * ph)
        Y[i0:i0 + n] = f - 1.0
        i0 += n
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    r = Y - X @ beta
    s2 = np.sum(r ** 2) / (len(Y) - X.shape[1])
    cov = s2 * np.linalg.inv(X.T @ X)
    return beta[-3:], np.sqrt(np.diag(cov)[-3:]), float(np.sqrt(s2))


if __name__ == "__main__":
    raw = {s: raw_aperture(s) for s in (6, 33, 107, 108)}
    data = []
    for s, (t, f, fa) in raw.items():
        tb, fb = prep(t, f)
        data.append((tb, fb, fa))
        print(f"S{s}: {len(tb)} 30-min bins, fracA {fa:.2f}, rms {1e6 * np.std(fb):.0f} ppm", flush=True)
    est, err, rms = fit_all(data)
    out = dict(alpha_beam=ALPHA_B, A_beam_expected_star_ppm=1e6 * A_STAR, A_beam_fit_ppm=1e6 * est[0], A_beam_formal_err_ppm=1e6 * err[0],
               A_ref_fit_ppm=1e6 * est[1], A_ell_fit_ppm=1e6 * est[2], bin_rms_ppm=1e6 * rms)
    # (1) empirical null at false ephemerides
    rng = np.random.default_rng(7)
    null = []
    for _ in range(300):
        Pp = rng.uniform(7, 17)
        if abs(Pp - P) < 0.5:
            continue
        e_, _, _ = fit_all(data, Pp, T0_BTJD + rng.uniform(0, Pp))
        null.append(e_[0])
    null = np.array(null)
    out["null_sd_ppm"] = 1e6 * float(np.std(null)); out["null_n"] = int(len(null))
    out["z_emp"] = float(est[0] / np.std(null))
    # (2) injection-recovery through the identical pipeline
    rec = []
    for k in range(5):
        inj = []
        sh = rng.uniform(-0.3, 0.3)   # small phase jitter -> recover at the true ephemeris anyway
        for s, (t, f, fa) in raw.items():
            ph = 2 * np.pi * (t - T0_BTJD) / P
            fi = f * (1 + fa * A_STAR * np.sin(ph))
            tb, fb = prep(t, fi)
            inj.append((tb, fb, fa))
        e_, _, _ = fit_all(inj)
        rec.append(e_[0] - est[0])
    out["injection_recovered_ppm"] = [1e6 * float(v) for v in rec]
    out["recovery_fraction"] = float(np.mean(rec) / A_STAR)
    # likelihood ratio star vs planet given the empirical noise
    sd = np.std(null)
    out["lnLR_star_vs_planet"] = float(-0.5 * ((est[0] - out["recovery_fraction"] * A_STAR) / sd) ** 2 + 0.5 * ((est[0] - 0.0) / sd) ** 2)
    print(json.dumps(out, indent=1))
    json.dump(out, open(f"{PROJ}/results/beaming_test_317801367.json", "w"), indent=1)
