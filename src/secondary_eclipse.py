"""Secondary-eclipse limit for TIC 317801367 b from all eight TESS sectors.

Per sector:
  * transit-calibrated dilution: scale s of the best-fit batman transit (k, b, a/R*, LD from fitF) in that
    sector's aperture, f = 1 - s (1 - m(t)); s absorbs the M-dwarf dilution of that aperture;
  * occultation: uniform-disk eclipse shape of the same geometry centred at phase phi, amplitude d (diluted),
    each event with its own linear baseline over +-1.5 T14 around the eclipse window;
  * the undiluted depth is d / s;
  * noise: the robust scatter of d over many trial phases away from transit and phase 0.5 (red-noise
    calibrated, Section 'secondary' of the skill), not the formal least-squares error.
Combined: inverse-variance mean over sectors at every phase of a scan (eccentric orbits move the eclipse).
Output: results/secondary_317801367.json
"""
import json, warnings
import numpy as np
import batman

warnings.filterwarnings("ignore")
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
d = np.load(f"{PROJ}/results/system_lc_317801367.npz")
T, F, S = d["t"], d["f"], d["s"]
ex = json.load(open(f"{PROJ}/results/extra_317801367.json"))["ephemeris"]
P, T0 = ex["P"], ex["T0_btjd_E0"]
fit = json.load(open(f"{PROJ}/results/fitF_317801367.json"))
k, b, aR = fit["k"][1], fit["b"][1], fit["aR"][1]
inc = np.degrees(np.arccos(b / aR))
T14 = fit["T14_h"][1] / 24.0
u = [0.22, 0.31]


def bm(t, ld="quadratic", uu=u, texp=2 / 1440):
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w = 0.0, P, k, aR, inc, 0.0, 90.0
    p.limb_dark, p.u = ld, (uu if ld == "quadratic" else [])
    m = batman.TransitModel(p, t, supersample_factor=3, exp_time=texp)
    return m.light_curve(p)


def phase_of(t):
    return ((t - T0) / P) % 1.0


def fit_amp(t, f, shape, centres, half):
    """Joint fit of one amplitude + a linear baseline per event window. Returns amp, formal err, n_events."""
    cols, rows_f, blocks = [], [], []
    for c in centres:
        m = np.abs(t - c) < half
        if m.sum() < 20 or shape[m].max() < 0.5:   # need data inside the eclipse
            continue
        blocks.append(m)
    if not blocks:
        return np.nan, np.nan, 0
    n = sum(m.sum() for m in blocks)
    A = np.zeros((n, 1 + 2 * len(blocks))); y = np.zeros(n); i = 0
    for j, m in enumerate(blocks):
        nn = m.sum(); tt = t[m] - t[m].mean()
        A[i:i + nn, 0] = -shape[m]; A[i:i + nn, 1 + 2 * j] = 1; A[i:i + nn, 2 + 2 * j] = tt; y[i:i + nn] = f[m]; i += nn
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    cov = np.linalg.pinv(A.T @ A) * np.var(res)
    return coef[0], np.sqrt(cov[0, 0]), len(blocks)


out = {"P": P, "T0_btjd": T0, "k": k, "b": b, "aR": aR, "T14_d": T14, "sectors": {}}
phases = np.round(np.arange(0.10, 0.901, 0.0025), 4)
scan = {}
rng = np.random.default_rng(42)
for sec in np.unique(S):
    m = S == sec
    t, f = T[m], F[m]
    texp = np.median(np.diff(t))
    good = np.isfinite(f)
    t, f = t[good], f[good]
    # ---- transit scale (dilution) with per-event baseline
    # area-normalised like the occultation shape (max ~1.1 with limb darkening), so the fitted amplitude is
    # s * k^2 and the dilution scale is s = amplitude / k^2
    tr_shape = (1 - bm(t - T0 - np.round((t - T0) / P) * P, texp=texp)) / k ** 2
    ep = np.unique(np.round((t - T0) / P))
    a_tr, a_tr_err, ntr = fit_amp(t, f - 1, tr_shape, T0 + ep * P, 1.5 * T14 + T14 / 2)
    s_tr, s_tr_err = a_tr / k ** 2, a_tr_err / k ** 2
    # ---- occultation shape (uniform disk, area-normalised) for an arbitrary phase
    def occ_shape(phi):
        dt = t - T0 - phi * P
        dt = dt - np.round(dt / P) * P
        return (1 - bm(dt, ld="uniform", texp=texp)) / k ** 2
    def amp_at(phi):
        sh = occ_shape(phi)
        centres = T0 + phi * P + np.unique(np.round((t - T0 - phi * P) / P)) * P
        return fit_amp(t, f - 1, sh, centres, 1.5 * T14 + T14 / 2)
    a05, e05, n05 = amp_at(0.5)
    # empirical noise: trial phases away from transit (|phi|>0.1) and from 0.5 (|phi-0.5|>0.04)
    trial = np.concatenate([rng.uniform(0.10, 0.46, 150), rng.uniform(0.54, 0.90, 150)])
    amps = np.array([amp_at(p)[0] for p in trial]); amps = amps[np.isfinite(amps)]
    sig_emp = 1.4826 * np.median(np.abs(amps - np.median(amps)))
    out["sectors"][int(sec)] = dict(n=int(len(t)), texp_min=float(texp * 1440), transit_scale=float(s_tr), transit_scale_err=float(s_tr_err),
                                    n_transits=int(ntr), occ_diluted_ppm=float(a05 * 1e6), occ_formal_ppm=float(e05 * 1e6),
                                    occ_emp_sigma_ppm=float(sig_emp * 1e6), red_noise_factor=float(sig_emp / e05) if e05 > 0 else None,
                                    n_occ_events=int(n05), occ_undiluted_ppm=float(a05 / s_tr * 1e6),
                                    occ_undiluted_sigma_ppm=float(max(sig_emp, e05) / s_tr * 1e6))
    print(sec, json.dumps(out["sectors"][int(sec)]))
    # phase scan
    sc = []
    for ph in phases:
        a, e, n = amp_at(ph)
        sc.append((a / s_tr if np.isfinite(a) else np.nan, max(sig_emp, e if np.isfinite(e) else 0) / s_tr))
    scan[int(sec)] = np.array(sc)

# ---- combine
secs = sorted(out["sectors"])
v = np.array([out["sectors"][s]["occ_undiluted_ppm"] for s in secs]); sg = np.array([out["sectors"][s]["occ_undiluted_sigma_ppm"] for s in secs])
ok = np.isfinite(v) & (np.array([out["sectors"][s]["n_occ_events"] for s in secs]) > 0)
w = 1 / sg[ok] ** 2
out["combined_phase05"] = dict(depth_ppm=float(np.sum(w * v[ok]) / np.sum(w)), sigma_ppm=float(1 / np.sqrt(np.sum(w))),
                               chi2_between_sectors=float(np.sum(w * (v[ok] - np.sum(w * v[ok]) / np.sum(w)) ** 2)), n_sectors=int(ok.sum()))
# combined scan
num = np.zeros(len(phases)); den = np.zeros(len(phases))
for s in secs:
    a, e = scan[s][:, 0], scan[s][:, 1]
    g = np.isfinite(a) & np.isfinite(e) & (e > 0)
    num[g] += a[g] / e[g] ** 2; den[g] += 1 / e[g] ** 2
comb = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan); combs = np.where(den > 0, 1 / np.sqrt(np.where(den > 0, den, 1)), np.nan)
z = comb / combs
out["scan"] = dict(phase=phases.tolist(), depth_ppm=(comb * 1e6).tolist(), sigma_ppm=(combs * 1e6).tolist())
i = int(np.nanargmax(z))
out["scan_summary"] = dict(max_snr=float(z[i]), phase_at_max=float(phases[i]), depth_at_max_ppm=float(comb[i] * 1e6),
                           median_sigma_ppm=float(np.nanmedian(combs * 1e6)),
                           upper_3sigma_any_phase_ppm=float(np.nanmax((comb + 3 * combs) * 1e6)))
print("COMBINED phase 0.5:", out["combined_phase05"])
print("SCAN:", out["scan_summary"])
json.dump(out, open(f"{PROJ}/results/secondary_317801367.json", "w"), indent=1)
