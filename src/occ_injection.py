"""Depth recovery of the secondary-eclipse scan (Mythos v3.1 review, M-C): inject occultations into the RAW F-star photometry
(before the neighbour's spot removal, the 1.0-d biweight detrending and the clipping), re-run that exact preparation and the
exact amplitude fit of secondary_eclipse.py, and compare the recovered undiluted depth with the injected one.

Injected: uniform-disc occultation of the transit geometry, undiluted depth D_INJ, diluted per sector by that sector's measured
transit scale s (secondary_317801367.json), at phases PH and with durations r x T14 (eccentric orbits change the duration);
the fit always uses the pipeline's fixed T14 template. Recovery = (a_inj - a_0) / D_INJ, with a_0 the same fit without injection.
CALIBRATION (v3.2 review, Mythos M-1): the scan reports a/s_tr, with s_tr the transit scale re-measured on the same
processed data, while the injection is diluted with the transit scale measured AFTER the spot removal (which takes ~9 %
of the transit itself). The raw recovery a/(s_tr D) therefore equals c_occ, whereas a real occultation is recovered at
c_occ / c_tr. c_tr is measured here with limb-darkened clones of the transit, injected into the raw photometry at the same
phases with the same dilution and measured with the transit template: recovery = raw recovery / c_tr(phase).
OCC_REUSE=1 reuses the occultation injections of an earlier run of this same script (deterministic) and only adds clones.
Writes results/occ_injection_317801367.json
"""
import json, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import batman
from wotan import flatten

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
src = open(os.path.join(HERE, "system_search.py"), encoding="utf-8").read()
g = {}
exec(src[:src.index("T, Fl, S = [], [], []")], g)          # imports, constants, rot_clean, tesscut_lc (identical code)
rot_clean, tesscut_lc = g["rot_clean"], g["tesscut_lc"]
SEC = json.load(open(f"{PROJ}/results/secondary_317801367.json"))
P, T0, k, b, aR, T14 = SEC["P"], SEC["T0_btjd"], SEC["k"], SEC["b"], SEC["aR"], SEC["T14_d"]
inc = np.degrees(np.arccos(b / aR))
SCALE = {int(s): v["transit_scale"] for s, v in SEC["sectors"].items()}
SIG = {int(s): v["occ_undiluted_sigma_ppm"] / 1e6 for s, v in SEC["sectors"].items()}

# ---------------------------------------------------------------- raw photometry, exactly as system_search.py
RAW = []
for s in (6, 33, 107, 108):
    z = np.load(f"{PROJ}/results/apA_317801367_s{s}.npz")
    t, f = z["t"], z["f"]; ok = np.isfinite(f) & np.isfinite(t)
    RAW.append((s, t[ok], f[ok] / np.nanmedian(f[ok])))
for s in (87, 98, 109, 110):
    t, f, nap = tesscut_lc(s); RAW.append((s, t, f))
print("raw sectors:", [(s, len(t)) for s, t, f in RAW], flush=True)


def bm(t, ld="quadratic", texp=2 / 1440):
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w = 0.0, P, k, aR, inc, 0.0, 90.0
    p.limb_dark, p.u = ld, ([0.22, 0.31] if ld == "quadratic" else [])
    return batman.TransitModel(p, t, supersample_factor=3, exp_time=texp).light_curve(p)


def occ_shape(t, phi, r=1.0, texp=2 / 1440):
    dt = t - T0 - phi * P; dt = dt - np.round(dt / P) * P
    return (1 - bm(dt / r, ld="uniform", texp=texp / r)) / k ** 2     # duration scaled by r, area-normalised (1 in totality)


def prep(inj=None):
    """inj = (phi, r, depth): returns detrended, clipped light curves per sector (system_search.py steps 1-2)."""
    out = {}
    for s, t, f in RAW:
        f = f.copy()
        if inj is not None:
            texp = np.median(np.diff(t))
            f = f * (1 - SCALE[s] * inj[2] * occ_shape(t, inj[0], inj[1], texp))
        f2, _, _ = rot_clean(t, f)
        fd = flatten(t, f2, method="biweight", window_length=1.0, return_trend=False)
        ok = np.isfinite(fd); t2, fd = t[ok], fd[ok]
        sd = 1.4826 * np.nanmedian(np.abs(fd - np.nanmedian(fd)))
        fd = np.where((fd > np.nanmedian(fd) + 3.5 * sd) | (fd < np.nanmedian(fd) - 8 * sd), np.nan, fd)
        ok = np.isfinite(fd); out[s] = (t2[ok], fd[ok])
    return out


def fit_amp(t, f, shape, centres, half):   # identical to secondary_eclipse.py
    blocks = []
    for c in centres:
        m = np.abs(t - c) < half
        if m.sum() < 20 or shape[m].max() < 0.5:
            continue
        blocks.append(m)
    if not blocks:
        return np.nan
    n = sum(m.sum() for m in blocks)
    A = np.zeros((n, 1 + 2 * len(blocks))); y = np.zeros(n); i = 0
    for j, m in enumerate(blocks):
        nn = m.sum(); tt = t[m] - t[m].mean()
        A[i:i + nn, 0] = -shape[m]; A[i:i + nn, 1 + 2 * j] = 1; A[i:i + nn, 2 + 2 * j] = tt; y[i:i + nn] = f[m]; i += nn
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef[0]


def measure(lcs, phi):
    """Combined undiluted depth at phase phi with the pipeline's fixed template; transit scale re-measured on the same data."""
    num = den = 0.0
    for s, (t, f) in lcs.items():
        texp = np.median(np.diff(t))
        tr_shape = (1 - bm(t - T0 - np.round((t - T0) / P) * P, texp=texp)) / k ** 2
        ep = np.unique(np.round((t - T0) / P))
        s_tr = fit_amp(t, f - 1, tr_shape, T0 + ep * P, 1.5 * T14 + T14 / 2) / k ** 2
        sh = occ_shape(t, phi, 1.0, texp)
        a = fit_amp(t, f - 1, sh, T0 + phi * P + np.unique(np.round((t - T0 - phi * P) / P)) * P, 1.5 * T14 + T14 / 2)
        if np.isfinite(a) and np.isfinite(s_tr) and s_tr > 0:
            w = 1 / SIG[s] ** 2; num += w * a / s_tr; den += w
    return num / den if den > 0 else np.nan


D_INJ = 1000e-6
PHASES = [0.5, 0.1825, 0.30, 0.70]
RS = [0.6, 1.0, 1.6]
OUTF = f"{PROJ}/results/occ_injection_317801367.json"


def clone_shape(t, phi, texp):
    dt = t - T0 - phi * P; dt = dt - np.round(dt / P) * P
    return (1 - bm(dt, texp=texp)) / k ** 2          # transit shape (quadratic limb darkening), 1 = depth k^2


def prep_clone(phi):
    out = {}
    for s, t, f in RAW:
        texp = np.median(np.diff(t))
        f = f * (1 - SCALE[s] * k ** 2 * clone_shape(t, phi, texp))
        f2, _, _ = rot_clean(t, f)
        fd = flatten(t, f2, method="biweight", window_length=1.0, return_trend=False)
        ok = np.isfinite(fd); t2, fd = t[ok], fd[ok]
        sd = 1.4826 * np.nanmedian(np.abs(fd - np.nanmedian(fd)))
        fd = np.where((fd > np.nanmedian(fd) + 3.5 * sd) | (fd < np.nanmedian(fd) - 8 * sd), np.nan, fd)
        ok = np.isfinite(fd); out[s] = (t2[ok], fd[ok])
    return out


def measure_clone(lcs, phi):
    """Clone amplitude in units of the re-measured transit scale (1 = recovered as well as the transit itself)."""
    num = den = 0.0
    for s, (t, f) in lcs.items():
        texp = np.median(np.diff(t))
        tr_shape = (1 - bm(t - T0 - np.round((t - T0) / P) * P, texp=texp)) / k ** 2
        ep = np.unique(np.round((t - T0) / P))
        s_tr = fit_amp(t, f - 1, tr_shape, T0 + ep * P, 1.5 * T14 + T14 / 2) / k ** 2
        sh = clone_shape(t, phi, texp)
        a = fit_amp(t, f - 1, sh, T0 + phi * P + np.unique(np.round((t - T0 - phi * P) / P)) * P, 1.5 * T14 + T14 / 2) / k ** 2
        if np.isfinite(a) and np.isfinite(s_tr) and s_tr > 0:
            w = 1 / SIG[s] ** 2; num += w * a / s_tr; den += w
    return num / den if den > 0 else np.nan


base = prep()
if os.environ.get("OCC_REUSE") == "1" and os.path.exists(OUTF):
    old = json.load(open(OUTF)); assert old["phases"] == PHASES and old["dur_ratios"] == RS
    a0 = {float(k_): v / 1e6 for k_, v in old["baseline_ppm"].items()}
    res = [dict(phase=x["phase"], dur_ratio=x["dur_ratio"], recovered_ppm=x["recovered_ppm"], recovery_raw=x.get("recovery_raw", x["recovery"])) for x in old["runs"]]
    a_chk = measure(base, 0.5)
    assert abs(a_chk - a0[0.5]) < 1e-9, (a_chk, a0[0.5])          # same data, same code: reuse is exact
    print("reusing occultation injections; baseline check at phase 0.5 exact:", round(a_chk * 1e6, 3), flush=True)
else:
    a0 = {ph: measure(base, ph) for ph in PHASES}
    print("no injection:", {ph: round(v * 1e6, 1) for ph, v in a0.items()}, flush=True)
    res = []
    for ph in PHASES:
        for r in RS:
            lcs = prep((ph, r, D_INJ))
            a = measure(lcs, ph)
            res.append(dict(phase=ph, dur_ratio=r, recovered_ppm=(a - a0[ph]) * 1e6, recovery_raw=(a - a0[ph]) / D_INJ))
            print(f"phase {ph:.4f} duration x{r:.1f}: recovered {1e6 * (a - a0[ph]):7.1f} ppm of 1000 -> {(a - a0[ph]) / D_INJ:.3f}", flush=True)
# transit-clone calibration at the same phases
CTR = {}
for ph in PHASES:
    c0 = measure_clone(base, ph); c1 = measure_clone(prep_clone(ph), ph)
    CTR[ph] = c1 - c0
    print(f"clone at phase {ph:.4f}: recovered {CTR[ph]:.3f} of the transit scale (baseline {c0:+.4f})", flush=True)
for x in res:
    x["c_tr"] = CTR[x["phase"]]; x["recovery"] = x["recovery_raw"] / CTR[x["phase"]]
    print(f"phase {x['phase']:.4f} duration x{x['dur_ratio']:.1f}: raw {x['recovery_raw']:.3f} / clone {x['c_tr']:.3f} = {x['recovery']:.3f}", flush=True)
summ = {f"r{r}": dict(mean=float(np.mean([x["recovery"] for x in res if x["dur_ratio"] == r])),
                      min=float(np.min([x["recovery"] for x in res if x["dur_ratio"] == r])),
                      max=float(np.max([x["recovery"] for x in res if x["dur_ratio"] == r]))) for r in RS}
summ_raw = {f"r{r}": dict(mean=float(np.mean([x["recovery_raw"] for x in res if x["dur_ratio"] == r]))) for r in RS}
print("summary (calibrated):", json.dumps(summ)); print("summary (uncalibrated):", json.dumps(summ_raw))
json.dump(dict(injected_ppm=D_INJ * 1e6, phases=PHASES, dur_ratios=RS, baseline_ppm={str(k_): v * 1e6 for k_, v in a0.items()}, runs=res,
               clone_recovery={str(k_): v for k_, v in CTR.items()}, clone_recovery_mean=float(np.mean(list(CTR.values()))),
               summary=summ, summary_uncalibrated=summ_raw), open(OUTF, "w"), indent=1)
