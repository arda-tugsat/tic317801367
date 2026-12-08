"""EXPLORATORY (2026-12-04, after the third referee round; NOT pre-registered).

The search for a secondary eclipse (src/secondary_eclipse.py, first analysis) and its injection test (src/occ_injection.py) start,
for the four 2-min sectors, from results/apA_317801367_s*.npz. Those light curves were already flattened by src/two_aperture.py
(0.75-d Savitzky-Golay filter, only the TRANSIT masked). A real occultation at another phase went through that filter; the
injected occultations of occ_injection.py did not, because they were added afterwards. This script measures what the filter
removes: the occultation is injected into the raw aperture sums (live/night2_raw_lcs.npz, which reproduce the stored light curves
exactly, see night3_excess_null.py), the stored reduction is repeated, and the result goes through the identical preparation and
amplitude fit of occ_injection.py. "late" = injection after the first flattening (what the first analysis did).
The 200-s sectors were never pre-flattened, so their calibration stands.
Output: results/dr4_night3_occ_flatten.json
"""
import json, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import batman
from wotan import flatten
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import night2_precession as N
import night2_tdv_uniform as U
PROJ = N.PROJ
src = open(f"{PROJ}/src/system_search.py", encoding="utf-8").read(); g = {}
exec(src[:src.index("T, Fl, S = [], [], []")], g); rot_clean = g["rot_clean"]
import lightkurve as lk
import search
SEC = json.load(open(f"{PROJ}/results/secondary_317801367.json")); OCC = json.load(open(f"{PROJ}/results/occ_injection_317801367.json"))
P, T0, k, b, aR, T14 = SEC["P"], SEC["T0_btjd"], SEC["k"], SEC["b"], SEC["aR"], SEC["T14_d"]; inc = np.degrees(np.arccos(b / aR))
SCALE = {int(s): v["transit_scale"] for s, v in SEC["sectors"].items()}; SIG = {int(s): v["occ_undiluted_sigma_ppm"] / 1e6 for s, v in SEC["sectors"].items()}
P_OLD, T0_OLD, D_OLD = 11.624551, 1475.80409, 0.149          # arguments of the run that wrote results/apA_*.npz (REPORT.md)
SEC2 = (6, 33, 107, 108); D_INJ = 1000e-6; PHASES = [0.5, 0.1825, 0.30, 0.70]; RS = [0.6, 1.0, 1.6]; OUT_TAG = ""
# fourth referee round (the recovery depends on the depth): "python night3_occ_flatten.py depth 250" repeats the test for an occultation
# as long as the transit with another injected depth (ppm) and writes dr4_night3_occ_flatten_depth250.json. The stored recovery of the
# first analysis exists for 1000 ppm only, so that "recovery_corrected" of such a file uses the 1000-ppm value for the 200-s sectors.
if len(sys.argv) > 2 and sys.argv[1] == "depth":
    D_INJ = float(sys.argv[2]) * 1e-6; RS = [1.0]; OUT_TAG = f"_depth{int(float(sys.argv[2]))}"
fold = lambda t, t0, per: ((t - t0 + 0.5 * per) % per) - 0.5 * per


def bm(t, ld="quadratic", texp=2 / 1440):
    p = batman.TransitParams(); p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w = 0.0, P, k, aR, inc, 0.0, 90.0
    p.limb_dark, p.u = ld, ([0.22, 0.31] if ld == "quadratic" else [])
    return batman.TransitModel(p, t, supersample_factor=3, exp_time=texp).light_curve(p)


def occ_shape(t, phi, r=1.0, texp=2 / 1440):          # occ_injection.py
    dt = t - T0 - phi * P; dt = dt - np.round(dt / P) * P
    return (1 - bm(dt / r, ld="uniform", texp=texp / r)) / k ** 2


def first_flatten(t, f):                               # src/two_aperture.py lines 92-94 with the recorded arguments
    fr, info = search.remove_rotation(t, f)
    return lk.LightCurve(time=t, flux=fr).flatten(window_length=int(round(0.75 / (2 / 1440))) | 1, mask=np.abs(fold(t, T0_OLD, P_OLD)) < D_OLD).flux.value, info


def prep_one(t, f):                                    # occ_injection.py prep(), one sector
    f2, _, _ = rot_clean(t, f); fd = flatten(t, f2, method="biweight", window_length=1.0, return_trend=False)
    ok = np.isfinite(fd); t2, fd = t[ok], fd[ok]; sd = 1.4826 * np.nanmedian(np.abs(fd - np.nanmedian(fd)))
    fd = np.where((fd > np.nanmedian(fd) + 3.5 * sd) | (fd < np.nanmedian(fd) - 8 * sd), np.nan, fd); ok = np.isfinite(fd)
    return t2[ok], fd[ok]


def fit_amp(t, f, shape, centres, half):               # identical to secondary_eclipse.py
    blocks = []
    for c in centres:
        m = np.abs(t - c) < half
        if m.sum() < 20 or shape[m].max() < 0.5:
            continue
        blocks.append(m)
    if not blocks:
        return np.nan
    n = sum(m.sum() for m in blocks); A = np.zeros((n, 1 + 2 * len(blocks))); y = np.zeros(n); i = 0
    for j, m in enumerate(blocks):
        nn = m.sum(); tt = t[m] - t[m].mean()
        A[i:i + nn, 0] = -shape[m]; A[i:i + nn, 1 + 2 * j] = 1; A[i:i + nn, 2 + 2 * j] = tt; y[i:i + nn] = f[m]; i += nn
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef[0]


def amp(t, f, phi, r):
    texp = np.median(np.diff(t)); sh = occ_shape(t, phi, 1.0, texp)          # the fit always uses the template of the transit duration
    return fit_amp(t, f - 1, sh, T0 + phi * P + np.unique(np.round((t - T0 - phi * P) / P)) * P, 1.5 * T14 + T14 / 2)


def main():
    raw = U.load_raw(); out = dict(injected_ppm=D_INJ * 1e6, phases=PHASES, dur_ratios=RS, sectors={}, note=__doc__.split("Output:")[0].strip())
    rows = []
    for s in SEC2:
        t, f, cad = raw[s]; z = np.load(f"{PROJ}/results/apA_317801367_s{s}.npz")
        fl0, info = first_flatten(t, f); ok = np.isfinite(fl0) & np.isfinite(z["f"]); assert np.abs((fl0 - z["f"])[ok]).max() < 1e-8, s          # the stored light curve is reproduced
        norm = lambda x: x[np.isfinite(x)] / np.nanmedian(x[np.isfinite(x)])
        tb, fb = prep_one(t[np.isfinite(fl0)], norm(fl0)); per = {}
        for ph in PHASES:
            a0 = amp(tb, fb, ph, 1.0)
            for r in RS:
                texp = np.median(np.diff(t)); inj = 1 - SCALE[s] * D_INJ * occ_shape(t, ph, r, texp)
                fl_e, _ = first_flatten(t, f * inj); te, fe = prep_one(t[np.isfinite(fl_e)], norm(fl_e)); a_early = amp(te, fe, ph, r)          # injected into the raw sums
                q = np.isfinite(fl0); tl, fl_l = prep_one(t[q], norm(fl0)[...] * inj[q]); a_late = amp(tl, fl_l, ph, r)                          # injected after the first flattening
                e_, l_ = (a_early - a0) / (SCALE[s] * D_INJ), (a_late - a0) / (SCALE[s] * D_INJ)
                per[f"{ph}|{r}"] = dict(early=float(e_), late=float(l_), ratio=float(e_ / l_)); rows.append((s, ph, r, e_, l_))
                print(f"S{s} phase {ph:.4f} duration x{r}: recovered {e_:.3f} if injected into the raw sums, {l_:.3f} if injected after the first flattening; ratio {e_ / l_:.3f}", flush=True)
        out["sectors"][str(s)] = dict(filter_actions=len(info), runs=per)
    # combined over all eight sectors with the weights of the scan; the 200-s sectors keep their calibration (ratio 1)
    w2 = sum(1 / SIG[s] ** 2 for s in SEC2); w_all = sum(1 / v ** 2 for v in SIG.values()); out["weight_of_2min_sectors"] = float(w2 / w_all); summ = {}
    for r in RS:
        rat = {}
        for ph in PHASES:
            num = sum((1 / SIG[s] ** 2) * out["sectors"][str(s)]["runs"][f"{ph}|{r}"]["ratio"] for s in SEC2)
            rat[str(ph)] = dict(two_min=float(num / w2), all_sectors=float((num + (w_all - w2)) / w_all))
        cal = OCC["summary"][f"r{r}"]["mean"]; m2 = float(np.mean([v["two_min"] for v in rat.values()])); ma = float(np.mean([v["all_sectors"] for v in rat.values()]))
        summ[f"r{r}"] = dict(by_phase=rat, ratio_two_min_mean=m2, ratio_all_mean=ma, ratio_all_min=float(min(v["all_sectors"] for v in rat.values())), ratio_all_max=float(max(v["all_sectors"] for v in rat.values())),
                             recovery_first_analysis=cal, recovery_corrected=float(cal * ma), recovery_corrected_phase_0p5=float(OCC["summary"][f"r{r}"]["mean"] * rat["0.5"]["all_sectors"]))
        print(f"duration x{r}: the first flattening keeps {m2:.3f} of an occultation in the 2-min sectors (which carry {100 * w2 / w_all:.0f} % of the weight), {ma:.3f} over all eight; recovery {cal:.3f} -> {cal * ma:.3f}")
    out["summary"] = summ
    # per-sector recovery of the injection into the raw sums itself (not the ratio), averaged with the weights of the scan
    out["two_min_recovery_raw_by_phase"] = {f"r{r}": {str(ph): float(sum((1 / SIG[s] ** 2) * out["sectors"][str(s)]["runs"][f"{ph}|{r}"]["early"] for s in SEC2) / w2) for ph in PHASES} for r in RS}
    out["two_min_recovery_late_by_phase"] = {f"r{r}": {str(ph): float(sum((1 / SIG[s] ** 2) * out["sectors"][str(s)]["runs"][f"{ph}|{r}"]["late"] for s in SEC2) / w2) for ph in PHASES} for r in RS}
    json.dump(out, open(f"{PROJ}/results/dr4_night3_occ_flatten{OUT_TAG}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
