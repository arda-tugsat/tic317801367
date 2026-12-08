"""EXPLORATORY (2026-12-04, second referee round; NOT pre-registered).

How well is the transit depth known? The adopted depth comes from 2-min light curves that were flattened with the transits
masked. (The first version of this text said that the neighbour's spot signal had been divided out of them. It had not: the
template filter did not act on these light curves; see night3_excess_null.py. Third referee round.) Here the depth is measured again in the raw aperture
sums of the same pixels (night2_tdv_uniform.py), with the adopted transit shape and only the depth, the mid-time and the
baseline free, for the two treatments of the spot signal:
  "harm"  nothing subtracted; quadratic baseline plus two harmonics of the spot period fitted with each transit;
  "pre"   phase-binned spot model subtracted from the whole sector first, then a quadratic baseline.
Each treatment is calibrated with copies of the adopted transit injected into the raw flux at 32 other orbital phases and
measured in the same way: the recovery factor says how much of a transit the treatment keeps. The corrected depth is the
measured depth divided by the recovery factor, in units of the adopted depth (the share of the F star's light in each
aperture, fracA, is that of the adopted fit, so it cancels). The check therefore tests the treatment of the neighbour's
signal and nothing else; the dilution is tested by Gaia's measurement at mid-transit, which holds no light of the neighbour.
Third referee round: the corrected depth of each sector, the error from the scatter of the real transits beside the error from
the copies, and the precision of the Gaia check are stored as well.
Output: results/dr4_night3_depth_check.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N
import night2_tdv_uniform as U
FIT = json.load(open(f"{N.PROJ}/paper/data/fitF_317801367.json")); B0, AR = FIT["b"][1], FIT["aR"][1]
SEC = (6, 33, 107, 108)
raw = U.load_raw(); data = {s: raw[s] for s in SEC}; prots = {s: U.spot_period(data[s][0], data[s][1]) for s in SEC}
fracA = {s: float(np.load(f"{N.PROJ}/results/apA_317801367_s{s}.npz")["fracA"]) for s in SEC}

def depths(dat, tcs, mode):
    out = []
    for d in U.windows(U.reduce_(dat, mode), tcs, prots):
        c2, dtc, c, r = U.fit_single(d, B0, AR, mode); out.append((d["sector"], float(c[-1]), d["tag"]))
    return out

out = dict(shape=dict(b=B0, aR=AR), fracA=fracA, modes={})
real_tcs = [x for x in U.real_tcs(raw) if x[0] in SEC]
for mode in ("harm", "pre"):
    real = depths(data, real_tcs, mode)
    rec = []
    for ph in U.PHASES:
        inj, tcs = {}, []
        for s, (t, f, cad) in data.items():
            mult = np.ones_like(f); e0 = np.ceil((t.min() - U.T0_BTJD) / N.P_B - ph)
            for n in range(int(e0), int(e0) + 4):
                tc = U.T0_BTJD + (n + ph) * N.P_B
                if not (t.min() + 0.6 < tc < t.max() - 0.6):
                    continue
                w = np.abs(t - tc) < 0.3; mult[w] *= 1.0 + fracA[s] * N.shape(t[w], tc, B0, AR, cad); tcs.append((s, tc, f"fake{n}"))
            inj[s] = (t, f * mult, cad)
        base = {(s_, tag): d_ for s_, d_, tag in depths(data, tcs, mode)}             # the same windows without the injection
        for s_, d_, tag in depths(inj, tcs, mode):
            rec.append((s_, float(ph), (d_ - base[(s_, tag)]) / fracA[s_], d_ / fracA[s_]))
    rec = np.array(rec); R_all = rec[:, 2]; raw_meas = rec[:, 3]
    by = {}
    for s in SEC:
        rr = [d_ / fracA[s] for s_, d_, _ in real if s_ == s]; q = rec[:, 0] == s
        by[str(s)] = dict(real_over_adopted=[float(x) for x in rr], recovery_mean=float(R_all[q].mean()), n_fake=int(q.sum()), fake_measured_sd=float(raw_meas[q].std(ddof=1)), corrected=float(np.mean(rr) / R_all[q].mean()))
    rr_all = np.array([d_ / fracA[s_] for s_, d_, _ in real]); Rm = float(R_all.mean()); Rsem = float(R_all.std(ddof=1) / np.sqrt(len(R_all)))
    sd1 = float(raw_meas.std(ddof=1))                                              # scatter of one measured depth, from the copies (noise plus what the treatment leaves)
    mean_real = float(rr_all.mean()); sem_real = sd1 / np.sqrt(len(rr_all)); corr = mean_real / Rm
    out["modes"][mode] = dict(by_sector=by, n_real=int(len(rr_all)), real_over_adopted_mean=mean_real, real_scatter_between_transits=float(rr_all.std(ddof=1)), sd_one_transit_from_copies=sd1, sem_real=float(sem_real),
                              recovery=Rm, recovery_sem=Rsem, n_copies=int(len(R_all)), corrected=float(corr), corrected_err=float(corr * np.hypot(sem_real / mean_real, Rsem / Rm)),
                              corrected_err_from_real_scatter=float(corr * np.hypot(rr_all.std(ddof=1) / np.sqrt(len(rr_all)) / mean_real, Rsem / Rm)))
    m_ = out["modes"][mode]
    print(f"{mode:5s}: depth of the {m_['n_real']} real transits {mean_real:.3f} +- {sem_real:.3f} of the adopted depth (scatter between transits {m_['real_scatter_between_transits']:.2f}; one copy scatters by {sd1:.2f}); "
          f"copies recovered at {Rm:.3f} +- {Rsem:.3f} ({len(R_all)} copies); corrected {m_['corrected']:.3f} +- {m_['corrected_err']:.3f}")
    print("       by sector (real / recovery):", {s: ([round(x, 2) for x in v["real_over_adopted"]], round(v["recovery_mean"], 2)) for s, v in by.items()})
a, b = out["modes"]["harm"], out["modes"]["pre"]; w = np.array([1 / a["corrected_err"] ** 2, 1 / b["corrected_err"] ** 2]); v = np.array([a["corrected"], b["corrected"]])
out["summary"] = dict(corrected_harm=a["corrected"], corrected_pre=b["corrected"], mean=float(v.mean()), half_difference=float(abs(v[0] - v[1]) / 2),
                      depth_uncertainty_fraction=float(max(abs(v - 1.0).max(), abs(v[0] - v[1]) / 2)), note="the two treatments use the same photometry, so their errors are not independent and are not combined")
out["summary"]["k_uncertainty_fraction"] = out["summary"]["depth_uncertainty_fraction"] / 2
_sec = [m_["by_sector"][str(s)]["corrected"] for m_ in (a, b) for s in SEC]; out["summary"]["sector_corrected_min"], out["summary"]["sector_corrected_max"] = float(min(_sec)), float(max(_sec))
# the dilution: Gaia's point at mid-transit against its forecast (frozen report)
_D = json.load(open(f"{N.LIVE}/report_run2_controls/report.json"))["D"]["G"]; _g = _D["in_transit"][0]["dmag_mmag"] / _D["expected_flat_mmag"]; _ge = _D["oot_robust_sd_mmag"] / _D["expected_flat_mmag"]
out["summary"].update(gaia_depth_ratio=float(_g), gaia_depth_ratio_err=float(_ge), k_uncertainty_dilution=float(_ge / 2), k_uncertainty_total=float(np.hypot(out["summary"]["k_uncertainty_fraction"], _ge / 2)))
print(f"single sectors: {min(_sec):.2f} to {max(_sec):.2f} of the adopted depth; Gaia at mid-transit {_g:.2f} +- {_ge:.2f} of its forecast -> the dilution is tested to {100 * _ge / 2:.1f} % in k; both together {100 * out['summary']['k_uncertainty_total']:.1f} % in k")
print(f"corrected depths: {v[0]:.3f} and {v[1]:.3f} of the adopted one; largest departure from 1 or half their difference: {100 * out['summary']['depth_uncertainty_fraction']:.1f} % in depth, {100 * out['summary']['k_uncertainty_fraction']:.1f} % in the radius ratio")
json.dump(out, open(f"{N.PROJ}/results/dr4_night3_depth_check.json", "w"), indent=1)
