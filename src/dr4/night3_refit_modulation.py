"""EXPLORATORY (2026-12-04, third referee round; NOT pre-registered).

Does the transit fit of the first analysis stand when the red dwarf's modulation is part of the model?

The adopted fit (paper/data/fitF_317801367.json) was made on 2-min light curves that had been flattened with the transits
masked and that still contain the red dwarf's 0.45-d modulation (night3_excess_null.py). Both referees of the third round
asked for a fit in which the modulation is modelled. Here the same eight transits are fitted in the raw aperture sums of the
same pixels (no flattening), with the radius ratio k, the impact parameter b and a/R* free and shared by all transits, one
mid-time per transit, and one baseline per transit, for the two treatments of the modulation of night2_tdv_uniform.py:
  "harm"  quadratic baseline plus two harmonics of the spot period, fitted with each transit;
  "pre"   phase-binned spot model subtracted from the whole sector first, then a quadratic baseline.
The share of the F star's light in each aperture (fracA) and the limb darkening are those of the adopted fit.
Errors and biases come from copies of the adopted transit injected into the raw flux at random other orbital phases
(one train = one copy per orbit in each sector, about eight copies, like the real set) and fitted in the same way:
the scatter between trains is the error of one set of eight transits, and the mean offset from the injected values is the
bias of the method. A jackknife over the eight real transits is stored for comparison.
"python night3_refit_modulation.py summary" only rebuilds the summary block from the stored fits: the departures of k, the
duration and a/R* from the adopted fit, and the further uncertainty of the radius ratio that the paper adopts - the largest
departure of k among these refits and the fixed-shape depth check (night3_depth_check.py), combined in quadrature with the
precision to which Gaia's point at mid-transit tests the dilution.
Output: results/dr4_night3_refit_modulation.json
"""
import json, os, sys
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N
import night2_tdv_uniform as U
PROJ = N.PROJ
FIT = json.load(open(f"{PROJ}/paper/data/fitF_317801367.json")); K0, B0, A0 = FIT["k"][1], FIT["b"][1], FIT["aR"][1]
SEC = (6, 33, 107, 108)
FRAC = {s: float(np.load(f"{PROJ}/results/apA_317801367_s{s}.npz")["fracA"]) for s in SEC}
LO = np.array([0.06, 0.0, 10.0]); HI = np.array([0.17, 1.05, 32.0])


def fit_set(tr, mode, start=None):
    """k, b, a/R* shared; mid-time per transit; baseline per transit solved linearly"""
    n = len(tr); cols = [np.column_stack(U.base_cols(d["t"] - d["tc0"], d["prot"], mode)) for d in tr]

    def resid(p):
        out = []
        for j, d in enumerate(tr):
            g = FRAC[d["sector"]] * N.shape(d["t"], d["tc0"] + p[3 + j], p[1], p[2], d["cad"], k=p[0]); y = d["f"] - g
            c, *_ = np.linalg.lstsq(cols[j], y, rcond=None); out.append((y - cols[j] @ c) / d["sigma"])
        return np.concatenate(out)
    lo = np.r_[LO, np.full(n, -0.03)]; hi = np.r_[HI, np.full(n, 0.03)]; best = None
    starts = [start] if start is not None else [np.r_[K0, B0, A0], np.r_[K0, 0.55, 21.5], np.r_[K0, 0.85, 16.5]]
    for s0 in starts:
        p0 = np.clip(np.r_[s0[:3], [d["dtc"] for d in tr]], lo + 1e-6, hi - 1e-6)
        sol = least_squares(resid, p0, bounds=(lo, hi), x_scale=np.r_[0.005, 0.05, 1.0, np.full(n, 2e-3)], diff_step=1e-4)
        if best is None or sol.cost < best.cost:
            best = sol
    k, b, aR = best.x[:3]; J = best.jac; cov = np.linalg.pinv(J.T @ J); ndof = len(best.fun) - len(best.x) - n * cols[0].shape[1]
    return dict(k=float(k), b=float(b), aR=float(aR), T14_h=float(N.t14_of(b, aR, k=k)), depth=float(k * k), formal=[float(np.sqrt(cov[i, i])) for i in range(3)], chi2=float(2 * best.cost), dof=int(ndof), n=int(n),
                at_bound=bool(np.any(np.abs(best.x[:3] - LO) < 1e-4) or np.any(np.abs(best.x[:3] - HI) < 1e-4)), dtc_min=[float(x * 1440) for x in best.x[3:]])


def prep(data, tcs, prots, mode):
    return U.singles(U.windows(U.reduce_(data, mode), tcs, prots), mode)


def train(args):
    phase, mode, prots = args
    raw = U.load_raw(); inj, tcs = {}, []
    for s in SEC:
        t, f, cad = raw[s]; mult = np.ones_like(f); e0 = np.ceil((t.min() - U.T0_BTJD) / N.P_B - phase)
        for n in range(int(e0), int(e0) + 4):
            tc = U.T0_BTJD + (n + phase) * N.P_B
            if not (t.min() + 0.6 < tc < t.max() - 0.6):
                continue
            w = np.abs(t - tc) < 0.3; mult[w] *= 1.0 + FRAC[s] * N.shape(t[w], tc, B0, A0, cad, k=K0); tcs.append((s, tc, f"fake{n}"))
        inj[s] = (t, f * mult, cad)
    tr = prep(inj, tcs, prots, mode)
    if len(tr) < 6:
        return None
    r = fit_set(tr, mode); r.update(phase=float(phase), mode=mode)
    return r


def summary():
    out = json.load(open(f"{PROJ}/results/dr4_night3_refit_modulation.json")); dk = json.load(open(f"{PROJ}/results/dr4_night3_depth_check.json")); ad = out["adopted"]; S = {}
    for mode in ("harm", "pre"):
        c = out["modes"][mode]["calibration"]
        S[mode] = dict(k=c["k"]["real_minus_bias"], k_sd=c["k"]["sd"], k_ratio=c["k"]["real_minus_bias"] / ad["k"], T14_h=c["T14_h"]["real_minus_bias"], T14_sd=c["T14_h"]["sd"],
                       dT14_min=60 * (c["T14_h"]["real_minus_bias"] - c["T14_h"]["injected"]), aR=c["aR"]["real_minus_bias"], aR_sd=c["aR"]["sd"], b=c["b"]["real_minus_bias"], b_sd=c["b"]["sd"],
                       z_k=c["k"]["z_real_vs_adopted"], z_T14=c["T14_h"]["z_real_vs_adopted"], z_aR=c["aR"]["z_real_vs_adopted"], z_b=c["b"]["z_real_vs_adopted"],
                       bias_k_fraction=c["k"]["bias"] / c["k"]["injected"], bias_T14_min=60 * c["T14_h"]["bias"], k_raw=c["k"]["real"], T14_raw_h=c["T14_h"]["real"])
    dep = [abs(S[m]["k_ratio"] - 1) for m in S] + [abs(np.sqrt(dk["modes"][m]["corrected"]) - 1) for m in ("harm", "pre")]
    S["k_departures"] = dict(refit_harm=dep[0], refit_pre=dep[1], depth_check_harm=dep[2], depth_check_pre=dep[3])
    S["k_systematic_fraction"] = float(max(dep)); S["k_uncertainty_dilution"] = dk["summary"]["k_uncertainty_dilution"]
    S["k_uncertainty_total"] = float(np.hypot(S["k_systematic_fraction"], S["k_uncertainty_dilution"]))
    out["summary"] = S; json.dump(out, open(f"{PROJ}/results/dr4_night3_refit_modulation.json", "w"), indent=1)
    print(f"refits against the adopted fit: k x{S['harm']['k_ratio']:.3f} and x{S['pre']['k_ratio']:.3f}; duration {S['harm']['dT14_min']:+.1f} and {S['pre']['dT14_min']:+.1f} min; a/R* {S['harm']['aR']:.1f} and {S['pre']['aR']:.1f}")
    print(f"departures of k: {', '.join(f'{k_} {100 * v:.1f} %' for k_, v in S['k_departures'].items())}; adopted systematic {100 * S['k_systematic_fraction']:.1f} %; dilution tested to {100 * S['k_uncertainty_dilution']:.1f} %; together {100 * S['k_uncertainty_total']:.1f} %")


def main():
    from multiprocessing import Pool
    raw = U.load_raw(); data = {s: raw[s] for s in SEC}; prots = {s: U.spot_period(data[s][0], data[s][1]) for s in SEC}
    tcs = [x for x in U.real_tcs(raw) if x[0] in SEC]
    out = dict(adopted=dict(k=K0, b=B0, aR=A0, T14_h=FIT["T14_h"][1], k_err=[K0 - FIT["k"][0], FIT["k"][2] - K0], b_err=[B0 - FIT["b"][0], FIT["b"][2] - B0], aR_err=[A0 - FIT["aR"][0], FIT["aR"][2] - A0],
                            T14_err=[FIT["T14_h"][1] - FIT["T14_h"][0], FIT["T14_h"][2] - FIT["T14_h"][1]], T14_of_medians=float(N.t14_of(B0, A0, k=K0))), fracA=FRAC, modes={})
    rng = np.random.default_rng(41); phases = np.sort(np.r_[rng.uniform(0.07, 0.43, 24), rng.uniform(0.57, 0.93, 24)])
    with Pool(6) as pool:
        for mode in ("harm", "pre"):
            tr = prep(data, tcs, prots, mode); real = fit_set(tr, mode)
            jk = [fit_set([d for i, d in enumerate(tr) if i != j], mode, start=np.r_[real["k"], real["b"], real["aR"]]) for j in range(len(tr))]
            jke = {q: float(np.sqrt((len(jk) - 1) / len(jk) * np.sum((np.array([x[q] for x in jk]) - np.mean([x[q] for x in jk])) ** 2))) for q in ("k", "b", "aR", "T14_h", "depth")}
            res = [r for r in pool.map(train, [(ph, mode, prots) for ph in phases]) if r is not None]
            good = [r for r in res if not r["at_bound"]]
            inj = dict(k=K0, b=B0, aR=A0, T14_h=float(N.t14_of(B0, A0, k=K0)), depth=K0 * K0)
            cal = {}
            for q in ("k", "b", "aR", "T14_h", "depth"):
                v = np.array([r[q] for r in good]); cal[q] = dict(injected=inj[q], mean=float(v.mean()), median=float(np.median(v)), sd=float(v.std(ddof=1)), bias=float(v.mean() - inj[q]),
                                                                  robust_sd=float(1.4826 * np.median(np.abs(v - np.median(v)))), real=real[q], real_minus_bias=float(real[q] - (v.mean() - inj[q])),
                                                                  z_real_vs_adopted=float((real[q] - (v.mean() - inj[q]) - inj[q]) / v.std(ddof=1)))
            out["modes"][mode] = dict(real=real, jackknife_err=jke, n_trains=len(res), n_trains_used=len(good), n_at_bound=len(res) - len(good), calibration=cal, trains=res)
            c = cal
            print(f"[{mode}] real: k {real['k']:.4f}, b {real['b']:.3f}, a/R* {real['aR']:.2f}, T14 {real['T14_h']:.3f} h (formal {real['formal'][0]:.4f}, {real['formal'][1]:.3f}, {real['formal'][2]:.2f}; jackknife k {jke['k']:.4f}, b {jke['b']:.3f}, a/R* {jke['aR']:.2f}, T14 {jke['T14_h']:.3f} h); chi2 {real['chi2']:.0f}/{real['dof']}", flush=True)
            print(f"[{mode}] {len(good)} trains of copies (of {len(res)}; {len(res) - len(good)} at a bound): recovered k {c['k']['mean']:.4f} +- {c['k']['sd']:.4f} (injected {K0:.4f}), b {c['b']['mean']:.3f} +- {c['b']['sd']:.3f} ({B0:.3f}), "
                  f"a/R* {c['aR']['mean']:.2f} +- {c['aR']['sd']:.2f} ({A0:.2f}), T14 {c['T14_h']['mean']:.3f} +- {c['T14_h']['sd']:.3f} h ({inj['T14_h']:.3f})", flush=True)
            print(f"[{mode}] bias removed: k {c['k']['real_minus_bias']:.4f} +- {c['k']['sd']:.4f}, b {c['b']['real_minus_bias']:.3f} +- {c['b']['sd']:.3f}, a/R* {c['aR']['real_minus_bias']:.2f} +- {c['aR']['sd']:.2f}, "
                  f"T14 {c['T14_h']['real_minus_bias']:.3f} +- {c['T14_h']['sd']:.3f} h; against the adopted fit: " + ", ".join(f"{q} {c[q]['z_real_vs_adopted']:+.2f} sd" for q in ("k", "b", "aR", "T14_h")), flush=True)
            json.dump(out, open(f"{PROJ}/results/dr4_night3_refit_modulation.json", "w"), indent=1)
    print("written"); summary()


if __name__ == "__main__":
    summary() if len(sys.argv) > 1 and sys.argv[1] == "summary" else main()
