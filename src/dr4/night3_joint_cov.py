"""EXPLORATORY (2026-12-04, second referee round; NOT pre-registered).

The covariance of the joint duration fit, which night2_tdv_uniform.py computed but did not store, and the fit with a constant
geometry (no drift) of the same reduction. Needed because
  - night3_cycle.py drew today's impact parameter and a/R* from typed numbers, N(0.757, 0.03) and N(18.85, 0.6), which are
    narrower than the measurements (second science referee, finding on Section 8.6);
  - night3_gaia_transit.py compared the drift with "no change" at the geometry of the DRIFT fit, not at that of a fit
    without drift (same referee).
The joint model is the one of night2_tdv_uniform.py (its functions are imported; only the least-squares wrapper is repeated
here so that the covariance can be returned). The fit must reproduce the stored a/R*, b0 and db/dt; the script stops if not.

The formal errors of such a fit are too small, because the noise is correlated. The artificial transit trains measure by how
much for db/dt (scatter of the trains / formal error). The same factor is applied to the whole covariance matrix. That the
factor is the same for a/R* and b0 is an ASSUMPTION; the trains were not stored with those two parameters.
Output: results/dr4_night3_joint_cov.json
"""
import json, os, sys, time
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_tdv_uniform as U
N = U.N; PROJ = U.PROJ


def joint_cov(tr, mode, starts=(0.0, -0.012)):
    groups = sorted({d["sector"] for d in tr}); t_ref = float(np.mean([d["year"] for d in tr]))

    def resid(p):
        aR, b0, bdot = p[0], p[1], p[2]; dtc = p[3:]; rs = []
        for gsec in groups:
            mem = [(j, d) for j, d in enumerate(tr) if d["sector"] == gsec]
            blocks, G, Y, S = [], [], [], []
            for j, d in mem:
                x = d["t"] - d["tc0"]; bj = min(max(b0 + bdot * (d["year"] - t_ref), 0.0), 1.2)
                G.append(N.shape(d["t"], d["tc0"] + dtc[j], bj, aR, d["cad"])); blocks.append(np.column_stack(U.base_cols(x, d["prot"], mode)))
                Y.append(d["f"]); S.append(np.full(len(x), d["sigma"]))
            ntot = sum(len(y) for y in Y); nb = blocks[0].shape[1]
            B = np.zeros((ntot, nb * len(mem))); pos = 0
            for k, bl in enumerate(blocks):
                B[pos:pos + len(bl), nb * k:nb * (k + 1)] = bl; pos += len(bl)
            Gc, Yc, Sc = np.concatenate(G), np.concatenate(Y), np.concatenate(S)
            A = np.column_stack([B, Gc]) / Sc[:, None]; c, *_ = np.linalg.lstsq(A, Yc / Sc, rcond=None)
            rs.append(Yc / Sc - A @ c)
        return np.concatenate(rs)

    n = len(tr); lo = np.r_[14.0, 0.0, -0.08, np.full(n, -0.03)]; hi = np.r_[26.0, 1.08, 0.08, np.full(n, 0.03)]
    best = None
    for b_start in starts:
        p0 = np.r_[U.AR0, 0.77, b_start, np.clip([d["dtc"] for d in tr], -0.029, 0.029)]
        sol = least_squares(resid, np.clip(p0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), x_scale=np.r_[1.0, 0.05, 0.005, np.full(n, 2e-3)], diff_step=1e-4)
        if best is None or sol.cost < best.cost:
            best = sol
    cov = np.linalg.pinv(best.jac.T @ best.jac)

    def resid0(q):
        return resid(np.r_[q[0], q[1], 0.0, q[2:]])
    s0 = least_squares(resid0, np.r_[best.x[0], best.x[1], best.x[3:]], bounds=(np.r_[lo[:2], lo[3:]], np.r_[hi[:2], hi[3:]]), x_scale=np.r_[1.0, 0.05, np.full(n, 2e-3)], diff_step=1e-4)
    cov0 = np.linalg.pinv(s0.jac.T @ s0.jac)
    return dict(t_ref=t_ref, drift=dict(aR=float(best.x[0]), b0=float(best.x[1]), bdot=float(best.x[2]), cov_formal=cov[:3, :3].tolist(), chi2=float(2 * best.cost)),
                constant=dict(aR=float(s0.x[0]), b0=float(s0.x[1]), cov_formal=cov0[:2, :2].tolist(), chi2=float(2 * s0.cost)), dchi2_zero=float(2 * s0.cost - 2 * best.cost))


def main():
    t0 = time.time(); data = U.load_raw(); prots = {s: U.spot_period(t, f) for s, (t, f, cad) in data.items()}
    old = json.load(open(f"{PROJ}/results/dr4_night2_tdv_uniform.json"))["modes"]; out = dict(modes={}, k=float(N.K_RR))
    for mode in ("harm", "pre"):
        tr = U.singles(U.windows(U.reduce_(data, mode), U.real_tcs(data), prots), mode)
        r = joint_cov(tr, mode); o = old[mode]["real"]; d = r["drift"]
        assert abs(d["aR"] - o["aR"]) < 0.02 and abs(d["b0"] - o["b0"]) < 0.002 and abs(d["bdot"] - o["bdot"]) < 2e-4 and abs(r["dchi2_zero"] - o["dchi2_zero"]) < 0.2, (d, o)
        C = np.array(d["cov_formal"]); sd = np.sqrt(np.diag(C)); assert abs(sd[2] - o["bdot_formal"]) < 2e-4, (sd, o["bdot_formal"])
        infl = float(old[mode]["bdot_calibrated"][1] / sd[2])                      # scatter of the artificial trains / formal error
        r["inflation"] = infl; r["bdot_calibrated"] = old[mode]["bdot_calibrated"]
        r["drift"]["sd_formal"] = sd.tolist(); r["drift"]["sd_inflated"] = (sd * infl).tolist(); r["drift"]["corr"] = (C / np.outer(sd, sd)).tolist()
        C0 = np.array(r["constant"]["cov_formal"]); sd0 = np.sqrt(np.diag(C0))
        r["constant"]["sd_formal"] = sd0.tolist(); r["constant"]["sd_inflated"] = (sd0 * infl).tolist(); r["constant"]["corr_aR_b0"] = float(C0[0, 1] / sd0[0] / sd0[1])
        T = lambda b, a: float(N.t14_of(b, a)); r["drift"]["T14_h_at_ref"] = T(d["b0"], d["aR"]); r["constant"]["T14_h"] = T(r["constant"]["b0"], r["constant"]["aR"])
        out["modes"][mode] = r
        print(f"[{mode}] drift fit: a/R* {d['aR']:.2f} +- {sd[0]:.2f} (x{infl:.2f} = {sd[0] * infl:.2f}), b0 {d['b0']:.3f} +- {sd[1]:.3f} ({sd[1] * infl:.3f}), db/dt {d['bdot']:+.4f} +- {sd[2]:.4f} ({sd[2] * infl:.4f}); "
              f"corr(aR,b0) {r['drift']['corr'][0][1]:+.2f}, corr(b0,bdot) {r['drift']['corr'][1][2]:+.2f}, corr(aR,bdot) {r['drift']['corr'][0][2]:+.2f}; T14 at {r['t_ref']:.1f}: {r['drift']['T14_h_at_ref']:.2f} h", flush=True)
        print(f"[{mode}] constant geometry: a/R* {r['constant']['aR']:.2f} +- {sd0[0]:.2f} ({sd0[0] * infl:.2f}), b {r['constant']['b0']:.3f} +- {sd0[1]:.3f} ({sd0[1] * infl:.3f}), corr {r['constant']['corr_aR_b0']:+.2f}; "
              f"T14 {r['constant']['T14_h']:.2f} h; dchi2 {r['dchi2_zero']:.2f}  [{time.time() - t0:.0f}s]", flush=True)
    json.dump(out, open(f"{PROJ}/results/dr4_night3_joint_cov.json", "w"), indent=1)


if __name__ == "__main__":
    main()
