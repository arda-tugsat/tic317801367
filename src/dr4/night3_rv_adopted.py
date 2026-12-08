"""EXPLORATORY (2026-12-04, after the referees' reports on paper v4; NOT pre-registered).

Robustness numbers for the ADOPTED velocity fit, v(t) = gamma - K sin(phase) + S v_B(t) with S = -1 and v_B from the Gaia
catalogue's astrometric orbit (NSS "Orbital" row) at the corrected parallax.

Why: the paper's "Significance" paragraph quoted jackknife, half-sample, heavy-tail, wrong-period and permutation numbers
that had been computed for the fit with a FREE outer amplitude (K = 8.16), and printed two of them (K/sigma) with the unit
km/s. Both referees found this. Here every number belongs to the adopted fit and carries its unit.
Also: the size of the bias of the frozen parabola model (noise-free injection), the frozen trial-ephemeris diagnostic with and
without the real signal, and the control stars ranked with their sign and by the frozen decision rule.
Output: results/dr4_night3_rv_adopted.json
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_day_one as R
import night2_rv as V
import rvfit

PROJ, LIVE = V.PROJ, V.LIVE


def main():
    from astropy.table import Table
    rng = np.random.default_rng(20261204)
    nss = Table.read(LIVE + "/tab_nss_two_body_orbit.ecsv"); orb = nss[[str(x) == "Orbital" for x in nss["solution_type"]]][0]
    el = dict(P_d=float(orb["period"]), e=float(orb["eccentricity"]), tperi_d=float(orb["t_periastron"]), omega_deg=float(orb["arg_periastron"]),
              i_deg=float(orb["inclination"]), a0_mas=float(orb["semi_major_axis"]), plx_mas=float(orb["parallax"]))
    plx_c = el["plx_mas"] + 0.0651
    df = R.load_epoch_rv(LIVE, "target"); g = df[df.good].sort_values("bjd_tdb")
    t, v, e = g["bjd_tdb"].values.astype(float), g["v"].values.astype(float), g["ev"].values.astype(float)
    vo, K_out = V.v_outer(t, el, plx=plx_c)
    y = v + vo                                                     # S = -1: the node chosen by the velocities
    fit = V.fit_model(t, y, e, inner="fixed"); K, sK = V.par(fit, "K_b"); gam, sgam = V.par(fit, "gamma"); jit = fit["jitter"]
    out = dict(n=int(len(t)), K=K, sigma_K=sK, gamma=gam, sigma_gamma=sgam, jitter=jit, outer_semi_amplitude_pred_kms=float(K_out), outer_half_range_at_epochs_kms=float((vo.max() - vo.min()) / 2),
               outer_orbit="Gaia DR4 nss_two_body_orbit, solution type Orbital", parallax_mas=plx_c)
    print(f"adopted fit: K = {K:.3f} +- {sK:.3f} km/s, gamma = {gam:.2f} +- {sgam:.2f}, jitter {jit:.2f}; predicted outer semi-amplitude {K_out:.2f} km/s (half-range at the epochs {out['outer_half_range_at_epochs_kms']:.2f})")
    free = V.fit_model(t, v, e, inner="fixed", outer=vo); S, sS = V.par(free, "S")
    out["S_free"] = [S, sS]; out["outer_semi_amplitude_measured_kms"] = [abs(S) * K_out, sS * K_out]
    print(f"free outer amplitude: S = {S:+.2f} +- {sS:.2f} (-1 expected) -> semi-amplitude {abs(S) * K_out:.2f} +- {sS * K_out:.2f} km/s against {K_out:.2f} predicted")
    # the same with the paper's own frozen astrometric orbit instead of the catalogue orbit
    k = json.load(open(f"{LIVE}/report_run2_controls/report.json"))["B"]["kep"]
    tper = -k["M0"] / (2 * np.pi) * k["P_d"]; tper = (tper + k["P_d"] / 2) % k["P_d"] - k["P_d"] / 2
    el2 = dict(P_d=k["P_d"], e=k["e"], tperi_d=float(tper), omega_deg=k["omega_deg"], i_deg=k["i_deg"], a0_mas=k["a0_mas"], plx_mas=1.2844182881697660)
    vo2 = V.v_outer(t, el2, plx=1.2844182881697660 + 0.0651093)[0]
    f_a, f_b = V.fit_model(t, v + vo2, e, inner="fixed"), V.fit_model(t, v - vo2, e, inner="fixed")
    f2 = f_a if f_a["bic"] < f_b["bic"] else f_b              # by BIC: chi-squares of fits with different fitted jitters are not comparable
    out["K_with_own_frozen_orbit"] = list(V.par(f2, "K_b"))
    print(f"with the paper's own frozen orbit instead of the catalogue orbit: K = {out['K_with_own_frozen_orbit'][0]:.3f} +- {out['K_with_own_frozen_orbit'][1]:.3f}")

    # ---- leave one out, halves, heavy tails
    jk = np.array([V.par(V.fit_model(np.delete(t, i), np.delete(y, i), np.delete(e, i), inner="fixed", jitter=jit), "K_b")[0] for i in range(len(t))])
    out["jackknife"] = dict(min=float(jk.min()), max=float(jk.max()), jackknife_sigma=float(np.sqrt((len(t) - 1) / len(t) * np.sum((jk - jk.mean()) ** 2))))
    h = {}
    for lab, m in (("first_half", t < np.median(t)), ("second_half", t >= np.median(t))):
        f = V.fit_model(t[m], y[m], e[m], inner="fixed", jitter=jit); h[lab] = [*V.par(f, "K_b"), int(m.sum())]
    out["halves"] = h
    rt = rvfit.fit_robust(t, y, e, jitter=jit, trend=0)
    out["student_t4"] = dict(K=rt["K"], sigma_K=rt["sigma_K"], n_downweighted=rt["n_downweighted"])
    print(f"leave one out: K {jk.min():.2f}-{jk.max():.2f}; halves {h['first_half'][0]:.2f} +- {h['first_half'][1]:.2f} and {h['second_half'][0]:.2f} +- {h['second_half'][1]:.2f}; Student-t {rt['K']:.2f} +- {rt['sigma_K']:.2f}")

    # ---- wrong periods (km/s and in units of the formal error), with and without the real signal in the data
    def wrong(yy, n=2000, seed=3):
        r_ = np.random.default_rng(seed); Ks, zs, Ps = [], [], []
        while len(Ks) < n:
            P = float(np.exp(r_.uniform(np.log(2), np.log(60))))
            if min(abs(P - V.P_B), abs(P - V.P_B / 2), abs(P - 2 * V.P_B)) < 0.03 * V.P_B:
                continue
            f = V.fit_model(t, yy, e, inner="fixed", jitter=jit, P=P); a, b = V.par(f, "K_b"); Ks.append(a); zs.append(a / b); Ps.append(P)
        Ks, zs = np.array(Ks), np.array(zs); i = int(np.argmax(np.abs(Ks)))
        return dict(n=n, sd_kms=float(Ks.std()), max_abs_kms=float(np.abs(Ks).max()), P_of_max_d=float(Ps[i]), sd_z=float(zs.std()), max_abs_z=float(np.abs(zs).max()))
    res = y - (gam - K * np.sin(2 * np.pi * (t - V.T0_B) / V.P_B))
    out["wrong_periods"] = dict(data=wrong(y), signal_removed=wrong(res + gam))
    w_ = out["wrong_periods"]
    print(f"2000 wrong periods: K scatters by {w_['data']['sd_kms']:.2f} km/s ({w_['data']['sd_z']:.2f} sigma), largest {w_['data']['max_abs_kms']:.2f} km/s at {w_['data']['P_of_max_d']:.1f} d; "
          f"after subtracting the fitted 11.62-d sinusoid: {w_['signal_removed']['sd_kms']:.2f} km/s ({w_['signal_removed']['sd_z']:.2f} sigma), largest {w_['signal_removed']['max_abs_kms']:.2f}")

    # ---- permutations: two schemes
    x = -np.sin(2 * np.pi * (t - V.T0_B) / V.P_B); s = np.sqrt(e ** 2 + jit ** 2)

    def K_batch(Y, Sg):                                            # weighted fit of gamma + K x for many data sets at once
        W = 1.0 / Sg ** 2; Sw = W.sum(1); Sx = (W * x).sum(1); Sxx = (W * x * x).sum(1); Sy = (W * Y).sum(1); Sxy = (W * x * Y).sum(1)
        return (Sw * Sxy - Sx * Sy) / (Sw * Sxx - Sx ** 2)
    assert abs(K_batch(y[None, :], s[None, :])[0] - K) < 1e-6
    NP = 200000; cnt = {"velocities_with_their_errors": 0, "standardised_residuals": 0}; mx = {k_: 0.0 for k_ in cnt}
    z0 = (y - np.average(y, weights=1 / s ** 2)) / s
    for _ in range(NP // 4000):
        idx = np.argsort(rng.random((4000, len(t))), axis=1)
        k1 = K_batch(y[idx], s[idx]); k2 = K_batch(z0[idx] * s[None, :], np.broadcast_to(s, idx.shape))
        for lab, kk in (("velocities_with_their_errors", k1), ("standardised_residuals", k2)):
            cnt[lab] += int(np.sum(kk >= K)); mx[lab] = max(mx[lab], float(kk.max()))
    out["permutations"] = dict(n=NP, **{lab: dict(n_ge_observed=cnt[lab], p_upper=(cnt[lab] + 1) / (NP + 1), largest_kms=mx[lab]) for lab in cnt})
    for lab in cnt:
        print(f"permutation ({lab}): {cnt[lab]} of {NP} reach K = {K:.2f}; largest {mx[lab]:.2f} km/s; p <= {(cnt[lab] + 1) / (NP + 1):.1e}")

    # ---- how much does the frozen parabola bias K? noise-free injection of the adopted model at the real epochs
    inj = gam - K * np.sin(2 * np.pi * (t - V.T0_B) / V.P_B) - vo
    fq = V.fit_model(t, inj, e, inner="fixed", trend=2, jitter=jit); fn = V.fit_model(t, inj, e, inner="fixed", jitter=jit)
    quad = V.fit_model(t, v, e, inner="fixed", trend=2)
    out["frozen_model_bias"] = dict(K_injected=K, K_recovered_parabola=V.par(fq, "K_b")[0], bias_parabola=V.par(fq, "K_b")[0] - K, K_recovered_no_outer_term=V.par(fn, "K_b")[0],
                                    K_parabola_on_data=list(V.par(quad, "K_b")), corr_sinusoid_outer=float(np.corrcoef(x, vo)[0, 1]))
    print(f"frozen parabola on a noise-free copy of the adopted model: K = {V.par(fq, 'K_b')[0]:.2f} (bias {V.par(fq, 'K_b')[0] - K:+.2f} km/s); with no outer term at all {V.par(fn, 'K_b')[0]:.2f}; "
          f"parabola on the data {V.par(quad, 'K_b')[0]:.2f}; correlation of the sinusoid with v_B at the epochs {out['frozen_model_bias']['corr_sinusoid_outer']:+.2f}")

    # ---- the frozen trial-ephemeris diagnostic (rvfit.null_test, as the frozen script calls it), and the same after removing the signal
    rep = json.load(open(f"{LIVE}/report_run2_controls/report.json"))["C"]; jc = rep["control_jitter_kms"]
    nt = rvfit.null_test(t, v, e, jitter=jc, trend=2)
    vr = v + K_frozen_sin(t, rep["control_jitter"]["K"])
    nt2 = rvfit.null_test(t, vr, e, jitter=jc, trend=2)
    out["frozen_trial_ephemerides"] = dict(stored=rep["null_trial_ephemerides"], recomputed={k_: nt[k_] for k_ in ("n", "mean", "sd", "z99", "zmax") if k_ in nt},
                                           signal_removed={k_: nt2[k_] for k_ in ("n", "mean", "sd", "z99", "zmax") if k_ in nt2}, target_z=rep["control_jitter"]["K"] / rep["control_jitter"]["sigma_K"])
    print(f"frozen trial-ephemeris diagnostic: stored sd {rep['null_trial_ephemerides']['sd']:.2f}, max {rep['null_trial_ephemerides']['zmax']:.2f}; recomputed sd {nt['sd']:.2f}; "
          f"after removing the frozen sinusoid sd {nt2['sd']:.2f}, max {nt2['zmax']:.2f}; target {out['frozen_trial_ephemerides']['target_z']:.2f}")

    # ---- the control stars, with their sign, and by the frozen decision rule ln[L(8.4)/L(0)] > 3
    rc = json.load(open(f"{PROJ}/results/dr4_night2_rv_controls.json")); zt = rc["target_z"]; K_ref = rvfit.K_of_mass(0.112)
    zs = np.array([s_["z_frozen"] for s_ in rc["stars"]]); Ks = np.array([s_["K"] for s_ in rc["stars"]]); sg = np.abs(Ks / zs)
    lnLR = (2 * K_ref * Ks - K_ref ** 2) / (2 * sg ** 2)
    big = [dict(sid=str(s_["sid"]), K=s_["K"], z=s_["z_frozen"], jitter=s_["jit"]) for s_ in rc["stars"] if abs(s_["z_frozen"]) >= zt]
    out["controls"] = dict(n=int(len(zs)), target_z=zt, n_abs_ge_target=int(np.sum(np.abs(zs) >= zt)), n_signed_ge_target=int(np.sum(zs >= zt)), stars_abs_ge_target=big,
                           K_reference_kms=float(K_ref), n_pass_frozen_rule=int(np.sum(lnLR > 3)), lnLR_passing=sorted([float(x) for x in lnLR[lnLR > 3]], reverse=True), target_lnLR=rep["control_jitter"]["lnLR_star_vs_zero"],
                           n_lnLR_ge_target=int(np.sum(lnLR >= rep["control_jitter"]["lnLR_star_vs_zero"])))
    c_ = out["controls"]
    print(f"controls: {c_['n_abs_ge_target']} of {c_['n']} reach |K/sigma| = {zt:.2f} ({[(b['K'], b['z']) for b in big]}); with the right sign {c_['n_signed_ge_target']}; "
          f"the frozen rule (ln LR > 3 for K = {K_ref:.2f} km/s) is passed by {c_['n_pass_frozen_rule']} (ln LR {[round(x, 1) for x in c_['lnLR_passing']]}); none reaches the target's {c_['target_lnLR']:.1f}: {c_['n_lnLR_ge_target'] == 0}")
    from scipy.stats import norm
    out["gaussian_tail_one_sided"] = float(norm.sf(zt))
    print(f"Gaussian one-sided tail of {zt:.2f} sigma: {norm.sf(zt):.1e}")
    json.dump(out, open(f"{PROJ}/results/dr4_night3_rv_adopted.json", "w"), indent=1, default=float)


def K_frozen_sin(t, K):
    return K * np.sin(2 * np.pi * (t - V.T0_B) / V.P_B)


if __name__ == "__main__":
    main()
