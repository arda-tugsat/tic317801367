"""EXPLORATORY (2026-12-04, second referee round; NOT pre-registered). Version 2 of the long-term eclipse history.

Version 1 (kept as night3_cycle_v1_window_fraction_typed_geometry.py, with its output) had two faults that the second science
referee found, and that I reproduced before changing anything:
  1. The share of a precession cycle with transits was counted over a fixed window of 3000 yr centred on today. Today the
     system transits, and 3000 yr is 2.2-2.7 cycles, so the share came out too high. Here it is counted over a whole number
     of nodal periods. The old window value is stored beside it (frac_eclipsing_window).
  2. Today's impact parameter and a/R* were drawn from typed numbers, N(0.757, 0.03) and N(18.85, 0.6), narrower than the
     measurements. Here a/R*, b0 and db/dt are drawn TOGETHER from the joint duration fit of each reduction
     (results/dr4_night3_joint_cov.json: best fit and covariance, the covariance inflated by the factor that the artificial
     transit trains give for db/dt), with db/dt centred on its calibrated value. Because the integrations assume a circular
     inner orbit, a/R* is also weighted by Kepler's third law with the adopted masses and stellar radius
     (results/dr4_night3_ecc.json: 17.7 +- 1.0). The "nodrift" case uses the fit with a constant geometry.
Other changes: the masses are computed for every draw from the measurements (M* from the system file; M_Ab from the adopted
K through the mass function; M_B from the photocentre orbit with the mass of the inner pair of the same draw); the nodal
period is the mean rate of the azimuth of the inner orbit normal about the total angular momentum (v1 used the spacing of
maxima of cos i and failed in 5 of 480 runs); the transit duration is computed with the a/R* of the same draw.

Usage: night3_cycle.py <n_draw> <case>     writes results/dr4_night3_cycle_part_<case>.json
       night3_cycle.py merge              writes results/dr4_night3_cycle.json
"""
import json, os, sys, time

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_cycle as C
import night2_precession as N

PROJ = N.PROJ; K_RR = N.K_RR; YEAR = 365.25
CASES = ("joint_harm", "joint_pre", "nodrift")
KCONST = 212.905            # (2 pi G Msun / day)^(1/3) in km/s


def m_ab(K, m1, inc_deg):
    """mass of Ab from the semi-amplitude K (km/s) of a circular orbit"""
    f = lambda m2: KCONST * N.P_B ** (-1 / 3) * m2 * np.sin(np.radians(inc_deg)) / (m1 + m2) ** (2 / 3) - K
    return brentq(f, 1e-3, 1.0)


def m_b_dark(a_phot_au, P_out_d, m_in):
    """mass of a dark outer companion from the photocentre orbit"""
    f = lambda m3: m3 * (P_out_d / YEAR) ** (2 / 3) / (m_in + m3) ** (2 / 3) - a_phot_au
    return brentq(f, 1e-3, 3.0)


def track3(sim, t_end, step=0.5):
    sgn = 1.0 if t_end > 0 else -1.0; sim.dt = sgn * abs(sim.dt)
    ts = np.arange(0.0, abs(t_end) + step, step) * sgn; hn = np.empty((len(ts), 3)); ec = np.empty(len(ts))
    for j, t in enumerate(ts):
        sim.integrate(t, exact_finish_time=0); p = sim.particles
        r = np.array([p[1].x - p[0].x, p[1].y - p[0].y, p[1].z - p[0].z]); v = np.array([p[1].vx - p[0].vx, p[1].vy - p[0].vy, p[1].vz - p[0].vz])
        h = np.cross(r, v); hn[j] = h / np.linalg.norm(h)
        mu = sim.G * (p[0].m + p[1].m); ec[j] = np.linalg.norm(np.cross(v, h) / mu - r / np.linalg.norm(r))
    return ts, hn, ec


def one3(dOm, i_in, el, aR, span=1500.0):
    s0 = C.build(dOm, i_in, el, aR)
    J = np.sum([p.m * np.cross([p.x, p.y, p.z], [p.vx, p.vy, p.vz]) for p in s0.particles], axis=0); J /= np.linalg.norm(J)
    tf, hf, ef = track3(s0, +span); tb, hb, eb = track3(C.build(dOm, i_in, el, aR), -span)
    t = np.r_[tb[::-1][:-1], tf]; h = np.vstack([hb[::-1][:-1], hf]); e = np.r_[eb[::-1][:-1], ef]
    c = h[:, 2]; b = aR * np.abs(C.smooth(c)); ecl = b < 1 + K_RR; i0 = int(np.argmin(np.abs(t)))
    if not ecl[i0]:
        return None
    lo = i0
    while lo > 0 and ecl[lo - 1]:
        lo -= 1
    hi = i0
    while hi < len(t) - 1 and ecl[hi + 1]:
        hi += 1
    j = lo + int(np.argmin(b[lo:hi + 1]))
    # nodal period: mean rate of the azimuth of the inner normal about the total angular momentum
    e1 = np.cross(J, [0.0, 0.0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(J, e1)
    phi = np.unwrap(np.arctan2(h @ e2, h @ e1)); per = float(2 * np.pi / abs(np.polyfit(t, phi, 1)[0]))
    ncyc = int(np.floor(2 * span / per))
    frac = float(np.mean(ecl[np.abs(t) <= ncyc * per / 2])) if ncyc >= 1 else float("nan")
    # v1 estimate of the period, for comparison
    cs = C.smooth(c, 21); pk = [k for k in range(1, len(cs) - 1) if cs[k] > cs[k - 1] and cs[k] >= cs[k + 1] and cs[k] > np.percentile(cs, 90)]
    pk = [k for n_, k in enumerate(pk) if n_ == 0 or (t[k] - t[pk[n_ - 1]]) > 100]
    per_old = float(np.median(np.diff(t[pk]))) if len(pk) >= 2 else float("nan")
    bi = lambda yr: float(np.interp(yr - C.T_NOW, t, b)); T = lambda yr: float(N.t14_of(bi(yr), aR))
    return dict(season_start=float(C.T_NOW + t[lo]), season_end=float(C.T_NOW + t[hi]), open_start=bool(lo == 0), open_end=bool(hi == len(t) - 1),
                b_min=float(b[j]), b_min_year=float(C.T_NOW + t[j]), frac_eclipsing=frac, frac_eclipsing_window=float(np.mean(ecl)), n_cycles=ncyc,
                nodal_period_yr=per, nodal_period_peaks_yr=per_old, cone_half_angle_deg=float(np.degrees(np.median(np.arccos(np.clip(h @ J, -1, 1))))),
                e_in_max=float(e.max()), e_in_median=float(np.median(e)), b_2030=bi(2030), b_2040=bi(2040), b_2000=bi(2000), b_1990=bi(1990), b_now=bi(2026.9),
                T14_2030_h=T(2030), T14_2040_h=T(2040), T14_now_h=T(2026.9), T14_ref_h=T(C.T_NOW))


def run(case, n_draw, seed):
    rng = np.random.default_rng(seed); base = N.system_elements()
    jc = json.load(open(f"{PROJ}/results/dr4_night3_joint_cov.json"))["modes"]; sysj = json.load(open(f"{PROJ}/results/dr4_night2_system.json"))
    rva = json.load(open(f"{PROJ}/results/dr4_night3_rv_adopted.json")); ecc = json.load(open(f"{PROJ}/results/dr4_night3_ecc.json"))
    rep = json.load(open(f"{N.LIVE}/report_run2_controls/report.json"))["B"]
    ms = sysj["host"]["corr"]["M_star"]; M1, M1E = ms[2], (ms[3] - ms[1]) / 2
    a0q = rep["kep_posterior"]["a0_mas"]; A0, A0E = rep["kep"]["a0_mas"], (a0q[3] - a0q[1]) / 2
    Pq = rep["kep_posterior"]["P_yr"]; PE = (Pq[3] - Pq[1]) / 2 * YEAR; iq = rep["kep_posterior"]["i_deg"]; IE = (iq[3] - iq[1]) / 2
    plx = float(sysj["host"]["corr"]["parallax_mas"][2]) if isinstance(sysj["host"]["corr"]["parallax_mas"], list) else float(sysj["host"]["corr"]["parallax_mas"])
    ARK, ARKE = ecc["branches"]["R* = 1.352 (741 pc)"]["aR_kepler"]
    if case == "nodrift":
        m = jc["harm"]; mean = np.array([m["constant"]["aR"], m["constant"]["b0"]]); cov = np.array(m["constant"]["cov_formal"]) * m["inflation"] ** 2
        bd_mu, bd_sd = 0.0, float(m["bdot_calibrated"][1])
    else:
        m = jc[case.split("_")[1]]; d = m["drift"]; mean = np.array([d["aR"], d["b0"], m["bdot_calibrated"][0]]); cov = np.array(d["cov_formal"]) * m["inflation"] ** 2
    out = dict(T_NOW=C.T_NOW, case=case, n_draw=n_draw, seed=seed, version=2,
               inputs=dict(M_star=[M1, M1E], K=[rva["K"], rva["sigma_K"]], a0_mas=[A0, A0E], parallax_mas=plx, P_out_err_d=PE, i_out_err_deg=IE, aR_kepler=[ARK, ARKE],
                           geometry_mean=mean.tolist(), geometry_sd=np.sqrt(np.diag(cov)).tolist(), inflation=m["inflation"]), rows={}, n_tried={}, n_rejected_geometry={})
    t0 = time.time()
    for i_in in (87.65, 92.35):
        for fam in ("prograde", "retrograde"):
            rows = []; tried = 0; rej = 0
            while len(rows) < n_draw and tried < 40 * n_draw:
                tried += 1
                if case == "nodrift":
                    aR, b0 = rng.multivariate_normal(mean, cov); bd = float(rng.normal(bd_mu, bd_sd))
                else:
                    aR, b0, bd = rng.multivariate_normal(mean, cov)
                # physical range, and Kepler's third law for the circular orbit that the integration assumes
                if not (14.0 < aR < 26.0 and 0.05 < b0 < 1 + K_RR) or rng.random() > np.exp(-0.5 * ((aR - ARK) / ARKE) ** 2):
                    rej += 1; continue
                el = dict(base); el["i_out"] = float(rng.normal(base["i_out"], IE)); el["P_out"] = float(rng.normal(base["P_out"], PE)); el["m1"] = float(rng.normal(M1, M1E))
                inc = float(np.degrees(np.arccos(b0 / aR))); ii = inc if i_in < 90 else 180.0 - inc
                Kd = float(rng.normal(rva["K"], rva["sigma_K"]))
                if Kd < 2.0:
                    rej += 1; continue
                el["m2"] = float(m_ab(Kd, el["m1"], inc)); el["m3"] = float(m_b_dark(rng.normal(A0, A0E) / plx, el["P_out"], el["m1"] + el["m2"]))
                d_ = C.solve_dOm(float(bd), ii, el, aR, fam)
                if d_ is None:
                    continue
                r = one3(d_, ii, el, aR)
                if r is None:
                    continue
                n1 = np.array([np.sin(np.radians(ii)) * np.sin(np.radians(d_)), -np.sin(np.radians(ii)) * np.cos(np.radians(d_)), np.cos(np.radians(ii))])
                n2 = np.array([0.0, -np.sin(np.radians(el["i_out"])), np.cos(np.radians(el["i_out"]))])
                r.update(dOmega=float(d_), i_mut=float(np.degrees(np.arccos(np.clip(n1 @ n2, -1, 1)))), i_in=float(ii), i_out=el["i_out"], aR=float(aR), b0=float(b0), bdot=float(bd),
                         m1=el["m1"], m2=el["m2"], m3=el["m3"], P_out=el["P_out"])
                rows.append(r)
            key = f"i_in={i_in:.2f}/{fam}"; out["rows"][key] = rows; out["n_tried"][key] = tried; out["n_rejected_geometry"][key] = rej
            if rows:
                q = lambda k: [round(float(x), 3) for x in np.nanpercentile([r_[k] for r_ in rows], [16, 50, 84])]
                print(f"[{case}] {key}: n={len(rows)}/{tried} (geometry rejected {rej})  i_mut {q('i_mut')}  aR {q('aR')}  b0 {q('b0')}  season {q('season_start')} -> {q('season_end')}  "
                      f"nodal period {q('nodal_period_yr')} yr (peaks {q('nodal_period_peaks_yr')})  share {q('frac_eclipsing')} (window {q('frac_eclipsing_window')})  T14(2030) {q('T14_2030_h')}  [{time.time() - t0:.0f}s]", flush=True)
            json.dump(out, open(f"{PROJ}/results/dr4_night3_cycle_part_{case}.json", "w"), indent=1, default=float)
    print("written", case)


def merge():
    out = dict(T_NOW=C.T_NOW, version=2, cases={}, n_tried={}, n_rejected_geometry={}, inputs={}, drift_per_yr={})
    for case in CASES:
        p = json.load(open(f"{PROJ}/results/dr4_night3_cycle_part_{case}.json")); assert all(len(v) == p["n_draw"] for v in p["rows"].values()), (case, {k: len(v) for k, v in p["rows"].items()})
        out["cases"][case] = p["rows"]; out["n_tried"][case] = p["n_tried"]; out["n_rejected_geometry"][case] = p["n_rejected_geometry"]; out["inputs"][case] = p["inputs"]; out["n_draw"] = p["n_draw"]
        g = p["inputs"]; out["drift_per_yr"][case] = [g["geometry_mean"][2], g["geometry_sd"][2]] if case != "nodrift" else [0.0, json.load(open(f"{PROJ}/results/dr4_night3_joint_cov.json"))["modes"]["harm"]["bdot_calibrated"][1]]
    json.dump(out, open(f"{PROJ}/results/dr4_night3_cycle.json", "w"), indent=1, default=float); print("merged:", {c: sum(len(v) for v in out["cases"][c].values()) for c in CASES})


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge()
    else:
        run(sys.argv[2], int(sys.argv[1]), {"joint_harm": 41, "joint_pre": 42, "nodrift": 43}[sys.argv[2]])
