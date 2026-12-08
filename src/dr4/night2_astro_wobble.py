"""EXPLORATORY: does the Gaia DR4 epoch astrometry contain the 11.62-day reflex motion of object b? (written 2026-12-03,
after the release; NOT pre-registered, NOT hashed.) It is a direct, independent measurement of the companion's mass that
does not use the Gaia RVs at all.

Why it works. Gaia measures one position per transit. A transit lasts ~0.6-0.7 h; the inner orbit lasts 279 h. Within a
transit the star's reflex motion is a nearly constant offset, so each transit samples one phase of the 11.62-day orbit.
At mid-transit the star moves almost exactly along the line of sight, so the on-sky reflex ellipse is seen nearly face-on
and the photocentre traces a small ellipse of semi-major axis
     a_phot[mas] = (m_b / (M_F + m_b)) * a_tot[au] * plx[mas] * f_F
with f_F the F star's share of the light (1 for a dark companion). The scan-projected displacement is a sinusoid in the
transit-projected scan factors (sin_t, cos_t) at the orbital phase: two extra linear columns in the transit-level model.
For a planet (m_b ~ 0) the amplitude is 0.0004 mas; for an 0.11 Msun star it is 0.6 mas, i.e. several sigma per transit.

Same machinery as the frozen pipeline (astrofit.TL transit-level likelihood; nothing clipped; jitter profiled).
"""
import json, os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_day_one as R
from astrofit import TL, base_columns, orbit_columns, wls

LIVE = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live"
PROJ = R.PROJ
P_B, T0_B = R.P_B, R.T0_B
J2017_5 = 2451545.0 + 17.5 * 365.25
PLX = 1.2841602893874506 + 0.0651          # catalogue parallax + the archival zero-point correction
AU_MAS = 1.0


def scan_proj(t):
    """Scan-projected unit displacement of a circular orbit: (a cos(2 pi phase), a sin(2 pi phase)) -> d_along_scan."""
    d = t.d
    ph = ((d["t_yr"].values * 365.25 + J2017_5) - T0_B) / P_B      # 0 at mid-transit
    return np.column_stack([d["sin_t"].values * np.cos(2 * np.pi * ph), d["cos_t"].values * np.cos(2 * np.pi * ph),
                            d["sin_t"].values * np.sin(2 * np.pi * ph), d["cos_t"].values * np.sin(2 * np.pi * ph)]), ph


def fit(t, extra=None, kep=None):
    D, _ = base_columns(t.d, "5p")
    if kep is not None:
        D = np.hstack([D, orbit_columns(t.d, *kep)])
    if extra is not None:
        D = np.hstack([D, extra])
    best = (np.inf, 0.0, None, None)
    for j in t.JG:
        s = np.sqrt(t.sig ** 2 + j ** 2)
        beta, cov, chi2, ld = wls(D, t.w, s)
        v = 0.5 * chi2 + np.sum(np.log(s))
        if v < best[0]:
            best = (v, j, beta, cov)
    n = len(t.d)
    return dict(nll=best[0], jitter=best[1], beta=best[2], cov=best[3], n=n, k=D.shape[1], bic=2 * best[0] + D.shape[1] * np.log(n))


def main():
    ccd = R.load_epoch_astrometry(LIVE, "target")
    t = TL(ccd)
    t.d["t_yr"] = t.d["t_yr"].astype(float)
    rep = json.load(open(f"{LIVE}/report/report.json"))
    kep = rep["B"]["kep"]
    out = dict(n_transits=int(len(t.d)), n_ccd=int(len(ccd)), parallax_mas=PLX)
    m0 = fit(t)
    m1 = fit(t, kep=(kep["P_d"], kep["e"], kep["M0"]))
    out["models"] = dict(five_param=dict(bic=m0["bic"], jitter=m0["jitter"]), outer_kep=dict(bic=m1["bic"], jitter=m1["jitter"], dbic_vs_5p=m1["bic"] - m0["bic"]))

    # ---- the 11.62-d term, phase locked to the TESS transits
    X, ph = scan_proj(t)
    m2 = fit(t, extra=X, kep=(kep["P_d"], kep["e"], kep["M0"]))
    # solve the linear amplitudes at the best jitter of m2 for the report
    D, _ = base_columns(t.d, "5p"); D = np.hstack([D, orbit_columns(t.d, kep["P_d"], kep["e"], kep["M0"]), X])
    s = np.sqrt(t.sig ** 2 + m2["jitter"] ** 2); beta, cov, chi2, ld = wls(D, t.w, s)
    ai = np.arange(len(beta) - 4, len(beta))
    # the on-sky reflex ellipse: (sx, cx) and (sy, cy) -> centred ellipse with the two (sin_t, cos_t) basis vectors
    A = np.array([[beta[ai[0]], beta[ai[2]]], [beta[ai[1]], beta[ai[3]]]])     # rows: sin_t, cos_t basis; cols: cos/sin phase
    Cs = cov[np.ix_(ai, ai)]
    # amplitude of the projected sinusoid along a scan direction: a(psi)^2 = psi^T (S) psi with S = A^T? -> use the
    # ellipse of the displacement vector (x along sin_t, y along cos_t): r(ph) = A @ [cos, sin]; semi-major axis:
    ev = np.linalg.eigvalsh(A @ A.T)
    a_fit = float(np.sqrt(np.max(ev)))
    out["inner_term"] = dict(dbic_vs_outer=m2["bic"] - m1["bic"], dchi2=2 * (m2["nll"] - m1["nll"]), jitter=m2["jitter"],
                             amp_mas=a_fit, amp_per_axis_mas=[float(np.sqrt(x)) for x in ev],
                             coeff=[float(x) for x in beta[ai]], coeff_err=[float(x) for x in np.sqrt(np.diag(Cs))])
    # expected amplitudes
    Ms = {"paper_1.29": (1.29, 0.07), "dr4_1.349": (1.349, 0.093)}
    mb = json.load(open(f"{PROJ}/results/dr4_night2_rv.json"))["mass_b_Msun"]
    exp = {}
    for lab, (M, sdM) in Ms.items():
        a_tot = (M * (P_B / 365.25) ** 2) ** (1 / 3)                     # au, m_b << M
        for k in ("paper_1.29", "adopted_1.25"):
            q = mb[k]["q"]
            for tag, m in (("median", q[2]), ("lo16", q[1]), ("hi16", q[3])):
                exp[f"{lab}/{k}/{tag}"] = dict(m_b=m, a_phot_mas=float(m / (M + m) * a_tot * PLX), planet13MJ_mas=float(13 / 1047.57 / (M + 0.0124) * a_tot * PLX))
    out["expected"] = exp

    # ---- blind period sweep on the residuals of the outer-orbit model
    res = t.w - np.hstack([base_columns(t.d, "5p")[0], orbit_columns(t.d, kep["P_d"], kep["e"], kep["M0"])]) @ m1["beta"]
    rows = []
    s = np.sqrt(t.sig ** 2 + m1["jitter"] ** 2)
    D0 = np.hstack([base_columns(t.d, "5p")[0], orbit_columns(t.d, kep["P_d"], kep["e"], kep["M0"])])
    chi0 = float(np.sum((res / s) ** 2))
    for P in np.exp(np.linspace(np.log(2.0), np.log(40.0), 481)):
        p2 = ((t.d["t_yr"].values * 365.25 + J2017_5) - T0_B) / P
        Xp = np.column_stack([t.d["sin_t"].values * np.cos(2 * np.pi * p2), t.d["cos_t"].values * np.cos(2 * np.pi * p2),
                              t.d["sin_t"].values * np.sin(2 * np.pi * p2), t.d["cos_t"].values * np.sin(2 * np.pi * p2)])
        beta, cov, chi2, _ = wls(np.hstack([D0, Xp]), t.w, s)
        rows.append((float(P), float(chi0 - chi2)))
    rows.sort(key=lambda r: -r[1])
    out["periodogram"] = dict(n=len(rows), top=[dict(P=r[0], dchi2=r[1]) for r in rows[:8]],
                              dchi2_at_Pb=float([r[1] for r in rows if abs(r[0] - P_B) < 0.05 * P_B][0]) if any(abs(r[0] - P_B) < 0.05 * P_B for r in rows) else None)

    # ---- amplitude upper limit if the term is not detected: refit with the amplitude FIXED along a grid of trial
    #      amplitudes in the direction of the best-fit coefficients (profile likelihood)
    u = beta[ai] / np.linalg.norm(beta[ai])
    Xb = np.column_stack([t.d["sin_t"].values * np.cos(2 * np.pi * ph), t.d["cos_t"].values * np.cos(2 * np.pi * ph),
                          t.d["sin_t"].values * np.sin(2 * np.pi * ph), t.d["cos_t"].values * np.sin(2 * np.pi * ph)])
    Dg = np.hstack([D0, Xb])
    prof = []
    for amp in np.linspace(0, 1.6, 33):
        beta_g, cov_g, chi2_g, _ = wls(Dg, t.w - Xb @ (amp * u), s)
        prof.append(dict(amp=float(amp), dchi2=float(chi2_g - chi2)))
    out["profile"] = prof
    lam = 3.841
    ok = [p["amp"] for p in prof if p["dchi2"] < prof[0]["dchi2"] + lam]
    out["upper_2sigma_mas"] = float(max(ok)) if ok else None
    json.dump(out, open(f"{PROJ}/results/dr4_night2_astro_wobble.json", "w"), indent=1, default=float)

    print(f"transits {out['n_transits']}, ccd {out['n_ccd']}")
    print("models:", json.dumps(out["models"]))
    print("inner term:", json.dumps(out["inner_term"]))
    print("expected:", json.dumps({k: round(v["a_phot_mas"], 3) for k, v in exp.items()}, indent=0)[:900])
    print("periodogram:", json.dumps(out["periodogram"])[:600])
    print("2-sigma upper limit along the best direction:", out["upper_2sigma_mas"], "mas")
    print("profile:", [(p["amp"], round(p["dchi2"], 1)) for p in prof[::4]])


if __name__ == "__main__":
    main()
