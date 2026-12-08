"""Secondary-eclipse likelihoods for paper v3.2, computed consistently for the two classes that have a visible secondary:
  SEB   bound eclipsing pair (scenario_v31.seb_lc geometry) -> factor  F = sum L_lc L_s C / sum L_lc C
  VLMS  low-mass star transiting the F star (nature_v3.vlms_like)  -> occultation ratio  O = <L_R L_s> / <L_R>
Changes against v3.1 (Mythos v3.1 review):
  * exact Kepler phase of the second conjunction (M-B) instead of 0.5 + (2/pi) e cos w;
  * secondary duration from the orbit, and the depth-recovery fraction of the scan measured by injecting occultations
    into the RAW photometry (occ_injection.py) applied as a function of duration ratio (M-C);
  * SEB conditioned on TRICERATOPS' own cuts (M-A): secondary depth < 1.5 sigma of its input light curve, and pair
    flux < target flux (marginal_likelihoods.py: delta_mag > 0 -> -inf);
  * every variant applied to BOTH classes (M-D): eccentricity law, band ratio, recovery, cap L_s <= 1.
Writes results/secfactor_v32_317801367.json
"""
import json, os, sys
import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
FRESH = "C:/Users/tugsat/AppData/Local/exo-hunt/fresh"
src = open(os.path.join(HERE, "scenario_v31.py"), encoding="utf-8").read()
g = dict(np=np, json=json, os=os, PROJ=PROJ, FRESH=FRESH, rng=np.random.default_rng(32), P_B=11.6245054)
exec(src[src.index("def bhac15(age_gyr):"):src.index("AGE_ISO, ISO = bhac15(2.0)")], g)
exec("AGE_ISO, ISO = bhac15(2.0)\niso_interp = lambda key, M: np.interp(M, ISO['M'], ISO[key])", g)
GC = json.load(open(f"{PROJ}/results/gaia_checks_317801367.json")); s3 = GC["dr3_star"]
g["M_RP_F"] = s3["phot_rp_mean_mag"] - 5 * np.log10(725 / 10) - 0.17
exec(src[src.index("# ---------------------------------------------------------------- v3.1: light-curve likelihood"):src.index("\ndef pair_prior(nn):")], g)
from triceratops.priors import sample_q, sample_q_companion  # noqa: E402

iso_interp, overlap, BRG, TG = g["iso_interp"], g["overlap"], g["_BRG"], g["_TG"]
F1_MDS, Kq_close = g["F1_MDS"], g["Kq_close"]
P_B, M_F = 11.6245054, 1.29
K_OBS, K_ERR, T14_OBS, T14_ERR, R23_OBS, R23_ERR = g["K_OBS"], g["K_ERR"], g["T14_OBS"], g["T14_ERR"], g["R23_OBS"], g["R23_ERR"]
PH_S, D_S, S_S, D05, S05 = g["PH_S"], g["D_S"], g["S_S"], g["D05"], g["S05"]
M_RP_F = g["M_RP_F"]
INJ = json.load(open(f"{PROJ}/results/occ_injection_317801367.json"))
RR = np.array(INJ["dur_ratios"]); REC_MEAN = np.array([INJ["summary"][f"r{r}"]["mean"] for r in RR])
REC_MIN = np.array([INJ["summary"][f"r{r}"]["min"] for r in RR])
TV = json.load(open(f"{PROJ}/results/tricA_317801367_v32.json"))
SIG_TRIC = float(TV["flux_err"]); CUT = 1.5 * SIG_TRIC
ETA_MDS = 0.6 - 0.7 / (np.log10(P_B) - 0.5)
EMAX = 1 - (P_B / 2.0) ** (-2 / 3)
print(f"TRICERATOPS input sigma {SIG_TRIC*1e6:.0f} ppm -> secondary cut {CUT*1e6:.0f} ppm; recovery(r) {dict(zip(RR, REC_MEAN.round(3)))}", flush=True)


def rec_fn(r, mode):
    if mode == "none":
        return np.ones_like(r)
    tab = REC_MEAN if mode == "mean" else REC_MIN
    return np.interp(np.log(np.clip(r, RR[0], RR[-1])), np.log(RR), tab)


def draw_e(n, law, rng):
    if law == "circular":
        return np.zeros(n)
    if law == "uniform":
        return EMAX * rng.random(n)
    if law == "mds17":
        return EMAX * rng.power(ETA_MDS + 1, n)
    return EMAX * rng.power(0.6, n)          # TRICERATOPS / MDS17 close-binary law e^-0.4, truncated at e_max(P)


def mean_anom(f, e):
    E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(f / 2), np.sqrt(1 + e) * np.cos(f / 2))
    return E - e * np.sin(E)


def sec_phase(e, w, primary_at_A):
    """Phase of the second conjunction after the first; conjunction A at f = pi/2 - w, B at 3 pi/2 - w."""
    MA, MB = mean_anom(np.pi / 2 - w, e), mean_anom(3 * np.pi / 2 - w, e)
    d = ((MB - MA) / (2 * np.pi)) % 1.0
    return np.where(primary_at_A, d, (1 - d) % 1.0)


def scan_like(phs, dsec, cap):
    inside = (phs >= PH_S[0]) & (phs <= PH_S[-1])
    dd = np.where(np.abs(phs - 0.5) < 1e-6, D05, np.interp(phs, PH_S, D_S)); ss = np.where(np.abs(phs - 0.5) < 1e-6, S05, np.interp(phs, PH_S, S_S))
    L = np.where(inside, np.exp(-((dd - dsec) ** 2 - dd ** 2) / (2 * ss ** 2)), 1.0)
    return (np.minimum(L, 1.0) if cap else L), inside


# ================================================================ SEB pool
rng = np.random.default_rng(3200)
N = int(os.environ.get("NPOOL", "3000000")); NG = int(os.environ.get("NG", "12"))
M1 = sample_q_companion(rng.random(N), M_F) * M_F
M2 = np.empty(N); x = rng.random(N); kb = np.round(M1, 2)
for m in np.unique(kb):
    s = kb == m; M2[s] = sample_q(x[s], float(m)) * M1[s]
R1, R2 = iso_interp("R", M1), iso_interp("R", M2)
T1, T2 = iso_interp("Teff", M1), iso_interp("Teff", M2)
RP1, RP2 = iso_interp("RP", M1), iso_interp("RP", M2)
RATE = F1_MDS(M1) * Kq_close(M1)
a_rs = ((M1 + M2) * (P_B / 365.25) ** 2) ** (1 / 3) * 215.032


def seb_variant(law="tric", band="flat", rec="mean", cut=True, bright=True, cap=False, exact=True, seed=1):
    r_ = np.random.default_rng(seed)
    br1 = np.interp(T1, TG, BRG) if band == "flat" else 1.0; br2 = np.interp(T2, TG, BRG) if band == "flat" else 1.0
    F1t, F2t = 10 ** (-0.4 * (RP1 - M_RP_F)) * br1, 10 ** (-0.4 * (RP2 - M_RP_F)) * br2
    tot = 1 + F1t + F2t
    okb = (F1t + F2t < 1.0) if bright else np.ones(N, bool)
    SL = np.zeros(N); SLS = np.zeros(N); parts = np.zeros(3); dsum = np.zeros(N); SLall = 0.0
    for _ in range(NG):
        e = draw_e(N, law, r_); w = r_.uniform(0, 2 * np.pi, N)
        cmax = np.minimum(1.0, (R1 + R2) * (1 + e) / (a_rs * (1 - e ** 2)))
        ci = r_.uniform(0, 1, N) * cmax
        rA, rB = a_rs * (1 - e ** 2) / (1 + e * np.sin(w)), a_rs * (1 - e ** 2) / (1 - e * np.sin(w))
        dA, dB = rA * ci, rB * ci
        depA = overlap(R1, R2, dA) / (np.pi * R1 ** 2) * F1t / tot
        depB = overlap(R1, R2, dB) / (np.pi * R2 ** 2) * F2t / tot
        Ais = depA >= depB
        dpri, dsec = np.where(Ais, depA, depB), np.where(Ais, depB, depA)
        dsp, dss = np.where(Ais, dA, dB), np.where(Ais, dB, dA)
        vf = lambda at_A: 2 * np.pi * a_rs / P_B * np.where(at_A, 1 + e * np.sin(w), 1 - e * np.sin(w)) / np.sqrt(1 - e ** 2)
        vp, vs = vf(Ais), vf(~Ais)
        t14 = 2 * np.sqrt(np.clip((R1 + R2) ** 2 - dsp ** 2, 0, None)) / vp
        t23 = 2 * np.sqrt(np.clip((R1 - R2) ** 2 - dsp ** 2, 0, None)) / vp
        t14s = 2 * np.sqrt(np.clip((R1 + R2) ** 2 - dss ** 2, 0, None)) / vs
        r23 = np.where(t14 > 0, t23 / np.maximum(t14, 1e-12), 0.0)
        Lp = np.where(dpri > 0, np.exp(-0.5 * ((dpri - K_OBS ** 2) / (2 * K_OBS * K_ERR)) ** 2 - 0.5 * ((t14 - T14_OBS) / T14_ERR) ** 2
                                       - 0.5 * ((r23 - R23_OBS) / R23_ERR) ** 2), 0.0) * cmax
        C = okb & ((dsec < CUT) if cut else True)
        phs = sec_phase(e, w, Ais) if exact else 0.5 + 2 / np.pi * e * np.cos(w) * np.where(Ais, 1.0, -1.0)
        dobs = dsec * rec_fn(np.where(dsec > 0, t14s / T14_OBS, 1.0), rec)
        Ls, inside = scan_like(phs, dobs, cap)
        wL = Lp * C
        SL += wL; SLS += wL * Ls; dsum += wL * dsec; SLall += Lp.sum()
        parts += [np.sum(wL * ((dsec <= 0) | ~inside)), np.sum(wL * Ls * ((dsec > 0) & inside & (Ls <= 1))), np.sum(wL * Ls * ((dsec > 0) & inside & (Ls > 1)))]
    S1, S2 = SL.sum(), SLS.sum()
    q = lambda v, wt: np.interp([0.16, 0.5, 0.84], np.cumsum(wt[np.argsort(v)]) / wt.sum(), np.sort(v)).tolist()
    return dict(factor=float(S2 / S1), decomposition=(parts / S1).tolist(), n_eff_lc=float(S1 ** 2 / (SL ** 2).sum()), n_eff_lcs=float(S2 ** 2 / (SLS ** 2).sum()),
                rate_lc=float(np.average(RATE, weights=SL)), rate_lcs=float(np.average(RATE, weights=SLS)),
                M1_lc=q(M1, SL), M2_lc=q(M2, SL), M1_lcs=q(M1, SLS), M2_lcs=q(M2, SLS),
                pairflux_lcs=q(F1t + F2t, SLS), dsec_ppm_lc=q(np.where(SL > 0, dsum / np.maximum(SL, 1e-300), 0) * 1e6, SL),
                frac_lc_weight_passing_cuts=float(S1 / SLall), M1_lc_all=None)


# ================================================================ VLMS on the F star (nature_v3.vlms_like, same scan)
nsrc = open(os.path.join(HERE, "nature_v3.py"), encoding="utf-8").read()
h = {}
exec(nsrc[:nsrc.index("# ------------------------------------------------------------------ reference samples")], h)
exec(nsrc[nsrc.index("# ------------------------------------------------------------------ models"):nsrc.index("# BD radius from ATMO (variant)")], h)
ISO_N, B_B, K_B, R_OBS, R_ERR, RJ_RSUN = h["ISO"], h["B_B"], h["K_B"], h["R_OBS"], h["R_ERR"], h["RJ_RSUN"]
AGE, AGE_ERR, band_ratio = h["AGE"], h["AGE_ERR"], h["band_ratio"]
rv = np.random.default_rng(3201); nV = 400000
Mv = 10 ** rv.uniform(np.log10(0.075), np.log10(0.2), nV); wv = Mv ** 1.3; wv /= wv.mean()
agv = np.clip(rv.normal(AGE, AGE_ERR, nV), 0.3, 6)
iso_of = lambda key, M, a: np.where(a >= 1.4, np.interp(M, ISO_N[2.0]["M"], ISO_N[2.0][key]), np.interp(M, ISO_N[1.0]["M"], ISO_N[1.0][key]))
Tv = iso_of("T", Mv, agv)
BRv = np.interp(Tv, np.linspace(2300, 3600, 27), [band_ratio(T) for T in np.linspace(2300, 3600, 27)])
Rv = iso_of("R", Mv, agv) * 1.016 / RJ_RSUN
LR = wv * norm.pdf(R_OBS, Rv, np.hypot(R_ERR, 0.04 * Rv))


def vlms_variant(law="tric", band="flat", rec="mean", cap=False, exact=True, legacy=False, seed=2, infl=1.016):
    r_ = np.random.default_rng(seed)
    Fc = 10 ** (-0.4 * (iso_of("RP", Mv, agv) - M_RP_F)) * (BRv if band == "flat" else 1.0)
    if law == "circular":
        ee = np.zeros(nV); ww = r_.uniform(0, 2 * np.pi, nV); wt = np.ones(nV)
    else:
        if legacy:   # nature_v3 as run: e > e_max replaced by a uniform draw
            ee = r_.power(0.6, nV); ee = np.where(ee > EMAX, r_.uniform(0, EMAX, nV), ee)
        else:
            ee = draw_e(nV, law, r_)
        ww = r_.uniform(0, 2 * np.pi, nV)
        gg = (1 + ee * np.sin(ww)) / np.sqrt(1 - ee ** 2)
        wt = (1 + ee * np.sin(ww)) / (1 - ee ** 2) * norm.pdf(np.log(gg), 0.0415, 0.12)
    b_occ = B_B * (1 + ee * np.sin(ww)) / (1 - ee * np.sin(ww))
    vis = np.clip((1 + K_B - b_occ) / (2 * K_B), 0, 1)
    chord = lambda bb: np.sqrt(np.clip((1 + K_B) ** 2 - bb ** 2, 0, None))
    rdur = np.where(vis > 0, chord(b_occ) / chord(B_B) * (1 + ee * np.sin(ww)) / (1 - ee * np.sin(ww)), 1.0)
    dexp = Fc / (1 + Fc) * vis * rec_fn(rdur, rec)
    phase = sec_phase(ee, ww, np.ones(nV, bool)) if exact else 0.5 + 2 / np.pi * ee * np.cos(ww)
    lr, _ = scan_like(phase, dexp, cap)
    LRi = LR if infl == 1.016 else wv * norm.pdf(R_OBS, Rv / 1.016 * infl, np.hypot(R_ERR, 0.04 * Rv / 1.016 * infl))
    return dict(occ_ratio=float(np.average(LRi * lr, weights=wt) / np.average(LRi, weights=wt)))


OUT = dict(npool=N, n_orient=NG, n_vlms=nV, cut_ppm=CUT * 1e6, sigma_tric_ppm=SIG_TRIC * 1e6, recovery=dict(r=RR.tolist(), mean=REC_MEAN.tolist(), min=REC_MIN.tolist()),
           vlms_nature_v3=json.load(open(f"{PROJ}/results/nature_v3_317801367.json"))["VLMS"]["infl1.6_ecc"]["occ_ratio"])
# reproduction checks of the v3.1 settings (first-order phase, no recovery, no cuts)
OUT["check_v31_SEB"] = seb_variant(rec="none", cut=False, bright=False, exact=False)["factor"]
OUT["check_v3_VLMS"] = vlms_variant(rec="none", exact=False, legacy=True)["occ_ratio"]
print("reproduction: SEB v3.1 settings %.3f (pool 0.235) | VLMS nature_v3 settings %.3f (nature_v3 %.3f)" % (
    OUT["check_v31_SEB"], OUT["check_v3_VLMS"], OUT["vlms_nature_v3"]), flush=True)
VARS = {"baseline": {}, "e: MDS17 eta(P)": dict(law="mds17"), "e: uniform": dict(law="uniform"), "e: circular": dict(law="circular"),
        "band ratio 1": dict(band="one"), "no depth-recovery correction": dict(rec="none"), "recovery: worst phase": dict(rec="min"),
        "no TRICERATOPS cuts": dict(cut=False, bright=False), "L_s capped at 1": dict(cap=True), "first-order phase": dict(exact=False),
        "seed 2": dict(seed=7)}
OUT["variants"] = {}
for k, kw in VARS.items():
    sv = seb_variant(**{a: b for a, b in kw.items()})
    vv = vlms_variant(**{a: b for a, b in kw.items() if a in ("law", "band", "rec", "cap", "exact", "seed")})
    OUT["variants"][k] = dict(SEB=sv, VLMS=vv)
    print(f"{k:32s} SEB factor {sv['factor']:.3f} (decomp {np.round(sv['decomposition'], 3).tolist()}, n_eff {sv['n_eff_lcs']:.0f}) "
          f"M1 {np.round(sv['M1_lcs'], 2).tolist()} M2 {np.round(sv['M2_lcs'], 3).tolist()} | VLMS occ ratio {vv['occ_ratio']:.3f}", flush=True)
OUT["vlms_inflation"] = {"vlms_infl0": vlms_variant(infl=1.0)["occ_ratio"], "vlms_infl5": vlms_variant(infl=1.05)["occ_ratio"]}
print("VLMS occultation ratio for radius inflation 0 / 5 %:", OUT["vlms_inflation"], flush=True)
json.dump(OUT, open(f"{PROJ}/results/secfactor_v32_317801367.json", "w"), indent=1)
print("written")
