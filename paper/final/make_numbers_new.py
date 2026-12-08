"""Macros that only the final paper prints (paper/final/numbers_new.tex), each computed here from a result file.

  - the chance that a spurious spectroscopic orbit falls as close to the TESS period as the catalogue orbit does
    (catalogue row: C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live/tab_nss_two_body_orbit.ecsv, read-only);
  - the density that the F star and Ab predict for the transit fit (results/final_alternatives_qfix.json);
  - the transit fits with free limb darkening (results/final_fitF_ld_{free,prior}_long.json);
  - the depth in the TGLC light curve of Sector 6 (results/final_tglc_depth.json);
  - the dilution with the TESS PRF and the catalogued neighbours (results/final_prf_dilution.json,
    final_fitF_prf_{stored,prf_blur,gauss_scene}.json, final_prf_depth_consistency.json).
The 45 000-step fits are required, and each must be at least 50 autocorrelation times long after the burn-in; "--draft" uses the
15 000-step fits instead and marks numbers_new.tex as a draft.
Run: python -I paper/final/make_numbers_new.py [--draft]
"""
import json
import sys

import numpy as np
from astropy.table import Table

PROJ = "C:/Users/tugsat/Documents/Claude/projects/exoplanet-hunt"
LIVE = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live"
DRAFT = "--draft" in sys.argv
MAC = {}


def M(k, v):
    MAC[k] = v


# ---- (1) period match of the catalogue's spectroscopic orbit
t = Table.read(f"{LIVE}/tab_nss_two_body_orbit.ecsv")
sb = [r for r in t if abs(float(r["period"]) - 11.6) < 0.1]
assert len(sb) == 1
P_sb, eP_sb, P_tess = float(sb[0]["period"]), float(sb[0]["period_error"]), 11.6245058
dP = abs(P_sb - P_tess)
w = 2 * dP / P_tess                                   # width in ln P of the window |P - P_tess| <= dP
p_narrow, p_wide = w / np.log(100 / 1), w / np.log(2000 / 0.2)
assert abs(dP / eP_sb - 1.99) < 0.01


def sci(x):
    e = int(np.floor(np.log10(x)))
    return f"{x / 10 ** e:.0f}\\times10^{{{e}}}"


M("nSBdP", f"{dP:.3f}"); M("nSBpNarrow", f"${sci(p_narrow)}$"); M("nSBpWide", f"${sci(p_wide)}$")
sbout = dict(P_sb=P_sb, P_sb_err=eP_sb, P_tess=P_tess, dP=dP, z=dP / eP_sb, window_lnP=w, p_loguniform_1_100=p_narrow, p_loguniform_0p2_2000=p_wide)

# ---- (2) density predicted for the transit fit by the F star and Ab
q = json.load(open(f"{PROJ}/results/final_alternatives_qfix.json"))["qfix"]["branches"]["corr"]
M("nRhoPredHzero", f"{q['rho_pred_H0']:.2f}")

# ---- (3) limb darkening free
ad = json.load(open(f"{PROJ}/results/fitF_317801367.json"))
pm = lambda v, n: f"{v[1]:.{n}f}^{{+{v[2] - v[1]:.{n}f}}}_{{-{v[1] - v[0]:.{n}f}}}"
LD = {}
for mode, tag in (("free", "Free"), ("prior", "Prior")):
    fn = f"{PROJ}/results/final_fitF_ld_{mode}{'' if DRAFT else '_long'}.json"
    r = json.load(open(fn))
    LD[mode] = dict(file=fn.split("/")[-1], n_steps=r["n_steps"], discard=r["discard"], tau_max=max(r["autocorr"]),
                    chain_over_tau=(r["n_steps"] - r["discard"]) / max(r["autocorr"]))
    if not DRAFT:
        assert LD[mode]["chain_over_tau"] >= 50, f"{mode}: chain shorter than 50 autocorrelation times ({LD[mode]['chain_over_tau']:.1f})"
    M(f"nLD{tag}K", pm(r["k"], 4)); M(f"nLD{tag}B", pm(r["b"], 2)); M(f"nLD{tag}Rho", pm(r["rho_star_fit"], 2)); M(f"nLD{tag}Tdur", pm(r["T14_h"], 2))
    M(f"nLD{tag}Uone", pm(r["u1"], 2)); M(f"nLD{tag}Utwo", pm(r["u2"], 2))
    dk = 100 * (r["k"][1] / ad["k"][1] - 1)
    M(f"nLD{tag}Kpct", f"${dk:+.1f}$\\%")
    LD[mode].update(k=r["k"], b=r["b"], dk_pct=dk, dk_over_sigma_adopted=(r["k"][1] - ad["k"][1]) / ((ad["k"][2] - ad["k"][0]) / 2))

M("nLDChainMin", f"{min(d_['chain_over_tau'] for d_ in LD.values()):.0f}")

# ---- (3b) the H1 factor with free limb darkening, and the light-conserving H2 solution after the density fix
v = json.load(open(f"{PROJ}/results/final_density_ld_variant.json"))
assert v["branches"]["corr"]["free"]["ld"][0] == json.load(open(f"{PROJ}/results/final_fitF_ld_free{'' if DRAFT else '_long'}.json"))["u1"][1] or DRAFT, \
    "final_density_ld_variant.json was computed from another free-limb-darkening chain: rerun src/final/density_ld_variant.py"
M("nLDFreeLRhone", f"{v['branches']['corr']['free']['LR_K_k_rho']:.2f}"); M("nLDPriorLRhone", f"{v['branches']['corr']['prior']['LR_K_k_rho']:.2f}")
M("nLDFreePbright", f"{100 * v['branches']['corr']['free']['P_H1_adopted_choices']:.1f}\\%")
M("nLDFreePbrightRaw", f"{100 * v['branches']['raw']['free']['P_H1_adopted_choices']:.1f}\\%")
M("nHtwoLCPfix", f"{100 * v['H2_light_conserving']['P_without_colour']:.1f}\\%")

# ---- (4) TGLC depth, Sector 6
tg = json.load(open(f"{PROJ}/results/final_tglc_depth.json"))
M("nTglcScale", f"{tg['depth_scale']:.2f}"); M("nTglcScaleErr", f"{tg['depth_scale_err']:.2f}")
M("nTglcZ", f"{abs(tg['depth_scale'] - 1) / tg['depth_scale_err']:.1f}")
M("nTglcKprec", f"{100 * tg['depth_scale_err'] / 2:.0f}\\%")          # a depth error s corresponds to about s/2 in k

# ---- (5) dilution with the TESS PRF and the catalogued neighbours (src/final/prf_dilution.py, fit_fstar_prf.py,
#          prf_depth_consistency.py); the control run with the stored shares must reproduce the adopted fit
dil = json.load(open(f"{PROJ}/results/final_prf_dilution.json"))["sectors"]
PRF = {}
for var in ("stored", "prf_blur", "gauss_scene"):
    r = json.load(open(f"{PROJ}/results/final_fitF_prf_{var}.json"))
    PRF[var] = dict(k=r["k"], chain_over_tau=(r["n_steps"] - r["discard"]) / max(r["autocorr"]))
    assert PRF[var]["chain_over_tau"] >= 50, f"{var}: chain shorter than 50 autocorrelation times"
assert abs(PRF["stored"]["k"][1] / ad["k"][1] - 1) < 0.005, "control run does not reproduce the adopted radius ratio"
dk_prf = 100 * (PRF["prf_blur"]["k"][1] / PRF["stored"]["k"][1] - 1)
dk_gsc = 100 * (PRF["gauss_scene"]["k"][1] / PRF["stored"]["k"][1] - 1)
dc = json.load(open(f"{PROJ}/results/final_prf_depth_consistency.json"))["sets"]
ssr_ratio = [dil[s]["gauss"]["ssr"] / dil[s]["prf_blur"]["ssr"] for s in dil]
rat = [dil[s]["prf_blur"]["ratio_B_A"] for s in dil]
M("nPrfKpct", f"{dk_prf:.1f}\\%"); M("nPrfGaussKpct", f"{dk_gsc:.1f}\\%")
M("nPrfChiNew", f"{dc['prf_blur']['chi2']:.1f}"); M("nPrfChiOld", f"{dc['stored']['chi2']:.1f}")
M("nPrfSsrLo", f"{min(ssr_ratio):.0f}"); M("nPrfSsrHi", f"{max(ssr_ratio):.0f}")
M("nPrfRatioLo", f"{min(rat):.1f}"); M("nPrfRatioHi", f"{max(rat):.1f}")
M("nPrfRatioCat", f"{dil['6']['tmag_ratio_B_A']:.2f}")
PRF.update(dk_pct_prf=dk_prf, dk_pct_gauss_scene=dk_gsc, ssr_ratio=ssr_ratio, ratio_B_A=rat)

# ---- write
with open(f"{PROJ}/paper/final/numbers_new.tex", "w", encoding="utf-8", newline="\n") as fh:
    fh.write("% written by paper/final/make_numbers_new.py; do not edit" + (" (DRAFT: 15 000-step limb-darkening fits)" if DRAFT else "") + "\n")
    for k, v in MAC.items():
        fh.write("\\newcommand{\\" + k + "}{" + v + "}\n")
json.dump(dict(draft=DRAFT, sb1=sbout, limb_darkening=LD, tglc=tg, prf=PRF, macros=MAC), open(f"{PROJ}/results/final_new_numbers.json", "w"), indent=1)
for k, v in MAC.items():
    print(f"{k} = {v}")
print("limb darkening:", {m_: (d_["file"], round(d_["chain_over_tau"], 1), round(d_["dk_over_sigma_adopted"], 2)) for m_, d_ in LD.items()}, "| DRAFT" if DRAFT else "")
