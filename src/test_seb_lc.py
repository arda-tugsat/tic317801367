"""Unit tests for the v3.1 SEB light-curve likelihood (scenario_v31.py): extracts the block between the v3.1 marker and
'def seb_terms' and executes it with the globals it needs."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "scenario_v31.py"), encoding="utf-8").read()
a = src.index("# ---------------------------------------------------------------- v3.1: light-curve likelihood")
b = src.index("\ndef pair_prior(nn):")   # end of the light-curve block (seb_terms moved below pair_prior in v3.1)
FRESH = "C:/Users/tugsat/AppData/Local/exo-hunt/fresh"
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
# globals the block needs, built exactly as in scenario_v3/v31
g = dict(np=np, json=json, os=os, PROJ=PROJ, rng=np.random.default_rng(1), P_B=11.6245054)
exec(src[src.index("def bhac15(age_gyr):"):src.index("AGE_ISO, ISO = bhac15(2.0)")], g)
g["FRESH"] = FRESH
exec("AGE_ISO, ISO = bhac15(2.0)\niso_interp = lambda key, M: np.interp(M, ISO['M'], ISO[key])", g)
G = json.load(open(f"{PROJ}/results/gaia_checks_317801367.json")); s3 = G["dr3_star"]
g["M_RP_F"] = s3["phot_rp_mean_mag"] - 5 * np.log10(725 / 10) - 0.17
exec(src[a:b], g)
ov = g["overlap"]
print("overlap tests:", np.allclose(ov(1, 0.1, 0.0), np.pi * 0.01), np.isclose(ov(1, 1, 2.0), 0), np.isclose(ov(1, 1, 0.0), np.pi),
      np.isclose(ov(1, 0.5, 0.7), ov(0.5, 1, 0.7)), "half-lens", np.isclose(ov(1, 1, 1.0), 2 * np.pi / 3 - np.sqrt(3) / 2))
M1 = np.array([1.068, 0.90, 1.20, 0.80, 1.00]); M2 = np.array([0.172, 0.58, 0.12, 0.10, 0.25])
g["rng"] = np.random.default_rng(7)
Llc, Llcs, dsec, F1t, F2t = g["seb_lc"](M1, M2, ng=4000)
iso = g["iso_interp"]
for i in range(len(M1)):
    print(f"pair {M1[i]:.3f}+{M2[i]:.3f}: R {iso('R', M1[i]):.3f}/{iso('R', M2[i]):.3f} Rsun, Teff {iso('Teff', M1[i]):.0f}/{iso('Teff', M2[i]):.0f} K, "
          f"F(TESS)/F_F {F1t[i]:.4f}/{F2t[i]:.5f} | L_lc {Llc[i]:.3e}  L_lc*sec {Llcs[i]:.3e}  sec factor {Llcs[i]/max(Llc[i],1e-300):.3f}  "
          f"<d_sec> {dsec[i]*1e6:.0f} ppm")
# analytic check for the first pair, circular orbit: secondary/primary depth ratio = surface-brightness ratio when the eclipser
# is fully inside the disc of the eclipsed star (annular primary, total secondary)
R1, R2 = iso("R", M1[0]), iso("R", M2[0])
sb = (F2t[0] / R2 ** 2) / (F1t[0] / R1 ** 2)
print(f"surface-brightness ratio of pair 1 in TESS: {sb:.4f}; secondary implied for a 1.153% primary: {sb*0.01153*1e6:.0f} ppm")
