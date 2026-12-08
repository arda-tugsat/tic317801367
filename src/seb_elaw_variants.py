"""Sensitivity of the eclipsing-pair secondary-eclipse factor to the inner-pair eccentricity law (paper v3.1).
Evaluates scenario_v31's seb_lc on a pool of TRICERATOPS-prior pairs for each law and writes
results/seb_elaw_variants_317801367.json (sec_factor, light-curve-weighted rate, pair masses, n_eff)."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "scenario_v31.py"), encoding="utf-8").read()
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
g = dict(np=np, json=json, os=os, PROJ=PROJ, rng=np.random.default_rng(5), P_B=11.6245054, FRESH="C:/Users/tugsat/AppData/Local/exo-hunt/fresh")
exec(src[src.index("def bhac15(age_gyr):"):src.index("AGE_ISO, ISO = bhac15(2.0)")], g)
exec("AGE_ISO, ISO = bhac15(2.0)\niso_interp = lambda key, M: np.interp(M, ISO['M'], ISO[key])", g)
G = json.load(open(f"{PROJ}/results/gaia_checks_317801367.json")); s3 = G["dr3_star"]
g["M_RP_F"] = s3["phot_rp_mean_mag"] - 5 * np.log10(725 / 10) - 0.17
exec(src[src.index("# ---------------------------------------------------------------- v3.1: light-curve likelihood"):src.index("\ndef pair_prior(nn):")], g)
from triceratops.priors import sample_q, sample_q_companion  # noqa: E402

rng = g["rng"]; N = int(os.environ.get("NPOOL", "3000000")); M_F = 1.29
M1 = sample_q_companion(rng.random(N), M_F) * M_F
M2 = np.empty(N); x = rng.random(N); kb = np.round(M1, 2)
for m in np.unique(kb):
    s = kb == m; M2[s] = sample_q(x[s], float(m)) * M1[s]
RATE = g["F1_MDS"](M1) * g["Kq_close"](M1)
OUT = {}
for law in ("tric", "mds17", "uniform", "circular"):
    os.environ["SV3_ELAW"] = law
    Lc, Ls, Ds, _, _ = g["seb_lc"](M1, M2, ng=12)
    wq = lambda v, w: np.interp([0.16, 0.5, 0.84], np.cumsum(w[np.argsort(v)]) / w.sum(), np.sort(v)).tolist()
    OUT[law] = dict(sec_factor=float(Ls.sum() / Lc.sum()), mean_Llc=float(Lc.mean()), n_eff_lc=float(Lc.sum() ** 2 / (Lc ** 2).sum()),
                    n_eff_lcs=float(Ls.sum() ** 2 / (Ls ** 2).sum()), rate_lc=float(np.average(RATE, weights=Lc)), rate_lcs=float(np.average(RATE, weights=Ls)),
                    M1_lc=wq(M1, Lc), M2_lc=wq(M2, Lc), dsec_ppm=wq(np.nan_to_num(Ds) * 1e6, Lc))
    print(law, json.dumps(OUT[law]), flush=True)
json.dump(OUT, open(f"{PROJ}/results/seb_elaw_variants_317801367.json", "w"), indent=1)
