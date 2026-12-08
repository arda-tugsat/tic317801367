"""EXPLORATORY (2026-12-04, after the referees' reports on paper v4; NOT pre-registered).

Completeness of the searches for a fourth star for THREE assumed mass distributions of the hypothetical companion, because
the one number of night2_fourth_prior.py (74 %, flat in mass ratio) depends on that assumption (science referee):
  "flat"     flat in mass ratio to the F star, 0.08-1.25 Msun (as before)
  "falling"  number per unit mass ratio falling as 1/q
  "imf"      masses drawn from a stellar initial mass function (Kroupa 2001: dN/dm ~ m^-1.3 below 0.5 Msun, m^-2.3 above)
Everything else is as in night2_fourth_prior.py. The case that B is itself a close pair is NOT covered by any of this.
Output: results/dr4_night3_fourth.json

v2 (second referee round; v1 kept as night3_fourth_v1_extinction_0p24.py): the extinction of a wide companion was the typed
0.24 mag that the paper argues against; it is now the median of the neighbouring F and G stars (night3_extinction.py). The
distance comes from the system file, and the prior for triples is 5/13 exactly (the paper's ratio), not 0.38.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_system as S
PROJ = S.PROJ
R = lambda f: json.load(open(f"{PROJ}/results/{f}"))
acc, wid, syn = R("dr4_night2_accel.json"), R("dr4_night2_gaia_width.json"), R("dr4_night2_synthesis.json")
iso = S.bhac15("BHAC15_iso.GAIA", 3.0); m_iso, G_iso = iso[:, 0], iso[:, -3]; o = np.argsort(m_iso); MGF = syn["abs_G_of_F_star"]
D = 1000.0 / float(R("dr4_night2_system.json")["host"]["corr"]["parallax_mas"][2]); AG = float(R("dr4_night3_extinction.json")["at_the_star/corr"]["A_G_median"])
dG_of = lambda m: np.interp(m, m_iso[o], G_iso[o]) - MGF


def draw_mass(law, n, rng):
    if law == "flat":
        return rng.uniform(0.08, 1.25, n)
    if law == "falling":                                   # dN/dm ~ 1/m: log-uniform
        return np.exp(rng.uniform(np.log(0.08), np.log(1.25), n))
    g = np.linspace(0.08, 1.25, 4000); pdf = np.where(g < 0.5, (g / 0.5) ** -1.3, (g / 0.5) ** -2.3); cdf = np.cumsum(pdf); cdf /= cdf[-1]
    return np.interp(rng.random(n), cdf, g)


out = {}
for law in ("flat", "falling", "imf"):
    rng = np.random.default_rng(11); n = 400000
    a = 10 ** rng.normal(np.log10(55.0), 1.52, n); keep = (a > 7) & (a < 20000); a = a[keep]
    m = draw_mass(law, len(a), rng); s = a * np.sqrt(1 - rng.uniform(-1, 1, len(a)) ** 2); dG = dG_of(m)
    ra, ma = np.array(acc["mass_limit_95"]["r_au"]), np.array(acc["mass_limit_95"]["m4_Msun"])
    d_acc = (a <= ra.max()) & (m > np.interp(a, ra, ma))
    sm = s / D * 1000.0; f = 10 ** (-0.4 * dG)
    d_wid = (sm >= 15) & (sm <= 90) & (f / (1 + f) ** 2 * sm ** 2 > wid["fs2_limit_mas2_99p7"])
    Lm = syn["fourth_star_image_limits"]; rho = np.array([x["rho_mas"] for x in Lm]); dgl = np.array([x["delta_G"] for x in Lm]); oo = np.argsort(rho)
    d_img = (sm >= rho.min()) & (sm <= rho.max()) & (dG < np.interp(sm, rho[oo], dgl[oo]))
    Gapp = MGF + dG + 5 * np.log10(D / 10) + AG
    d_cat = (sm > 2000) & (sm <= 30000) & (Gapp < 20.0)
    det = d_acc | d_wid | d_img | d_cat; c = float(det.mean())
    out[law] = dict(n=int(len(a)), completeness=c, median_mass=float(np.median(m)), hidden_median_mass=float(np.median(m[~det])), hidden_median_sep_au=float(np.median(a[~det])),
                    P_hidden={str(p): float(p * (1 - c) / (p * (1 - c) + 1 - p)) for p in (0.15, 0.25, 5 / 13)}, distance_pc=D, A_G=AG)
    print(f"{law:8s}: median mass {np.median(m):.2f} Msun; found by at least one search {100 * c:.1f} %; hidden ones: median {np.median(m[~det]):.2f} Msun at {np.median(a[~det]):.0f} au; "
          + "; ".join(f"prior {p:.2f} -> hidden fourth star {100 * v:.1f} %" for p, v in ((float(k), v) for k, v in out[law]["P_hidden"].items())))
json.dump(out, open(f"{PROJ}/results/dr4_night3_fourth.json", "w"), indent=1)
