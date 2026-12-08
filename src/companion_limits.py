"""What can the Gaia DR3 astrometric excess (RUWE 1.758, AEN 0.133 mas @ 22 sigma) say about a companion to TIC 317801367?

Photocentre orbit semi-major axis alpha = a_rel * (f_m - beta), f_m = M2/(M1+M2), beta = L2/(L1+L2) in G.
We bracket alpha between AEN and sqrt(2)*AEN (the excess noise is roughly the rms of the per-transit residual
for a circular orbit; its exact relation depends on orientation and scan law). Orbital periods 0.3-10 yr
(periods >~ 2x the 34-month DR3 baseline are partly absorbed into proper motion, so constraints there are weak).
Also: (1) planet b itself: wobble it can make; (2) the SEB scenario: a bound eclipsing pair bright enough to
make a 1.15 % flat-bottomed eclipse must contribute >= 1.15 % of the light -> which mass, and the wobble it
would cause at P = 0.3-10 yr. Mass-luminosity / G-band flux ratio: main-sequence mass -> Teff, R from
Pecaut & Mamajek-style table (embedded), blackbody through Gaia G (approximate, 330-1050 nm box).
"""
import json

import numpy as np

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
AEN, PLX, M1, R1, T1 = 0.132986, 1.341419, 1.29, 1.30, 6490.0
MJ = 9.546e-4
# main-sequence (M, R, Teff) for M/K dwarfs (Pecaut & Mamajek 2013 table, v2022; rounded)
MS = np.array([[0.08, 0.10, 2650], [0.10, 0.12, 2800], [0.14, 0.17, 3000], [0.18, 0.21, 3100], [0.23, 0.25, 3200],
               [0.30, 0.31, 3350], [0.37, 0.37, 3450], [0.44, 0.44, 3550], [0.50, 0.50, 3700], [0.57, 0.56, 3850],
               [0.64, 0.63, 4000], [0.70, 0.68, 4200], [0.75, 0.72, 4450], [0.80, 0.76, 4650], [0.85, 0.80, 4950]])
lam = np.linspace(330e-9, 1050e-9, 400)


def bb(T):
    return 1 / lam ** 5 / (np.exp(1.4388e-2 / (lam * T)) - 1)


def frac_G(M2):
    if M2 < 0.08:
        return 0.0
    R2 = np.interp(M2, MS[:, 0], MS[:, 1]); T2 = np.interp(M2, MS[:, 0], MS[:, 2])
    L2 = R2 ** 2 * np.trapz(bb(T2), lam); L1 = R1 ** 2 * np.trapz(bb(T1), lam)
    return L2 / (L1 + L2)


def frac_T(M2):  # TESS band 600-1000 nm
    if M2 < 0.08:
        return 0.0
    m = (lam > 600e-9) & (lam < 1000e-9)
    R2 = np.interp(M2, MS[:, 0], MS[:, 1]); T2 = np.interp(M2, MS[:, 0], MS[:, 2])
    L2 = R2 ** 2 * np.trapz(bb(T2)[m], lam[m]); L1 = R1 ** 2 * np.trapz(bb(T1)[m], lam[m])
    return L2 / (L1 + L2)


def alpha_mas(M2, P_yr, lum=True):
    a = ((M1 + M2) * P_yr ** 2) ** (1 / 3)  # AU
    beta = frac_G(M2) if lum else 0.0
    return a * (M2 / (M1 + M2) - beta) * PLX


out = {"AEN_mas": AEN, "RUWE": 1.7576, "plx": PLX}
# planet b's own wobble
for mp in (1, 13, 80):
    a = ((M1 + mp * MJ) * (11.6245 / 365.25) ** 2) ** (1 / 3)
    out[f"alpha_b_{mp}MJ_uas"] = a * (mp * MJ / (M1 + mp * MJ)) * PLX * 1000
print("wobble from the 11.6-d transiting body itself:",
      {k: round(v, 2) for k, v in out.items() if k.startswith("alpha_b")}, "micro-arcsec -> cannot explain 133 uas")
# companion mass that reproduces AEN vs period
Ms = np.concatenate([np.linspace(0.005, 0.08, 300), np.linspace(0.0801, 1.2, 600)])
rows = []
for P in (0.3, 0.5, 1, 2, 3, 5, 10):
    sols = {}
    for lbl, target in (("alpha=AEN", AEN), ("alpha=sqrt2*AEN", np.sqrt(2) * AEN)):
        al = np.array([alpha_mas(m, P) for m in Ms])
        # first crossing
        i = np.where(al >= target)[0]
        sols[lbl] = float(Ms[i[0]]) if len(i) else None
    rows.append(dict(P_yr=P, **{k: v for k, v in sols.items()}))
    s = {k: (f"{v:.3f} Msun = {v/MJ:5.0f} MJ" if v else "none") for k, v in sols.items()}
    print(f"P = {P:4.1f} yr: companion mass for alpha = AEN: {s['alpha=AEN']:>24s} | alpha = sqrt2 AEN: {s['alpha=sqrt2*AEN']}")
out["mass_vs_period"] = rows
# SEB scenario: companion must hold >= depth of the light in TESS band (total eclipse of the companion)
depth = 0.01153
mseb = None
for m in np.linspace(0.08, 1.2, 2000):
    if frac_T(m) >= depth:
        mseb = float(m); break
print(f"\nSEB: a bound eclipsing star must give >= {depth*100:.2f}% of the TESS-band light -> M >= {mseb:.2f} Msun"
      f" (G-band fraction {frac_G(mseb)*100:.1f}%); an equal-mass eclipsing pair -> 2 x {mseb:.2f} Msun is the minimum")
seb = []
for P in (0.3, 0.5, 1, 2, 3, 5, 10, 20, 50):
    # treat the eclipsing pair as a single dark-ish point mass of 2*mseb with the pair's light
    M2 = 2 * mseb
    a = ((M1 + M2) * P ** 2) ** (1 / 3)
    beta = 2 * frac_G(mseb) / (1 + frac_G(mseb))
    al = a * (M2 / (M1 + M2) - beta) * PLX
    seb.append(dict(P_yr=P, a_AU=a, sep_arcsec=a * PLX / 1000, alpha_mas=al))
    print(f"   SEB pair at P = {P:5.1f} yr: a = {a:5.2f} AU = {a*PLX/1000*1000:6.1f} mas separation -> photocentre wobble {al:6.3f} mas"
          f" ({al/AEN:5.1f} x the observed AEN)")
out["SEB_min_mass"] = mseb; out["SEB_wobble"] = seb
json.dump(out, open(f"{PROJ}/results/companion_limits_317801367.json", "w"), indent=1)
print("saved")
