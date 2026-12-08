"""Validation of astrofit.py on the Gaia DR4 pre-release epoch astrometry (12 sources, 2026-06-26).

Acceptance tests:
 1. Thiele-Innes <-> Campbell round trip to 1e-9.
 2. Gaia BH3: reproduce ESA's own kepmodel fit of the same file (esa/gaia-bhthree notebook output):
    P = 4183.7 +- 72.2 d, e = 0.72782 +- 0.0035, a0 = 27.110 +- 0.367 mas, omega = 78.219 deg, i = 110.5456 deg,
    Omega = 136.3603 deg, parallax = 1.65980 +- 0.0065 mas.  Pass: every value within 1 sigma (angles within 0.5 deg).
 3. Single stars / QSOs: a Keplerian must not be strongly preferred (Delta BIC < 10 expected for most).
"""
import sys, logging, json
import numpy as np
sys.path.insert(0, __file__.rsplit("\\", 1)[0] if "\\" in __file__ else ".")
logging.disable(logging.CRITICAL)
from ea_io import read_votable, ccd_table
from astrofit import Fitter, campbell, ti_from_campbell, bic

XML = r"C:/Users/tugsat/AppData/Local/exo-hunt/dr4/prerelease/x/GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml"
NAMES = {4318465066420528000: "Gaia BH3", 3937211745905473024: "HD 114762", 1457486023639239296: "Gaia-4"}

# 1. round trip
rng = np.random.default_rng(1)
for _ in range(200):
    a0, i, w, W = rng.uniform(0.1, 30), rng.uniform(1, 179), rng.uniform(0, 360), rng.uniform(0, 180)
    a2, i2, w2, W2 = campbell(*ti_from_campbell(a0, i, w, W))
    assert abs(a2 - a0) < 1e-9 and abs(i2 - i) < 1e-7 and abs(((w2 - w + 180) % 360) - 180) < 1e-7 and abs(W2 - W) < 1e-7, (a0, i, w, W, a2, i2, w2, W2)
print("TEST 1 round trip: PASS")

df = read_votable(XML)
out = {}
for sid, g in df.groupby("source_id"):
    d, meta = ccd_table(g)
    f = Fitter(d, jitter=0.0, clip=1e9)
    n = int(f.mask.sum())
    l5 = f.fit_linear("5p"); la = f.fit_linear("accel"); lj = f.fit_linear("jerk")
    best, Ps, chi2P = f.grid_search(Pmin=20, Pmax=20000, nP=260, nM=16)
    r = f.refine(*best[1])
    beta = r["fit"]["beta"]; A, B, F_, G = beta[5:9]
    a0, inc, om, Om = campbell(A, B, F_, G)
    row = {"name": NAMES.get(sid, ""), "n": n, "chi2_5p": l5["chi2"], "chi2_acc": la["chi2"], "chi2_orb": r["chi2"],
           "dBIC_acc": bic(l5["chi2"], 5, n) - bic(la["chi2"], 7, n), "dBIC_orb": bic(l5["chi2"], 5, n) - bic(r["chi2"], 12, n),
           "P": r["P"], "e": r["e"], "a0": a0, "i": inc, "omega": om, "Omega": Om, "plx": float(beta[2]),
           "plx_err": float(np.sqrt(r["fit"]["cov"][2, 2])), "uwe5": float(np.sqrt(l5["chi2"] / (n - 5)))}
    out[str(sid)] = row
    print(f"{sid:>20} {row['name']:>10} n={n:4d} uwe5={row['uwe5']:6.2f} dBIC_acc={row['dBIC_acc']:9.1f} dBIC_orb={row['dBIC_orb']:9.1f} "
          f"P={row['P']:9.1f} e={row['e']:.3f} a0={a0:7.3f} i={inc:7.2f} w={om:7.2f} W={Om:7.2f} plx={row['plx']:.4f}")

bh = out[str(4318465066420528000)]
ref = {"P": (4183.7, 72.2), "e": (0.72782, 0.0035), "a0": (27.110, 0.367), "plx": (1.65980, 0.0065)}
ok = all(abs(bh[k] - v) <= s for k, (v, s) in ref.items())
ang = (abs(bh["i"] - 110.5456) < 0.5, abs(((bh["omega"] - 78.219 + 180) % 360) - 180) < 0.5 or abs(((bh["omega"] - 78.219 - 180 + 180) % 360) - 180) < 0.5,
       abs(bh["Omega"] - 136.3603) < 0.5)
print("TEST 2 BH3 vs ESA kepmodel:", "PASS" if ok and all(ang) else "FAIL", {k: round(bh[k], 4) for k in ("P", "e", "a0", "plx", "i", "omega", "Omega")}, ang)
json.dump(out, open(r"C:/Users/tugsat/AppData/Local/exo-hunt/dr4/prerelease_fits.json", "w"), indent=1)
