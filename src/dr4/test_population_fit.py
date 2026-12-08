"""Offline test of population_dr4.step_fit with fake DataLink files: 3 'planets' (K ~ 0), 3 'EBs' (K = 25 km/s),
3 'candidates' (K = 8 km/s). Checks: planets z ~ 0, EBs lnLR_star >> 0, file loading + time conversion + merge work."""
import os, sys, shutil
import numpy as np
import pandas as pd
from astropy.table import Table
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import population_dr4 as pop

OUT = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/test_population"
shutil.rmtree(OUT, ignore_errors=True); os.makedirs(os.path.join(OUT, "pop_rv", "batch_000"))
s = pd.read_csv(pop.SAMPLE)
pick = pd.concat([s[s.category == c].head(3) for c in ("planet", "false_positive", "candidate")])
rng = np.random.default_rng(5)
maps, n = [], 0
for _, r in pick.iterrows():
    dr4 = 9000000000000000000 + n; n += 1
    maps.append(dict(dr3=int(r.source_id), dr4=dr4, angular_distance=0.01, magnitude_difference=0.0, probable_match=True))
    K = {"planet": 0.05, "false_positive": 25.0, "candidate": 8.0}[r.category]
    T0 = float(r["Epoch (BJD)"]); T0 = T0 + 2457000.0 if T0 < 2e6 else T0
    tt = np.sort(rng.uniform(2456900, 2458860, 60))           # BJD_TDB-ish
    v = 10 - K * np.sin(2 * np.pi * (tt - T0) / float(r["Period (days)"])) + rng.normal(0, 3.0, len(tt))
    Table(dict(source_id=np.full(len(tt), dr4, np.int64), obs_time_rv=tt - 2455197.5, radial_velocity=v,
               radial_velocity_error=np.full(len(tt), 3.0), rv_validity_flag=np.ones(len(tt), bool))).write(
        os.path.join(OUT, "pop_rv", "batch_000", f"{dr4}.xml"), format="votable")
pd.DataFrame(maps).to_csv(os.path.join(OUT, "pop_map.csv"), index=False)
df = pop.step_fit(OUT)
print(df[["TOI", "category", "P", "K", "sK", "z", "lnLR_star"]].round(2).to_string())
ok = (df[df.category == "planet"].z.abs() < 3).all() and (df[df.category == "false_positive"].lnLR_star > 3).all()
print("ACCEPTANCE:", "PASS" if ok else "FAIL")
