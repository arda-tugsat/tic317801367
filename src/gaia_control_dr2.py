"""Add Gaia DR2 RUWE (gaiadr2_contrib.ruwe) and DR2 duplicated_source / AEN to the 2032 control stars, so the astrometric
outcome D can be defined identically for the control sample and the forward model (DR3 AEN window, |dmu| window, DR2 RUWE).
Positive control: the target's DR2 RUWE must come back as 1.038.
Input : exo-hunt/fresh/gaia_control_stars.csv (not modified)
Output: exo-hunt/fresh/gaia_control_stars_dr2.csv
"""
import csv
import pyvo

FRESH = "C:/Users/tugsat/AppData/Local/exo-hunt/fresh"
SID = 2991678303464551808
svc = pyvo.dal.TAPService("https://gaia.aip.de/tap")
rows = list(csv.DictReader(open(f"{FRESH}/gaia_control_stars.csv")))
ids = [int(r["source_id"]) for r in rows]
ruwe2, g2 = {}, {}
for j in range(0, len(ids), 400):
    chunk = ",".join(map(str, ids[j:j + 400]))
    t = svc.run_sync(f"select source_id, ruwe from gaiadr2_contrib.ruwe where source_id in ({chunk})").to_table()
    for s, r in zip(t["source_id"], t["ruwe"]):
        ruwe2[int(s)] = float(r)
    t = svc.run_sync(f"select source_id, astrometric_excess_noise, duplicated_source, visibility_periods_used from gaiadr2.gaia_source "
                     f"where source_id in ({chunk})").to_table()
    for s, a, d, v in zip(t["source_id"], t["astrometric_excess_noise"], t["duplicated_source"], t["visibility_periods_used"]):
        g2[int(s)] = (float(a), bool(d), int(v))
assert abs(ruwe2[SID] - 1.038) < 0.002, f"positive control failed: target DR2 RUWE {ruwe2.get(SID)}"
with open(f"{FRESH}/gaia_control_stars_dr2.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(list(rows[0].keys()) + ["ruwe_dr2", "aen_dr2", "dup_dr2", "vis_dr2"])
    n = 0
    for r in rows:
        s = int(r["source_id"])
        if s in ruwe2 and s in g2:
            w.writerow(list(r.values()) + [ruwe2[s], *g2[s]]); n += 1
print(f"DR2 RUWE for {len(ruwe2)} / {len(ids)}; DR2 rows {len(g2)}; written {n}; target DR2 RUWE {ruwe2[SID]:.4f}")
