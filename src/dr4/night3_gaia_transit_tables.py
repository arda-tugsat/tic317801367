"""EXPLORATORY (2026-12-04, NOT pre-registered). Is TIC 317801367 in the transit tables of the Gaia DR4 archive? With a positive control per table."""

import sys, json
sys.path.insert(0, "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/src/dr4")
import live_tools as T
SID = 2991678303464551808
t, url = T.tap_retry("SELECT table_name FROM tap_schema.tables WHERE schema_name = 'gaiadr4' AND (table_name LIKE '%transit%' OR table_name LIKE '%planet%' OR table_name LIKE '%exoplanet%')", "dr4_transit_tables", tries=6, base=5.0, timeout=120)
names = [str(x) for x in t["table_name"]]; print("tables:", names, flush=True)
out = {"tables": names, "checks": {}}
for n in names:
    if "transit" not in n and "planet" not in n: continue
    try:
        ntot = -1
        cols, _ = T.tap_retry(f"SELECT column_name FROM tap_schema.columns WHERE table_name = '{n}'", "cols_" + n.split(".")[-1], tries=5, base=5.0, timeout=120)
        cl = [str(x) for x in cols["column_name"]]
        if "source_id" not in cl:
            out["checks"][n] = dict(n_rows=ntot, has_source_id=False); print(n, ntot, "no source_id column"); continue
        h, _ = T.tap_retry(f"SELECT * FROM {n} WHERE source_id = {SID}", "hit_" + n.split(".")[-1], tries=5, base=5.0, timeout=120)
        ctl, _ = T.tap_retry(f"SELECT TOP 1 source_id FROM {n}", "ctl_" + n.split(".")[-1], tries=5, base=5.0, timeout=120)
        sid0 = int(ctl["source_id"][0]); pc_, _ = T.tap_retry(f"SELECT COUNT(*) AS n FROM {n} WHERE source_id = {sid0}", "pos_" + n.split(".")[-1], tries=5, base=5.0, timeout=120)
        out["checks"][n] = dict(n_rows=ntot, target_rows=int(len(h)), positive_control_source=sid0, positive_control_rows=int(pc_["n"][0]), columns=cl[:40])
        print(n, "rows", ntot, "| target rows", len(h), "| positive control", sid0, "->", int(pc_["n"][0]), flush=True)
        if len(h): print({k: str(h[k][0]) for k in h.colnames})
    except Exception as e:
        out["checks"][n] = dict(error=repr(e)[:300]); print(n, "ERR", repr(e)[:300])
json.dump(out, open("C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/results/dr4_night3_gaia_transit_tables.json", "w"), indent=1)
