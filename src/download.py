"""Bulk-download SPOC 2-min PDCSAP light curves (S93-S105) for the selected target set.

Priority order: M dwarfs first, then late-K. Idempotent (skips complete files), resumable.
Writes progress to <data>/download.log
"""
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

DATA = r"C:/Users/tugsat/AppData/Local/exo-hunt"
idx = pd.read_csv(f"{DATA}/targets/lc_index_87_105.csv")
tic = pd.read_csv(f"{DATA}/targets/tic_multisector_post93.csv")

m = tic[(tic.Teff < 4000) & (tic.rad < 0.65) & (tic.lumclass == "DWARF")].copy()
k = tic[(tic.Teff >= 4000) & (tic.Teff < 4800) & (tic.rad < 0.85) & (tic.lumclass == "DWARF")].copy()
m["group"], k["group"] = "M", "K"
sel = pd.concat([m.sort_values("rad"), k.sort_values("rad")])
sel.to_csv(f"{DATA}/targets/selected_targets.csv", index=False)

jobs = idx[(idx.sector >= 93) & idx.tic.isin(sel.ID)].copy()
order = {t: i for i, t in enumerate(sel.ID)}
jobs["prio"] = jobs.tic.map(order)
jobs = jobs.sort_values(["prio", "sector"])
print(f"targets {len(sel)}  files {len(jobs)}", flush=True)


def fetch(row):
    out_dir = f"{DATA}/lc/s{row.sector:04d}"
    os.makedirs(out_dir, exist_ok=True)
    path = f"{out_dir}/{row.fname}"
    if os.path.exists(path) and os.path.getsize(path) > 100_000:
        return "skip"
    for attempt in range(5):
        try:
            tmp = path + ".part"
            with urllib.request.urlopen(row.url, timeout=120) as r, open(tmp, "wb") as f:
                f.write(r.read())
            if os.path.getsize(tmp) < 100_000:
                raise IOError("short file")
            os.replace(tmp, path)
            return "ok"
        except Exception as e:  # network blips: back off and retry
            err = e
            time.sleep(2 * (attempt + 1))
    return f"fail {row.fname} {err!r}"


t0 = time.time()
done = 0
fails = []
with ThreadPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv) > 1 else 16) as ex:
    futs = [ex.submit(fetch, r) for r in jobs.itertuples()]
    for f in as_completed(futs):
        res = f.result()
        done += 1
        if res.startswith("fail"):
            fails.append(res)
        if done % 250 == 0 or done == len(futs):
            el = time.time() - t0
            print(f"{done}/{len(futs)}  {el/60:.1f} min  fails={len(fails)}", flush=True)
for x in fails:
    print(x)
print("DONE", flush=True)
