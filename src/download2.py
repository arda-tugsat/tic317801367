"""Second download wave: union target set (S93-105 multi-sector + S97-108 gap stars),
all of their S93-S108 SPOC 2-min light curves. Idempotent; logs to <data>/download2.log."""
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

DATA = r"C:/Users/tugsat/AppData/Local/exo-hunt"
idx = pd.read_csv(f"{DATA}/targets/lc_index_87_108.csv")
tic = pd.read_csv(f"{DATA}/targets/tic_params_all.csv")
dw = tic[tic.lumclass == "DWARF"]
M = dw[(dw.Teff < 4000) & (dw.rad < 0.65)]
K = dw[(dw.Teff >= 4000) & (dw.Teff < 4800) & (dw.rad < 0.85)]
small = pd.concat([M, K])
first = pd.read_csv(f"{DATA}/targets/selected_targets.csv")
sel = small[(small.n_gap >= 3) | small.ID.isin(first.ID)].copy()
sel["group"] = (sel.Teff < 4000).map({True: "M", False: "K"})
# search order: most gap sectors first, then smallest stars
sel = sel.sort_values(["n_gap", "rad"], ascending=[False, True])
sel.to_csv(f"{DATA}/targets/union_targets.csv", index=False)

jobs = idx[(idx.sector >= 93) & idx.tic.isin(sel.ID)].copy()
order = {t: i for i, t in enumerate(sel.ID)}
jobs["prio"] = jobs.tic.map(order)
jobs = jobs.sort_values(["prio", "sector"])
todo = [r for r in jobs.itertuples()
        if not (os.path.exists(f"{DATA}/lc/s{r.sector:04d}/{r.fname}"))]
print(f"union targets {len(sel)}  files {len(jobs)}  to fetch {len(todo)}", flush=True)


def fetch(row):
    out_dir = f"{DATA}/lc/s{row.sector:04d}"
    os.makedirs(out_dir, exist_ok=True)
    path = f"{out_dir}/{row.fname}"
    if os.path.exists(path) and os.path.getsize(path) > 100_000:
        return "skip"
    err = None
    for attempt in range(5):
        try:
            tmp = path + ".part2"
            with urllib.request.urlopen(row.url, timeout=120) as r, open(tmp, "wb") as f:
                f.write(r.read())
            if os.path.getsize(tmp) < 100_000:
                raise IOError("short file")
            os.replace(tmp, path)
            return "ok"
        except Exception as e:
            err = e
            time.sleep(2 * (attempt + 1))
    return f"fail {row.fname} {err!r}"


t0 = time.time()
done, fails = 0, []
with ThreadPoolExecutor(max_workers=12) as ex:
    futs = [ex.submit(fetch, r) for r in todo]
    for fu in as_completed(futs):
        res = fu.result(); done += 1
        if res.startswith("fail"):
            fails.append(res)
        if done % 250 == 0 or done == len(futs):
            print(f"{done}/{len(futs)}  {(time.time()-t0)/60:.1f} min  fails={len(fails)}", flush=True)
for x in fails:
    print(x)
print("DONE", flush=True)
