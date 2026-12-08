"""Pass 3 ('S105-S108 frontier'): every 2-min dwarf target with >= 2 sectors in S105-S108
(data newer than the eumemic full-sky search, which used Sectors 1-104), all of its S97-S108 light curves.
Targets sorted by stellar radius (small first). Writes targets/frontier_targets.csv and download3.log.
"""
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from astroquery.mast import Catalogs

DATA = r"C:/Users/tugsat/AppData/Local/exo-hunt"
idx = pd.read_csv(f"{DATA}/targets/lc_index_87_108.csv")
late = idx[idx.sector >= 105].groupby("tic").sector.nunique()
tics = late[late >= 2].index.astype(np.int64)
have = pd.read_csv(f"{DATA}/targets/tic_params_all.csv")
need = [int(t) for t in tics if t not in set(have.ID)]
print(f"frontier stars {len(tics)}; TIC params needed for {len(need)}", flush=True)
parts = [have]
for i in range(0, len(need), 2000):
    for a in range(3):
        try:
            r = Catalogs.query_criteria(catalog="Tic", ID=need[i:i + 2000]); break
        except Exception as ex:
            print("retry", ex, flush=True); time.sleep(5)
    parts.append(r[["ID", "GAIA", "ra", "dec", "Tmag", "Teff", "logg", "rad", "mass", "rho", "lumclass", "d",
                    "contratio"]].to_pandas())
tic = pd.concat(parts)
tic["ID"] = tic.ID.astype(np.int64)
tic = tic.drop_duplicates("ID")
tic.to_csv(f"{DATA}/targets/tic_params_all2.csv", index=False)
sel = tic[tic.ID.isin(tics) & (tic.lumclass == "DWARF") & (tic.rad > 0.08) & (tic.rad < 1.5)].copy()
sel["n_late"] = sel.ID.map(late)
sel = sel.sort_values("rad")
sel.to_csv(f"{DATA}/targets/frontier_targets.csv", index=False)
jobs = idx[(idx.sector >= 97) & idx.tic.isin(sel.ID)].copy()
order = {t: i for i, t in enumerate(sel.ID)}
jobs["prio"] = jobs.tic.map(order)
jobs = jobs.sort_values(["prio", "sector"])
todo = [r for r in jobs.itertuples() if not os.path.exists(f"{DATA}/lc/s{r.sector:04d}/{r.fname}")]
print(f"frontier dwarfs {len(sel)}  files {len(jobs)}  to fetch {len(todo)}", flush=True)


def fetch(row):
    out_dir = f"{DATA}/lc/s{row.sector:04d}"
    os.makedirs(out_dir, exist_ok=True)
    path = f"{out_dir}/{row.fname}"
    if os.path.exists(path) and os.path.getsize(path) > 100_000:
        return "skip"
    err = None
    for attempt in range(5):
        try:
            tmp = path + ".part3"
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
with ThreadPoolExecutor(max_workers=24) as ex:
    futs = [ex.submit(fetch, r) for r in todo]
    for fu in as_completed(futs):
        res = fu.result(); done += 1
        if res.startswith("fail"):
            fails.append(res)
        if done % 500 == 0 or done == len(futs):
            print(f"{done}/{len(futs)}  {(time.time()-t0)/60:.1f} min  fails={len(fails)}", flush=True)
for x in fails[:50]:
    print(x)
print("DONE", flush=True)
