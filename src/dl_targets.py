"""Build a target list + download its SPOC 2-min light curves (resumable, threaded).

python dl_targets.py toihosts <out_targets.csv> <log_flag_path>
  toihosts: every TOI host (TFOPWG disposition not FP/FA, fresh ExoFOP table) with >= 2 sectors in S93-S108.
Targets get TIC parameters (rad, mass, Tmag, Teff, contratio, ...) and are sorted bright-first.
Writes 'DONE' to the log when finished (search_gpu.py polls it via DL_FLAG).
"""
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from astroquery.mast import Catalogs

DATA = r"C:/Users/tugsat/AppData/Local/exo-hunt"
mode, out_csv = sys.argv[1], sys.argv[2]
idx = pd.read_csv(f"{DATA}/targets/lc_index_87_108.csv")
recent = idx[idx.sector >= 93]
if mode == "toihosts":
    toi = pd.read_csv(f"{DATA}/fresh/toi.csv", comment="#")
    good = toi[~toi["TFOPWG Disposition"].astype(str).isin(["FP", "FA"])]
    hosts = set(good["TIC ID"].astype(np.int64))
    c = recent[recent.tic.isin(hosts)].groupby("tic").sector.nunique()
    tics = c[c >= 2].index.astype(np.int64)
elif mode == "pass5":
    # stars never searched by passes 2-4 with >= 3 sectors in S97-S108: the window no SPOC multi-sector run covers
    # (latest SPOC multi-sector runs: s0001-s0096, s0014-s0086)
    recent = idx[idx.sector >= 97]
    done = set()
    for f in ("union_targets.csv", "frontier_targets.csv", "toihost_targets.csv"):
        d = pd.read_csv(f"{DATA}/targets/{f}")
        done |= set((d.ID if "ID" in d.columns else d[d.columns[0]]).astype(np.int64))
    c = recent.groupby("tic").sector.nunique()
    tics = c[(c >= 3) & ~c.index.isin(done)].index.astype(np.int64)
elif mode == "pass6":
    # blind spot: >= 2 sectors in S93-S108, never searched (TIC params had never been fetched for them)
    recent = idx[idx.sector >= 93]
    done = set()
    for f in ("union_targets.csv", "frontier_targets.csv", "toihost_targets.csv", "pass5_targets.csv"):
        d = pd.read_csv(f"{DATA}/targets/{f}")
        done |= set((d.ID if "ID" in d.columns else d[d.columns[0]]).astype(np.int64))
    c = recent.groupby("tic").sector.nunique()
    tics = c[(c >= 2) & ~c.index.isin(done)].index.astype(np.int64)
else:
    raise SystemExit("unknown mode")
_p3 = f"{DATA}/targets/tic_params_all3.csv"
have = pd.read_csv(_p3 if os.path.exists(_p3) else f"{DATA}/targets/tic_params_all2.csv")
_have_ids = set(have.ID.astype(np.int64))  # build once (was rebuilt per element: O(N^2), ~3 min stall)
need = [int(t) for t in tics if t not in _have_ids]
print(f"targets {len(tics)}; TIC params to fetch {len(need)}", flush=True)
parts = [have]
for i in range(0, len(need), 2000):
    for a in range(4):
        try:
            r = Catalogs.query_criteria(catalog="Tic", ID=need[i:i + 2000]); break
        except Exception as ex:
            print("retry", ex, flush=True); time.sleep(5)
    parts.append(r[["ID", "GAIA", "ra", "dec", "Tmag", "Teff", "logg", "rad", "mass", "rho", "lumclass", "d",
                    "contratio"]].to_pandas())
tic = pd.concat(parts)
tic["ID"] = tic.ID.astype(np.int64)
tic = tic.drop_duplicates("ID")
tic.to_csv(f"{DATA}/targets/tic_params_all3.csv", index=False)
sel = tic[tic.ID.isin(tics)].copy()
sel["rad"] = sel.rad.fillna(1.0); sel["mass"] = sel.mass.fillna(1.0)
if mode in ("pass5", "pass6"):
    # certainty-first selection: uncrowded dwarfs, small stars first (deeper transits, lower EB priors)
    sel = sel[(sel.rad > 0.08) & (sel.rad < 1.25) & (sel.Tmag < 13.5) & (sel.contratio.fillna(0) < 0.2)
              & ((sel.lumclass == "DWARF") | (sel.lumclass.isna() & (mode == "pass5")))]
    cap = int(os.environ.get("CAP", "12000"))
    sel = sel.sort_values("rad").head(cap)
else:
    sel = sel[(sel.rad > 0.08) & (sel.rad < 2.5)].sort_values("Tmag")
sel.to_csv(out_csv, index=False)
jobs = idx[(idx.sector >= (97 if mode == "pass5" else 93)) & idx.tic.isin(sel.ID)].copy()
order = {t: i for i, t in enumerate(sel.ID)}
jobs["prio"] = jobs.tic.map(order)
jobs = jobs.sort_values(["prio", "sector"])
todo = [r for r in jobs.itertuples() if not os.path.exists(f"{DATA}/lc/s{r.sector:04d}/{r.fname}")]
print(f"selected {len(sel)} stars, {len(jobs)} files, to fetch {len(todo)}", flush=True)


def fetch(row):
    out_dir = f"{DATA}/lc/s{row.sector:04d}"
    os.makedirs(out_dir, exist_ok=True)
    path = f"{out_dir}/{row.fname}"
    err = None
    for attempt in range(5):
        try:
            tmp = path + ".part4"
            with urllib.request.urlopen(row.url, timeout=120) as r, open(tmp, "wb") as f:
                f.write(r.read())
            if os.path.getsize(tmp) < 100_000:
                raise IOError("short file")
            os.replace(tmp, path)
            return "ok"
        except Exception as e:
            err = e; time.sleep(2 * (attempt + 1))
    return f"fail {row.fname} {err!r}"


t0 = time.time(); done = 0; fails = []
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
