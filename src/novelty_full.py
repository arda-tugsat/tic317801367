"""Full novelty audit for a host star: everything we know of that could already list a signal on it.

python novelty_full.py <TIC> [<TIC> ...]
 1 fresh ExoFOP TOI + CTOI tables (all dispositions) and the live ExoFOP target JSON
 2 NASA Exoplanet Archive pscomppars snapshot (by TIC and within 60")
 3 SPOC TCEs from all 133 single/multi-sector runs S1-S108
 4 eumemic/exoplanets candidate + all_signals tables
 5 cached competitor papers (NEMESIS II, RAVEN, Tschudi 2026, 2606.13789, TOI-789, T16, Munavar Hussain 2025)
 6 VizieR (CfA mirror): T16 catalogue J/ApJS/284/19 and other planet-candidate catalogues
 7 all public GitHub code (gh api search/code) for the bare TIC number in a TESS/TIC/TOI context
 8 Planet Hunters TESS Talk (Zooniverse) comment search
"""
import glob
import json
import os
import re
import subprocess
import sys
import urllib.request
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
DATA = r"C:/Users/tugsat/AppData/Local/exo-hunt"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/130 Safari/537.36"}
GH = r"C:/Program Files/GitHub CLI/gh.exe"


def get(url, timeout=90, headers=None):
    h = dict(UA); h.update(headers or {})
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


toi = pd.read_csv(f"{PROJ}/catalogs/toi.csv", comment="#")
ctoi = pd.read_csv(f"{PROJ}/catalogs/ctoi.csv", comment="#")
nea = pd.read_csv(f"{PROJ}/catalogs/nea_ps.csv")
nea["tic"] = pd.to_numeric(nea.tic_id.astype(str).str.replace("TIC ", ""), errors="coerce")
tce_parts = []
for f in glob.glob(f"{PROJ}/catalogs/tce_all/*tcestats.csv"):
    d = pd.read_csv(f, comment="#", usecols=["ticid", "tce_period", "tce_time0bt", "tce_depth", "tce_model_snr", "sectors"])
    tce_parts.append(d)
tce = pd.concat(tce_parts)
papers = {os.path.basename(p): open(p, encoding="utf-8", errors="replace").read()
          for p in glob.glob(f"{DATA}/fresh/papers/*") + glob.glob(f"{DATA}/fresh/papers/t16src/*.tex")
          + glob.glob(f"{DATA}/fresh/papers/t16mrt/*.txt")  # T16 ApJS 284,19 machine-readable tables (11,143 cands)
          if os.path.isfile(p)}

for tic in map(int, sys.argv[1:]):
    print(f"\n=========== TIC {tic}")
    t = toi[toi["TIC ID"] == tic]
    print("TOIs on host:", t[["TOI", "Period (days)", "Depth (ppm)", "Planet Radius (R_Earth)", "TFOPWG Disposition"]].values.tolist())
    c = ctoi[ctoi["TIC ID"] == tic]
    print("CTOIs on host:", c[["CTOI", "Period (days)"]].values.tolist() if len(c) else [])
    n = nea[nea.tic == tic]
    print("NEA planets on host:", n[["pl_name", "pl_orbper"]].values.tolist() if len(n) else [])
    tt = tce[tce.ticid == tic].sort_values("tce_period")
    print(f"SPOC TCEs on host ({len(tt)}):", sorted(set(round(p, 4) for p in tt.tce_period)))
    for f in glob.glob(f"{PROJ}/catalogs/eumemic/*.csv*"):
        d = pd.read_csv(f, low_memory=False)
        col = "TIC" if "TIC" in d.columns else ("tic" if "tic" in d.columns else None)
        if col and (d[col] == tic).any():
            pc = "P_d" if "P_d" in d.columns else ("period" if "period" in d.columns else None)
            print("  eumemic", os.path.basename(f), sorted(d[d[col] == tic][pc].round(4).tolist()) if pc else "")
    for name, txt in papers.items():
        if re.search(rf"(?<!\d){tic}(?!\d)", txt):
            k = re.search(rf"(?<!\d){tic}(?!\d)", txt).start()
            print("  PAPER MENTION", name, "::", re.sub(r"<[^>]+>|\s+", " ", txt[max(0, k - 200):k + 300])[:420])
    try:
        j = json.loads(get(f"https://exofop.ipac.caltech.edu/tess/target.php?id={tic}&json"))
        print("ExoFOP live: tois", len(j.get("tois", [])), "ctois", len(j.get("ctois", [])),
              "spec", len(j.get("spectroscopy") or []), "imaging", len(j.get("imaging") or []),
              "ts", len(j.get("time_series") or []), "files", len(j.get("files") or []))
        for f in (j.get("files") or [])[:40]:
            print("   file:", {k: f.get(k) for k in ("fname", "description", "date", "tag") if k in f})
    except Exception as ex:
        print("ExoFOP err", repr(ex)[:120])
    for cat in ("J/ApJS/284/19", "J/AJ/169/178", "J/A+A/698/A1"):
        try:
            u = f"https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source={cat}&TIC={tic}&-out.all"
            txt = get(u, timeout=120)
            rows = [l for l in txt.splitlines() if l and not l.startswith("#") and str(tic) in l]
            print(f"VizieR {cat}: {len(rows)} rows", rows[:3])
        except Exception as ex:
            print(f"VizieR {cat} err", repr(ex)[:100])
    try:
        out = subprocess.run([GH, "api", f"search/code?q={tic}&per_page=100"], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=120)
        d = json.loads(out.stdout or "{}")
        astro = [(i["repository"]["full_name"], i["path"]) for i in d.get("items", [])
                 if any(k in (i["repository"]["full_name"] + i["path"] + (i["repository"].get("description") or "")).lower()
                        for k in ("tess", "exo", "planet", "toi", "transit", "kepler", "tic"))]
        print(f"GitHub code: total {d.get('total_count')}, astro-context: {astro[:10]}")
    except Exception as ex:
        print("GitHub err", repr(ex)[:120])
    try:
        z = json.loads(get(f"https://talk.zooniverse.org/searches?http_cache=true&section=project-7929&query={tic}&page_size=5",
                           headers={"Accept": "application/vnd.api+json; version=1"}))
        print("PHT Talk hits:", z["meta"]["searches"]["count"], [s["body"][:120] for s in z["searches"][:3]])
    except Exception as ex:
        print("PHT err", repr(ex)[:120])
