"""DR4-day population test: Gaia epoch RVs of 4,357 TESS giant-planet TOIs at their own TESS ephemerides.

Steps (run after the target's day-one analysis; idempotent, resumable):
  1. map DR3 -> DR4 source_id for results/dr4_population_sample.csv via <schema>.dr3_neighbourhood (TAP upload, ESA)
  2. DataLink EPOCH_PARAMETERS_RVS_SINGLE in batches of 400 ids -> <out>/pop_rv/batch_XXX/
  3. per TOI: K at fixed TESS phase (+ linear trend), per-star ML jitter, free-phase amplitude, ln L(K_star:0) where
     K_star is K for a 0.1 Msun companion at that period and host mass
  4. outputs: results/dr4_population_K.csv and a figure; the known planets (KP/CP, K ~ 0 at Gaia precision) calibrate
     the K/sigma_K null distribution; the FPs show what stars look like; the candidates are the measurement.
Usage: python population_dr4.py [--schema gaiadr4] [--release "Gaia DR4"] [--out <dir>] [--step map|fetch|fit|all]
"""
import argparse, glob, io, json, os, sys, time, zipfile
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rvfit
from fetch_dr4 import SESSION, DATALINK_URL, tap_query

PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
SAMPLE = f"{PROJ}/results/dr4_population_sample.csv"
L_B, TDB0, JD_OFF = 1.550519768e-8, 2443144.5003725, 2455197.5


def step_map(out, schema, url):
    p = os.path.join(out, "pop_map.csv")
    if os.path.exists(p):
        return pd.read_csv(p)
    import pyvo
    from astropy.table import Table
    s = pd.read_csv(SAMPLE)
    up = Table(dict(dr3=s["source_id"].astype(np.int64).values))
    svc = pyvo.dal.TAPService(url, session=SESSION)
    q = (f"SELECT u.dr3, n.source_id AS dr4, n.angular_distance, n.magnitude_difference, n.probable_match "
         f"FROM TAP_UPLOAD.u AS u JOIN {schema}.dr3_neighbourhood AS n ON n.dr3_source_id = u.dr3")
    m = svc.run_sync(q, uploads={"u": up}, maxrec=200000).to_table().to_pandas()
    m = m.sort_values(["dr3", "angular_distance"]).groupby("dr3").head(1)
    m.to_csv(p, index=False)
    print("mapped", len(m), "of", len(s), flush=True)
    return m


def step_fetch(out, release, ids, batch=400):
    d0 = os.path.join(out, "pop_rv"); os.makedirs(d0, exist_ok=True)
    for k in range(0, len(ids), batch):
        d = os.path.join(d0, f"batch_{k // batch:03d}")
        if os.path.isdir(d):
            continue
        params = dict(ID=",".join(str(i) for i in ids[k:k + batch]), RELEASE=release, DATA_STRUCTURE="INDIVIDUAL", FORMAT="votable",
                      RETRIEVAL_TYPE="EPOCH_PARAMETERS_RVS_SINGLE", USE_ZIP_ALWAYS="true", VALID_DATA="false")
        for attempt in range(5):
            try:
                r = SESSION.post(DATALINK_URL, data=params, timeout=900)
                if r.status_code == 200 and r.content.startswith(b"PK"):
                    os.makedirs(d)
                    zipfile.ZipFile(io.BytesIO(r.content)).extractall(d)
                    print(f"batch {k // batch}: {len(os.listdir(d))} files", flush=True)
                    break
                print(f"batch {k // batch}: HTTP {r.status_code}, retry", flush=True)
            except Exception as e:
                print(f"batch {k // batch}: {e!r}, retry", flush=True)
            time.sleep(20 * 2 ** attempt)


def load_rv_files(out):
    from astropy.table import Table
    rows = []
    for f in glob.glob(os.path.join(out, "pop_rv", "batch_*", "**", "*"), recursive=True):
        if os.path.isdir(f):
            continue
        try:
            rows.append(Table.read(f, format="votable").to_pandas())
        except Exception:
            continue
    return pd.concat(rows, ignore_index=True) if rows else None


def fit_one(t, v, e, P, T0, Mstar):
    jit = rvfit.ml_jitter(t, v, e, trend=1, P=P, T0=T0)
    r = rvfit.fit(t, v, e, jitter=jit, trend=1, P=P, T0=T0)
    G, MSUN, DAY = 6.674e-11, 1.989e30, 86400.0
    Kst = (2 * np.pi * G / (P * DAY)) ** (1 / 3) * 0.1 * MSUN / ((Mstar + 0.1) * MSUN) ** (2 / 3) / 1e3
    r["lnLR_star"] = float(-0.5 * ((Kst - r["K"]) / r["sigma_K"]) ** 2 + 0.5 * (r["K"] / r["sigma_K"]) ** 2)
    r.update(jitter=jit, K_star_0p1=Kst)
    return r


def step_fit(out):
    s = pd.read_csv(SAMPLE); m = pd.read_csv(os.path.join(out, "pop_map.csv"))
    s = s.merge(m, left_on="source_id", right_on="dr3", how="inner")
    rv = load_rv_files(out)
    if rv is None:
        raise SystemExit("no RV files yet")
    rv["bjd"] = rv["obs_time_rv"].astype(float) + JD_OFF
    rv["bjd"] = rv["bjd"] - L_B * (rv["bjd"] - TDB0)
    res = []
    for _, row in s.iterrows():
        g = rv[(rv.source_id.astype("int64") == int(row.dr4)) & np.isfinite(rv.radial_velocity) & (rv.radial_velocity_error > 0)]
        if "rv_validity_flag" in g:
            g = g[g.rv_validity_flag.astype(str).str.lower().isin(["true", "1"])]
        if len(g) < 8:
            continue
        P, T0 = float(row["Period (days)"]), float(row["Epoch (BJD)"])
        if T0 < 2e6:
            T0 += 2457000.0
        Ms = float(row["Stellar Mass (M_Sun)"]) if np.isfinite(row["Stellar Mass (M_Sun)"]) else 1.0
        r = fit_one(g.bjd.values, g.radial_velocity.values, g.radial_velocity_error.values, P, T0, Ms)
        res.append(dict(TOI=row.TOI, category=row.category, P=P, Rp=row["Planet Radius (R_Earth)"], n=len(g), K=r["K"], sK=r["sigma_K"],
                        z=r["K"] / r["sigma_K"], amp_free=r["amp_free"], phase_off=r["phase_offset_deg"], jitter=r["jitter"],
                        K_star_0p1=r["K_star_0p1"], lnLR_star=r["lnLR_star"], Mb_Msun=r["mass_b_Msun"]))
    df = pd.DataFrame(res)
    df.to_csv(f"{PROJ}/results/dr4_population_K.csv", index=False)
    summ = {}
    for c, g in df.groupby("category"):
        summ[c] = dict(n=len(g), z_mean=float(g.z.mean()), z_sd=float(g.z.std()), frac_lnLR_star_gt3=float(np.mean(g.lnLR_star > 3)),
                       frac_lnLR_star_lt_m3=float(np.mean(g.lnLR_star < -3)))
    json.dump(summ, open(f"{PROJ}/results/dr4_population_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--schema", default="gaiadr4"); ap.add_argument("--release", default="Gaia DR4")
    ap.add_argument("--out", default=os.path.join(os.environ.get("LOCALAPPDATA", "."), "exo-hunt", "dr4", "live"))
    ap.add_argument("--url", default="https://gea.esac.esa.int/tap-server/tap")
    ap.add_argument("--step", default="all")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.step in ("map", "all"):
        m = step_map(a.out, a.schema, a.url)
    if a.step in ("fetch", "all"):
        m = pd.read_csv(os.path.join(a.out, "pop_map.csv"))
        step_fetch(a.out, a.release, m["dr4"].astype(np.int64).tolist())
    if a.step in ("fit", "all"):
        step_fit(a.out)
