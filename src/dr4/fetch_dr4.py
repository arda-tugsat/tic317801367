"""Day-one Gaia DR4 fetcher for TIC 317801367 (Gaia DR3 2991678303464551808) and a matched control sample.

Pure pyvo (TAP) + requests (DataLink); no astroquery (its import pings the archive and is noisy when the archive is
down). Idempotent: every product is written once under OUT/<step>.* and skipped on re-run; every request is retried
with exponential back-off and logged to OUT/fetch_log.jsonl.

Usage
  python fetch_dr4.py                       # DR4 (schema gaiadr4, release 'Gaia DR4') from ESA, mirrors as fallback
  python fetch_dr4.py --schema gaiadr3 --release "Gaia DR3" --out <dir>   # rehearsal on DR3 (TAP path only)
  python fetch_dr4.py --status              # archive / schema availability only

Steps
  status   TAP availability + does the schema exist (TAP_SCHEMA)
  resolve  DR4 source_id via <schema>.dr3_neighbourhood; fallback cone (2") on gaia_source at J2017.5
  tables   one-row (or few-row) queries on every per-source table that matters (see TABLES)
  cone     30" neighbourhood in gaia_source (+ gaia_source_environment rows for the target)
  datalink EPOCH_ASTROMETRY (RAW), EPOCH_PARAMETERS_RVS_SINGLE/_DOUBLE, EPOCH_PHOTOMETRY, EPOCH_FLAGS_NSS, EPOCH_FLAGS_VARI
  controls ~60 well-behaved stars like the target (G, colour, parallax, sky region) + their epoch astrometry and RVs,
           to calibrate false-alarm rates on real DR4 noise
"""
import argparse, io, json, os, sys, time, zipfile
from datetime import datetime, timezone

import numpy as np
import requests

TARGET_DR3 = 2991678303464551808
RA16, DEC16 = 89.19579037581262, -17.248902635966477          # DR3, J2016.0 (deg)
PMRA, PMDEC = 1.4886653366351728, 6.070472639293663            # mas/yr
G_TARGET, BPRP_TARGET, PLX_TARGET = 13.0735, 0.691, 1.341

TAP_SERVICES = [  # (name, TAP URL). ESA first; mirrors may lag the release by days and may use other schema names.
    ("ESA", "https://gea.esac.esa.int/tap-server/tap"),
    ("ARI", "https://gaia.ari.uni-heidelberg.de/tap"),
    ("AIP", "https://gaia.aip.de/tap"),
]
DATALINK_URL = "https://gea.esac.esa.int/data-server/data"
DL_TYPES = ["EPOCH_ASTROMETRY", "EPOCH_PARAMETERS_RVS_SINGLE", "EPOCH_PARAMETERS_RVS_DOUBLE", "EPOCH_PHOTOMETRY",
            "EPOCH_FLAGS_NSS", "EPOCH_FLAGS_VARI", "EPOCH_SPECTRUM_RVS"]
# per-source tables: (table, id column)
TABLES = [("gaia_source", "source_id"), ("all_source_flags", "source_id"), ("all_source_rvs", "source_id"),
          ("all_source_astrometry", "source_id"), ("all_source_photometry", "source_id"),
          ("spurious_signal", "source_id"), ("nss_two_body_orbit", "source_id"), ("nss_acceleration_astro", "source_id"),
          ("nss_masses", "source_id"), ("nss_multiple_orbits", "source_id"), ("nss_non_linear_spectro", "source_id"),
          ("nss_resolved_pair", "source_id"), ("rvs_two_body_orbit", "source_id"), ("rvs_transit_description", "source_id"),
          ("vari_summary", "source_id"), ("vari_planetary_transit", "source_id"), ("vari_eclipsing_binary", "source_id"),
          ("vari_rad_vel_statistics", "source_id"), ("vari_classifier_result", "source_id"),
          ("vari_rotation_modulation", "source_id"), ("ap_rvs", "source_id"), ("ap_xp", "source_id"), ("ap_chem", "source_id"),
          ("dr3_neighbourhood", "source_id"), ("all_source_match", "source_id"), ("nss_vim_fl", "source_id"),
          ("optical_pair", "source_id")]

OUT = None
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "exo-hunt-dr4/1.0 (TIC 317801367 follow-up; contact your.email@example.org)"


def log(step, **kw):
    kw.update(step=step, utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    with open(os.path.join(OUT, "fetch_log.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(kw, default=str) + "\n")
    print(f"[{kw['utc']}] {step}: " + ", ".join(f"{k}={v}" for k, v in kw.items() if k not in ("utc", "step"))[:300], flush=True)


def retry(fn, what, tries=6, base=5.0):
    last = None
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # network, HTTP 5xx, TAP errors
            last = e
            msg = repr(e)
            if any(x in msg for x in ("Incorrect ADQL", "syntax error", "Unknown column", "Unknown table", "not found in")):
                log("retry", what=what, attempt=k + 1, error=msg[:200], note="permanent error, not retried")
                break
            wait = base * 2 ** k
            log("retry", what=what, attempt=k + 1, error=repr(e)[:200], wait_s=wait)
            time.sleep(wait)
    raise RuntimeError(f"{what}: gave up after {tries} tries: {last!r}")


def tap_query(service_url, adql, sync=True, maxrec=200000):
    import pyvo
    svc = pyvo.dal.TAPService(service_url, session=SESSION)
    if sync:
        return svc.run_sync(adql, maxrec=maxrec).to_table()
    job = svc.submit_job(adql, maxrec=maxrec)
    job.run(); job.wait(phases=["COMPLETED", "ERROR", "ABORTED"], timeout=1800)
    job.raise_if_error()
    t = job.fetch_result().to_table(); job.delete()
    return t


def save_table(t, name):
    p = os.path.join(OUT, name + ".ecsv")
    t.write(p, format="ascii.ecsv", overwrite=True)
    return p


def done(name):
    """True if a table is final for this release. A .none marker older than 12 h is retried: a mirror that lacks the
    table, or a 4xx from a half-open service, must not become a permanent absence (referee review, 2026-12-01)."""
    if os.path.exists(os.path.join(OUT, name + ".ecsv")):
        return True
    p = os.path.join(OUT, name + ".none")
    return os.path.exists(p) and time.time() - os.path.getmtime(p) < 12 * 3600


def mark_none(name, why):
    open(os.path.join(OUT, name + ".none"), "w").write(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {why}")


def pick_service(schema):
    """First TAP service that is up and exposes <schema>.gaia_source."""
    for name, url in TAP_SERVICES:
        try:
            r = SESSION.get(url + "/availability", timeout=30)
            up = r.ok and ("true" in r.text.lower() or "available" in r.text.lower())
        except Exception as e:
            log("status", service=name, error=repr(e)[:120]); continue
        try:
            t = tap_query(url, f"SELECT table_name FROM TAP_SCHEMA.tables WHERE table_name LIKE '{schema}.%'")
            names = sorted({str(x).split(".")[-1].lower() for x in t["table_name"]})
        except Exception as e:
            log("status", service=name, availability=up, schema_query_error=repr(e)[:160]); continue
        log("status", service=name, availability=up, n_tables=len(names), has_gaia_source="gaia_source" in names)
        if "gaia_source" in names:
            json.dump(dict(service=name, url=url, tables=names), open(os.path.join(OUT, "status.json"), "w"), indent=1)
            return name, url, set(names)
    return None, None, set()


def resolve(url, schema, tables):
    if os.path.exists(os.path.join(OUT, "resolve.json")):
        return json.load(open(os.path.join(OUT, "resolve.json")))
    res = dict(dr3_source_id=TARGET_DR3)
    if "dr3_neighbourhood" in tables:
        t = retry(lambda: tap_query(url, f"SELECT * FROM {schema}.dr3_neighbourhood WHERE dr3_source_id = {TARGET_DR3}"), "dr3_neighbourhood")
        save_table(t, "dr3_neighbourhood_target")
        if len(t):
            t.sort("angular_distance")
            res.update(source_id=int(t["source_id"][0]), via="dr3_neighbourhood", n_matches=len(t),
                       angular_distance=float(t["angular_distance"][0]), magnitude_difference=float(t["magnitude_difference"][0]))
    if "source_id" not in res:   # cone at J2017.5 (DR4 ref epoch), 2 arcsec
        dt = 1.5
        ra = RA16 + PMRA * dt / 3.6e6 / np.cos(np.radians(DEC16)); dec = DEC16 + PMDEC * dt / 3.6e6
        q = (f"SELECT source_id, ra, dec, phot_g_mean_mag, parallax, ruwe, DISTANCE(POINT('ICRS',{ra},{dec}), POINT('ICRS',ra,dec))*3600 AS sep "
             f"FROM {schema}.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra},{dec},{2/3600})) ORDER BY sep")
        t = retry(lambda: tap_query(url, q), "cone_resolve")
        save_table(t, "resolve_cone")
        ok = [i for i in range(len(t)) if abs(float(t["phot_g_mean_mag"][i]) - G_TARGET) < 0.3]
        if ok:
            res.update(source_id=int(t["source_id"][ok[0]]), via="cone", sep_arcsec=float(t["sep"][ok[0]]), n_in_cone=len(t))
    if "source_id" not in res:
        raise RuntimeError("could not resolve DR4 source_id")
    json.dump(res, open(os.path.join(OUT, "resolve.json"), "w"), indent=1)
    log("resolve", **res)
    return res


def per_source_tables(url, schema, tables, sid):
    for tab, col in TABLES:
        name = f"tab_{tab}"
        if done(name):
            continue
        if tab not in tables:
            mark_none(name, "table not in schema"); log("tables", table=tab, status="absent"); continue
        q = f"SELECT * FROM {schema}.{tab} WHERE {col} = {sid}"
        try:
            t = retry(lambda: tap_query(url, q), tab, tries=3)
        except Exception as e:
            if "Incorrect ADQL" in repr(e) or "Unknown column" in repr(e):
                mark_none(name, repr(e))
            log("tables", table=tab, status="error", error=repr(e)[:160]); continue
        if len(t):
            save_table(t, name)
        else:
            mark_none(name, "0 rows")
        log("tables", table=tab, rows=len(t))


def cone(url, schema, tables, sid):
    if not done("cone30"):
        dt = 1.5
        ra = RA16 + PMRA * dt / 3.6e6 / np.cos(np.radians(DEC16)); dec = DEC16 + PMDEC * dt / 3.6e6
        q = (f"SELECT *, DISTANCE(POINT('ICRS',{ra},{dec}), POINT('ICRS',ra,dec))*3600 AS sep FROM {schema}.gaia_source "
             f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra},{dec},{30/3600})) ORDER BY sep")
        t = retry(lambda: tap_query(url, q), "cone30"); save_table(t, "cone30"); log("cone", rows=len(t))
    if "gaia_source_environment" in tables and not done("environment"):
        q = f"SELECT * FROM {schema}.gaia_source_environment WHERE parent_source_id = {sid} OR source_id = {sid}"
        try:
            t = retry(lambda: tap_query(url, q), "environment", tries=3)
            save_table(t, "environment") if len(t) else mark_none("environment", "0 rows"); log("environment", rows=len(t))
        except Exception as e:
            mark_none("environment", repr(e))


def datalink(ids, release, tag, types=DL_TYPES, structure=None, batch=80):
    """POST to the Gaia DataLink data server (same protocol as astroquery Gaia.load_data). Saves the raw zips and
    extracts them under OUT/dl_<tag>_<type>/ (chunked: a single request with 600 ids is a release-day risk).

    DATA_STRUCTURE: the DR4 draft data model lists DATAMODEL_GAIA/STANDARD, the pre-release files use RAW; try both
    rather than failing the whole release on a wrong parameter. A 4xx/empty answer never writes a permanent .none
    marker here: DataLink is the only source of epoch products and is retried by the watcher every 15 minutes."""
    ids = [str(i) for i in ids]
    chunks = [ids[i:i + batch] for i in range(0, len(ids), batch)] or [[]]
    for rt in types:
        base = os.path.join(OUT, f"dl_{tag}_{rt}")
        for ci, ch in enumerate(chunks):
            d = base if len(chunks) == 1 else os.path.join(base, f"chunk_{ci:02d}")
            if os.path.isdir(d):
                continue
            done_chunk = False
            for st in ([structure] if structure else ["RAW", "STANDARD", "INDIVIDUAL"]):
                params = dict(ID=",".join(ch), RELEASE=release, DATA_STRUCTURE=st, FORMAT="votable",
                              RETRIEVAL_TYPE=rt, USE_ZIP_ALWAYS="true", VALID_DATA="false")

                def call():
                    r = SESSION.post(DATALINK_URL, data=params, timeout=900)
                    if r.status_code >= 500:
                        raise RuntimeError(f"HTTP {r.status_code}")
                    return r
                try:
                    r = retry(call, f"datalink {rt} [{st}] {ci}", tries=5)
                except Exception as e:   # transient: no marker file, so the next run retries it
                    log("datalink", type=rt, chunk=ci, structure=st, status="error, will retry next run", error=repr(e)[:160]); continue
                if r.status_code != 200 or not r.content.startswith(b"PK"):
                    body = r.text[:400]
                    transient = r.status_code in (200, 429) and ("<html" in body.lower() or "maintenance" in body.lower())
                    if transient or r.status_code >= 500 or r.status_code == 429:
                        log("datalink", type=rt, chunk=ci, structure=st, http=r.status_code, status="transient, will retry next run", body=body[:120]); continue
                    log("datalink", type=rt, chunk=ci, structure=st, http=r.status_code, status="refused this structure", body=body[:120]); continue
                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                    if not z.namelist():
                        log("datalink", type=rt, chunk=ci, structure=st, status="empty zip (no data for these ids)"); done_chunk = True; break
                    os.makedirs(d, exist_ok=True)
                    open(d + ".zip", "wb").write(r.content)
                    z.extractall(d)
                    log("datalink", type=rt, chunk=ci, structure=st, n_ids=len(ch), files=len(z.namelist()), bytes=len(r.content))
                done_chunk = True
                break
            if not done_chunk:
                log("datalink", type=rt, chunk=ci, status="not obtained this run")


def controls(url, schema, n=600):
    """Control stars for the false-alarm calibration. Referee review 2026-12-01: 60 controls floor the empirical FAP at
    1/61 and cannot reach the pre-registered 0.003, so use >= 600 with a matched G (0.1 mag) and colour, preferring
    stars that also have RVS epochs."""
    if done("controls"):
        from astropy.table import Table
        return Table.read(os.path.join(OUT, "controls.ecsv"))
    q = (f"SELECT TOP {3 * n} source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, ruwe, astrometric_excess_noise, "
         f"radial_velocity, rv_nb_transits, grvs_mag, random_index FROM {schema}.gaia_source "
         f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{RA16},{DEC16},6)) "
         f"AND phot_g_mean_mag BETWEEN {G_TARGET - 0.15} AND {G_TARGET + 0.15} "
         f"AND bp_rp BETWEEN {BPRP_TARGET - 0.15} AND {BPRP_TARGET + 0.15} AND parallax BETWEEN 0.8 AND 2.0 AND ruwe < 1.4 "
         f"ORDER BY random_index")
    t = retry(lambda: tap_query(url, q), "controls")
    t = t[:n]
    save_table(t, "controls"); log("controls", rows=len(t))
    return t


def controls_rv(url, schema, n=120):
    """Separate, smaller control sample WITH radial-velocity epochs (for the RV jitter and the K null distribution)."""
    if done("controls_rv"):
        from astropy.table import Table
        return Table.read(os.path.join(OUT, "controls_rv.ecsv"))
    q = (f"SELECT TOP {2 * n} source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, ruwe, radial_velocity, rv_nb_transits, "
         f"grvs_mag, random_index FROM {schema}.gaia_source "
         f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{RA16},{DEC16},10)) "
         f"AND phot_g_mean_mag BETWEEN {G_TARGET - 0.3} AND {G_TARGET + 0.3} AND radial_velocity IS NOT NULL "
         f"AND rv_nb_transits >= 10 ORDER BY random_index")
    t = retry(lambda: tap_query(url, q), "controls_rv")
    t = t[:n]
    save_table(t, "controls_rv"); log("controls_rv", rows=len(t))
    return t


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--schema", default="gaiadr4")
    ap.add_argument("--release", default="Gaia DR4")
    ap.add_argument("--out", default=os.path.join(os.environ.get("LOCALAPPDATA", "."), "exo-hunt", "dr4", "live"))
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--no-controls", action="store_true")
    ap.add_argument("--no-datalink", action="store_true")
    a = ap.parse_args()
    OUT = a.out; os.makedirs(OUT, exist_ok=True)
    name, url, tables = pick_service(a.schema)
    if url is None:
        log("status", result=f"no TAP service exposes {a.schema}.gaia_source yet"); sys.exit(2)
    if a.status:
        return
    res = resolve(url, a.schema, tables)
    sid = res["source_id"]
    per_source_tables(url, a.schema, tables, sid)
    cone(url, a.schema, tables, sid)
    if not a.no_datalink:
        if name != "ESA":
            log("datalink", note="DataLink is served by ESA only; trying anyway")
        datalink([sid], a.release, "target")
    if not a.no_controls:
        t = controls(url, a.schema)
        if not a.no_datalink and len(t):
            datalink([int(x) for x in t["source_id"]], a.release, "controls", types=["EPOCH_ASTROMETRY"])
        tr = controls_rv(url, a.schema)
        if not a.no_datalink and len(tr):
            datalink([int(x) for x in tr["source_id"]], a.release, "controls_rv",
                     types=["EPOCH_PARAMETERS_RVS_SINGLE"])
    log("done", out=OUT)


if __name__ == "__main__":
    main()
