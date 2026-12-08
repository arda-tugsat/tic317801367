"""Release-night helpers for the real Gaia DR4 archive (written 2026-12-03, AFTER the release).

NOT part of the pre-registered, hashed code (ADDENDUM1_SHA256.txt). It only downloads and inspects; no inference
lives here. Reasons it exists (see research/08_DR4_NIGHT2_LOG.md):
  * fetch_dr4.tap_query has no socket timeout, so a stalled ESA sync query hangs the whole fetch silently;
  * the real schema has tables the frozen TABLES list does not know (nss_two_body_orbit_supp, nss_multiplicity,
    gaia_exoplanet_candidates, rv_combined_orbital_solutions, ap_rvs_epoch, ...).
Everything is logged to <live>/fetch_log.jsonl with step names prefixed 'live_'.
"""
import json, os, time
from datetime import datetime, timezone

import requests

LIVE = os.path.join(os.environ.get("LOCALAPPDATA", r"C:/Users/tugsat/AppData/Local"), "exo-hunt", "dr4", "live")
SID = 2991678303464551808
ESA = "https://gea.esac.esa.int/tap-server/tap"
ARI = "https://gaia.ari.uni-heidelberg.de/tap"
AIP = "https://gaia.aip.de/tap"
UA = "exo-hunt-dr4/1.1 (TIC 317801367 follow-up; contact your.email@example.org)"


class TimeoutSession(requests.Session):
    def __init__(self, timeout=180):
        super().__init__(); self._timeout = timeout; self.headers["User-Agent"] = UA

    def request(self, *a, **kw):
        kw.setdefault("timeout", self._timeout)
        return super().request(*a, **kw)


def log(step, **kw):
    kw.update(step="live_" + step, utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    with open(os.path.join(LIVE, "fetch_log.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(kw, default=str) + "\n")


def tap(adql, url=ESA, timeout=180, sync=True, maxrec=2000000):
    import pyvo
    svc = pyvo.dal.TAPService(url, session=TimeoutSession(timeout))
    if sync:
        return svc.run_sync(adql, maxrec=maxrec).to_table()
    job = svc.submit_job(adql, maxrec=maxrec)
    job.run(); job.wait(phases=["COMPLETED", "ERROR", "ABORTED"], timeout=timeout)
    job.raise_if_error()
    t = job.fetch_result().to_table()
    try:
        job.delete()
    except Exception:
        pass
    return t


def tap_retry(adql, what, urls=(ESA,), tries=4, base=8.0, timeout=180, sync=True):
    """Polite retry: exponential back-off, longer on HTTP 429. Returns (table, service_url)."""
    last = None
    for k in range(tries):
        for url in urls:
            try:
                t = tap(adql, url=url, timeout=timeout, sync=sync)
                log("tap", what=what, url=url, rows=len(t), attempt=k + 1)
                return t, url
            except Exception as e:
                last = e; msg = repr(e)
                log("tap_error", what=what, url=url, attempt=k + 1, error=msg[:240])
                if any(x in msg for x in ("Incorrect ADQL", "Unknown column", "Unknown table", "not found in", "cannot be resolved")):
                    raise
        time.sleep(base * 2 ** k * (3 if "429" in repr(last) else 1))
    raise RuntimeError(f"{what}: gave up: {last!r}")


def uws(adql, url=ESA, what="uws", max_wait=3600, poll=15, fmt="votable"):
    """Asynchronous TAP job with a poller that survives the release-week connect timeouts (pyvo's AsyncTAPJob gives up
    on the first failed poll). Plain UWS: POST /async (PHASE=RUN) -> poll <job>/phase -> GET <job>/results/result."""
    import io
    from astropy.table import Table
    ses = TimeoutSession(90)

    def robust(fn, tries=12):
        last = None
        for k in range(tries):
            try:
                return fn()
            except Exception as e:
                last = e; time.sleep(min(10 * (k + 1), 60))
        raise RuntimeError(f"{what}: {last!r}")

    r = robust(lambda: ses.post(url + "/async", data=dict(REQUEST="doQuery", LANG="ADQL", FORMAT=fmt, PHASE="RUN", QUERY=adql),
                                allow_redirects=False))
    job = r.headers.get("Location")
    if not job:
        raise RuntimeError(f"{what}: no job URL (HTTP {r.status_code}): {r.text[:300]}")
    log("uws_submit", what=what, job=job)
    t0 = time.time(); phase = "?"
    while time.time() - t0 < max_wait:
        try:
            phase = ses.get(job + "/phase").text.strip()
        except Exception:
            time.sleep(poll); continue
        if phase in ("COMPLETED", "ERROR", "ABORTED"):
            break
        time.sleep(poll)
    log("uws_phase", what=what, job=job, phase=phase, seconds=round(time.time() - t0))
    if phase != "COMPLETED":
        err = ""
        try:
            err = ses.get(job + "/error").text[:400]
        except Exception:
            pass
        raise RuntimeError(f"{what}: job ended in phase {phase}: {err}")
    res = robust(lambda: ses.get(job + "/results/result", timeout=600))
    return Table.read(io.BytesIO(res.content), format="votable")


def save(t, name):
    p = os.path.join(LIVE, name + ".ecsv")
    t.write(p, format="ascii.ecsv", overwrite=True)
    return p


def show(t, maxw=170, skip_empty=True, rows=None):
    import numpy as np
    for r in (rows if rows is not None else range(len(t))):
        if len(t) > 1:
            print(f"--- row {r}")
        for c in t.colnames:
            v = t[c][r]
            try:
                if np.ma.is_masked(v):
                    continue
            except Exception:
                pass
            s = str(v).replace("\n", " ")
            if skip_empty and s in ("", "--", "nan", "[]"):
                continue
            print(f"  {c} = {s[:maxw]}")
