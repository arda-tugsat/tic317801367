"""DataLink downloader for the REAL Gaia DR4 archive (written 2026-12-03, after the release; NOT hashed/pre-registered).

Why it exists (deviation D3 in research/08_DR4_NIGHT2_LOG.md): the frozen fetch_dr4.datalink() asks for
DATA_STRUCTURE in (RAW, STANDARD, INDIVIDUAL). The live service answers HTTP 500 to all three:
    "The 'INDIVIDUAL' data structure has been deprecated - use 'DATAMODEL_STANDARD' instead"
    "The 'RAW' data structure has been deprecated - use 'DATAMODEL_GAIA' instead"
and the frozen code treats a 5xx as transient, so it would have retried for hours and obtained nothing.
This file sends the same request with the two live names and writes the SAME directory layout the frozen analysis
reads (<live>/dl_<tag>_<TYPE>/...), so run_day_one.py itself is untouched.

  DATAMODEL_GAIA      (= old RAW: one row per transit, per-CCD arrays)  -> dl_<tag>_<TYPE>/        (what ea_io expects)
  DATAMODEL_STANDARD  (= old INDIVIDUAL)                                 -> dlstd_<tag>_<TYPE>/

Usage
  python fetch_live_datalink.py target
  python fetch_live_datalink.py controls        # epoch astrometry of the control stars in <live>/controls.ecsv
  python fetch_live_datalink.py controls_rv     # epoch RVs of <live>/controls_rv.ecsv
"""
import io, os, re, sys, time, zipfile

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_tools as T

URL = "https://gea.esac.esa.int/data-server/data"
TARGET_TYPES = ["EPOCH_PARAMETERS_RVS_SINGLE", "EPOCH_ASTROMETRY", "EPOCH_PHOTOMETRY", "EPOCH_PARAMETERS_RVS_DOUBLE",
                "EPOCH_FLAGS_NSS", "EPOCH_FLAGS_VARI", "EPOCH_PHOTOMETRY_CCD", "MEAN_SPECTRUM_RVS", "EPOCH_SPECTRUM_RVS",
                "MEAN_SPECTRUM_XP"]
SES = requests.Session(); SES.headers["User-Agent"] = T.UA


def post(ids, rt, st, timeout=(30, 900)):
    params = dict(ID=",".join(str(i) for i in ids), RELEASE="Gaia DR4", DATA_STRUCTURE=st, FORMAT="votable",
                  RETRIEVAL_TYPE=rt, USE_ZIP_ALWAYS="true", VALID_DATA="false")
    return SES.post(URL, data=params, timeout=timeout)


def message(r):
    m = re.search(r"<b>Message: </b>(.*?)(Cannot process|</li>)", r.text, flags=re.S)
    return (m.group(1).strip() if m else r.text[:200]).replace("\n", " ")[:240]


def get(ids, rt, st, outdir, tries=6, base=10.0):
    """One product type for a list of ids. Returns 'ok', 'empty' or 'failed'. Never writes a marker on failure."""
    if os.path.isdir(outdir) and os.listdir(outdir):
        return "ok"
    if os.path.exists(outdir + ".empty"):
        return "empty"
    for k in range(tries):
        t0 = time.time()
        try:
            r = post(ids, rt, st)
        except Exception as e:
            T.log("datalink", type=rt, structure=st, n_ids=len(ids), attempt=k + 1, error=repr(e)[:200])
            print(f"  {rt} [{st}] attempt {k + 1}: {repr(e)[:120]}", flush=True)
            time.sleep(base * 2 ** k); continue
        dt = time.time() - t0
        if r.status_code == 200 and r.content.startswith(b"PK"):
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                names = z.namelist()
                if not names:
                    open(outdir + ".empty", "w").write("empty zip"); T.log("datalink", type=rt, structure=st, status="empty zip")
                    print(f"  {rt} [{st}]: empty zip", flush=True)
                    return "empty"
                os.makedirs(outdir, exist_ok=True)
                open(outdir + ".zip", "wb").write(r.content)
                z.extractall(outdir)
            T.log("datalink", type=rt, structure=st, n_ids=len(ids), files=len(names), bytes=len(r.content), seconds=round(dt, 1))
            print(f"  {rt} [{st}]: {len(names)} file(s), {len(r.content)} B, {dt:.0f} s", flush=True)
            return "ok"
        msg = message(r)
        T.log("datalink", type=rt, structure=st, n_ids=len(ids), attempt=k + 1, http=r.status_code, message=msg)
        print(f"  {rt} [{st}] attempt {k + 1}: HTTP {r.status_code} {msg[:150]}", flush=True)
        low = msg.lower()
        if any(x in low for x in ("deprecated", "not valid", "invalid", "unknown retrieval", "no data", "not found", "not available")):
            open(outdir + ".empty", "w").write(f"HTTP {r.status_code}: {msg}")
            return "empty"
        time.sleep(base * 2 ** k * (3 if r.status_code == 429 else 1))
    return "failed"


def main(what):
    live = T.LIVE
    if what == "target":
        res = {}
        for rt in TARGET_TYPES:
            for st, pre in (("DATAMODEL_GAIA", "dl"), ("DATAMODEL_STANDARD", "dlstd")):
                res[(rt, st)] = get([T.SID], rt, st, os.path.join(live, f"{pre}_target_{rt}"))
                time.sleep(3)
        for k, v in res.items():
            print(k, v)
        return
    from astropy.table import Table
    tab = Table.read(os.path.join(live, what + ".ecsv"))
    ids = [int(x) for x in tab["source_id"]]
    rt = "EPOCH_ASTROMETRY" if what == "controls" else "EPOCH_PARAMETERS_RVS_SINGLE"
    # Measured 2026-12-03 23:30: the service handles the sources of one request one after another, ~35 s each
    # (1 id 40 s, 2 ids 72 s, 10 ids 334 s), and a request of 40 ids is cut off ("Remote end closed connection").
    # So: 8 ids per request, and optionally several workers, each taking every k-th chunk (argv: <worker>/<n_workers>).
    # Epoch RVs: requests of 8 ids were cut off after ~3 min three times running (20:37-20:48 UTC), while 1 id (44 s)
    # and 2 ids (69 s) succeed -> 3 ids per request for the RV product.
    batch = 8 if what == "controls" else 3
    chunks = [ids[i:i + batch] for i in range(0, len(ids), batch)]
    w, nw = (int(x) for x in sys.argv[2].split("/")) if len(sys.argv) > 2 else (0, 1)
    n_ok = 0
    for ci, ch in enumerate(chunks):
        if ci % nw != w:
            continue
        out = os.path.join(live, f"dl_{what}_{rt}", f"chunk_{ci:03d}")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        s = get(ch, rt, "DATAMODEL_GAIA", out, tries=4, base=15.0)
        n_ok += s == "ok"
        print(f"worker {w}/{nw} chunk {ci + 1}/{len(chunks)}: {s}", flush=True)
        time.sleep(3)
    print(f"worker {w}/{nw} done: {n_ok} chunks ok")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "target")
