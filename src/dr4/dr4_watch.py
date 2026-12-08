"""Release-day watcher for Gaia DR4 (run by a Hermes cron job every 15 min on 2026-12-02, no LLM).

Prints NOTHING unless there is news (empty stdout = no delivery). States, kept in <live>/watch_state.json:
  waiting   -> DR4 schema not visible on any TAP service yet (silent)
  fetching  -> schema visible: fetch_dr4.py + run_day_one.py launched as one detached background job (one message)
  done      -> report.md exists: print the headline lines + path (one message), then silent forever
Safe to run repeatedly: the fetch is idempotent and the background job holds a lock file.
"""
import json, os, subprocess, sys, time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
PY = r"C:/Users/tugsat/AppData/Local/exo-hunt/.venv312/Scripts/python.exe"
LIVE = os.environ.get("DR4_LIVE") or os.path.join(os.environ.get("LOCALAPPDATA", r"C:/Users/tugsat/AppData/Local"), "exo-hunt", "dr4", "live")
SCHEMA = os.environ.get("DR4_SCHEMA", "gaiadr4")
RELEASE = os.environ.get("DR4_RELEASE", "Gaia DR4")
os.makedirs(LIVE, exist_ok=True)
STATE = os.path.join(LIVE, "watch_state.json")
LOCK = os.path.join(LIVE, "job.lock")


def state():
    return json.load(open(STATE)) if os.path.exists(STATE) else dict(phase="waiting", checks=0)


def save(s):
    json.dump(s, open(STATE, "w"), indent=1)


def env():
    e = dict(os.environ); e.pop("PYTHONPATH", None); e["PYTHONWARNINGS"] = "ignore"
    return e


def main():
    s = state(); s["checks"] = s.get("checks", 0) + 1; s["last_check_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report = os.path.join(LIVE, "report", "report.md")
    if s["phase"] == "done":
        save(s); return
    if os.path.exists(report) and not os.path.exists(LOCK):
        md = open(report, encoding="utf-8").read().splitlines()
        keep = [l for l in md if l.startswith("- **") or "verdict" in l or l.startswith("- DR4 source_id") or "K(b)" in l or "in-transit" in l]
        print("Gaia DR4 day-one analysis of TIC 317801367 finished.")
        print("\n".join(keep[:12]))
        print(f"Full report: {report}")
        s["phase"] = "done"; save(s); return
    if s["phase"] == "fetching":
        # job running or crashed: if the lock is older than 2 h, relaunch (fetch is idempotent)
        if os.path.exists(LOCK) and time.time() - os.path.getmtime(LOCK) < 7200:
            save(s); return
    # is DR4 visible?
    r = subprocess.run([PY, "-I", "-W", "ignore", os.path.join(HERE, "fetch_dr4.py"), "--status", "--schema", SCHEMA, "--release", RELEASE,
                        "--out", LIVE], capture_output=True, text=True, env=env(), timeout=600)
    if r.returncode != 0:
        save(s); return     # still waiting: silent
    open(LOCK, "w").write(datetime.now(timezone.utc).isoformat())
    # detached background job (this same file in --job mode), so the cron tick returns immediately
    subprocess.Popen([PY, "-I", "-W", "ignore", os.path.abspath(__file__), "--job"], env=env(), cwd=HERE,
                     creationflags=0x00000008 | 0x00000200, close_fds=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    if s["phase"] != "fetching":
        print(f"Gaia DR4 is live ({SCHEMA} visible). Fetching TIC 317801367 products and running the pre-registered "
              f"day-one analysis now; report will appear in {os.path.join(LIVE, 'report')}.")
    s["phase"] = "fetching"; s["launched_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds"); save(s)


def job():
    """fetch (idempotent) then analyse; always release the lock."""
    try:
        with open(os.path.join(LIVE, "fetch_stdout.log"), "a", encoding="utf-8") as fo:
            subprocess.run([PY, "-I", "-W", "ignore", os.path.join(HERE, "fetch_dr4.py"), "--schema", SCHEMA, "--release", RELEASE,
                            "--out", LIVE], stdout=fo, stderr=subprocess.STDOUT, env=env(), cwd=HERE, timeout=5400)
        s = state(); s["job_attempts"] = s.get("job_attempts", 0) + 1; save(s)
        have = [os.path.isdir(os.path.join(LIVE, f"dl_target_{rt}")) or os.path.exists(os.path.join(LIVE, f"dl_target_{rt}.none"))
                for rt in ("EPOCH_ASTROMETRY", "EPOCH_PARAMETERS_RVS_SINGLE", "EPOCH_PHOTOMETRY")]
        # wait for the epoch products (DataLink is usually the last service to come up) for up to 8 attempts (~2 h)
        if not all(have) and s["job_attempts"] < 8:
            return
        with open(os.path.join(LIVE, "dayone_stdout.log"), "a", encoding="utf-8") as fo:
            subprocess.run([PY, "-I", "-W", "ignore", os.path.join(HERE, "run_day_one.py"), LIVE],
                           stdout=fo, stderr=subprocess.STDOUT, env=env(), cwd=HERE, timeout=5400)
    finally:
        if os.path.exists(LOCK):
            os.remove(LOCK)


if __name__ == "__main__":
    job() if "--job" in sys.argv else main()
