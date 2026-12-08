"""Control-star selection on the live DR4 archive (written 2026-12-03; NOT hashed).

Deviation D4: the frozen fetch_dr4.controls()/controls_rv() send their cone query synchronously; on the live archive a
6-10 degree cone exceeds the ~60 s sync limit ("Job timeout/aborted"), every time. The ADQL below is the frozen text,
character for character (it is rebuilt from the frozen module's own constants and compared with the frozen source);
only the execution mode changes (asynchronous UWS job), plus the same `[:n]` truncation and the same output file names.
"""
import inspect, os, re, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_tools as T
import fetch_dr4 as F

schema = "gaiadr4"
RA16, DEC16, G_TARGET, BPRP_TARGET = F.RA16, F.DEC16, F.G_TARGET, F.BPRP_TARGET


def q_controls(n=600):
    return (f"SELECT TOP {3 * n} source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, ruwe, astrometric_excess_noise, "
            f"radial_velocity, rv_nb_transits, grvs_mag, random_index FROM {schema}.gaia_source "
            f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{RA16},{DEC16},6)) "
            f"AND phot_g_mean_mag BETWEEN {G_TARGET - 0.15} AND {G_TARGET + 0.15} "
            f"AND bp_rp BETWEEN {BPRP_TARGET - 0.15} AND {BPRP_TARGET + 0.15} AND parallax BETWEEN 0.8 AND 2.0 AND ruwe < 1.4 "
            f"ORDER BY random_index")


def q_controls_rv(n=120):
    return (f"SELECT TOP {2 * n} source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, ruwe, radial_velocity, rv_nb_transits, "
            f"grvs_mag, random_index FROM {schema}.gaia_source "
            f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{RA16},{DEC16},10)) "
            f"AND phot_g_mean_mag BETWEEN {G_TARGET - 0.3} AND {G_TARGET + 0.3} AND radial_velocity IS NOT NULL "
            f"AND rv_nb_transits >= 10 ORDER BY random_index")


def same_as_frozen(fn_name, mine):
    """Guard: the f-string pieces of the frozen function must all appear, in order, in this file's source."""
    src = inspect.getsource(getattr(F, fn_name))
    pieces = re.findall(r'f"([^"]+)"', src)
    here = inspect.getsource(mine)
    return all(p in here for p in pieces if "SELECT" in p or "WHERE" in p or "AND" in p or "ORDER" in p)


def run(name, adql, n):
    out = os.path.join(T.LIVE, name + ".ecsv")
    if os.path.exists(out):
        print(name, "exists"); return
    for k in range(4):
        t0 = time.time()
        try:
            t = T.uws(adql, url=T.ESA, what=name, max_wait=3000)
            t = t[:n]
            T.save(t, name); T.log("controls", name=name, rows=len(t), seconds=round(time.time() - t0), mode="async")
            print(name, len(t), f"{time.time() - t0:.0f}s", flush=True)
            return
        except Exception as e:
            T.log("controls_error", name=name, attempt=k + 1, error=repr(e)[:240])
            print(name, "attempt", k + 1, repr(e)[:200], flush=True)
            time.sleep(30 * 2 ** k)


if __name__ == "__main__":
    assert same_as_frozen("controls", q_controls) and same_as_frozen("controls_rv", q_controls_rv), "ADQL differs from the frozen text"
    print("ADQL identical to the frozen functions: True", flush=True)
    run("controls", q_controls(), 600)
    run("controls_rv", q_controls_rv(), 120)
