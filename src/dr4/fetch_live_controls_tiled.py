"""Control-star selection on the live DR4 archive (written 2026-12-03; NOT hashed). Supersedes fetch_live_controls.py
(async variant; the archive aborts async statements after ~55 s as well).

Deviation D4. The frozen fetch_dr4.controls()/controls_rv() send ONE cone query of radius 6 / 10 degrees. On the live
archive every statement is cancelled after ~55 s (sync AND async: "canceling statement due to user request,
duration: 54990 ms"), and that cone needs longer. The SELECTION is reproduced exactly instead of being changed:

  frozen:  SELECT TOP 3n ... WHERE cone(R) AND <filters> ORDER BY random_index   ->  first n rows
  here:    the same <filters> on small overlapping circles that tile the cone (each ~6 s), union by source_id,
           exact great-circle cut at R, sort by random_index, first n rows.

Both give "the n matching stars with the smallest random_index inside the cone", i.e. the same stars. The filter text
is asserted to be present in the frozen module's source, so the two cannot drift apart.
"""
import inspect, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_tools as T
import fetch_dr4 as F

schema = "gaiadr4"
RA16, DEC16, G_TARGET, BPRP_TARGET = F.RA16, F.DEC16, F.G_TARGET, F.BPRP_TARGET

SPEC = {
    "controls": dict(
        fn="controls", R=6.0, n=600, d=1.6, r=1.25,
        cols="source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, ruwe, astrometric_excess_noise, radial_velocity, rv_nb_transits, grvs_mag, random_index",
        where=(f"AND phot_g_mean_mag BETWEEN {G_TARGET - 0.15} AND {G_TARGET + 0.15} "
               f"AND bp_rp BETWEEN {BPRP_TARGET - 0.15} AND {BPRP_TARGET + 0.15} AND parallax BETWEEN 0.8 AND 2.0 AND ruwe < 1.4 "),
        frozen_pieces=["AND phot_g_mean_mag BETWEEN {G_TARGET - 0.15} AND {G_TARGET + 0.15} ",
                       "AND bp_rp BETWEEN {BPRP_TARGET - 0.15} AND {BPRP_TARGET + 0.15} AND parallax BETWEEN 0.8 AND 2.0 AND ruwe < 1.4 ",
                       "CIRCLE('ICRS',{RA16},{DEC16},6)", "ORDER BY random_index", "t = t[:n]"]),
    "controls_rv": dict(
        fn="controls_rv", R=10.0, n=120, d=2.4, r=1.8,
        cols="source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, ruwe, radial_velocity, rv_nb_transits, grvs_mag, random_index",
        where=(f"AND phot_g_mean_mag BETWEEN {G_TARGET - 0.3} AND {G_TARGET + 0.3} AND radial_velocity IS NOT NULL "
               f"AND rv_nb_transits >= 10 "),
        frozen_pieces=["AND phot_g_mean_mag BETWEEN {G_TARGET - 0.3} AND {G_TARGET + 0.3} AND radial_velocity IS NOT NULL ",
                       "AND rv_nb_transits >= 10 ORDER BY random_index", "CIRCLE('ICRS',{RA16},{DEC16},10)", "t = t[:n]"]),
}


def tiles(R, d, r):
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    c = SkyCoord(RA16 * u.deg, DEC16 * u.deg, frame="icrs")
    k = int(np.ceil((R + r) / d))
    out = []
    for i in range(-k, k + 1):
        for j in range(-k, k + 1):
            if np.hypot(i * d, j * d) <= R + r:
                p = SkyCoord(lon=i * d * u.deg, lat=j * d * u.deg, frame=c.skyoffset_frame()).transform_to("icrs")
                out.append((float(p.ra.deg), float(p.dec.deg)))
    return out


def run(name):
    from astropy.table import Table, vstack, unique
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    sp = SPEC[name]
    out = os.path.join(T.LIVE, name + ".ecsv")
    if os.path.exists(out):
        print(name, "exists"); return
    src = inspect.getsource(getattr(F, sp["fn"]))
    assert all(p in src for p in sp["frozen_pieces"]), f"{name}: the frozen selection text changed"
    part_dir = os.path.join(T.LIVE, f"_{name}_tiles"); os.makedirs(part_dir, exist_ok=True)
    tl = tiles(sp["R"], sp["d"], sp["r"])
    print(f"{name}: {len(tl)} tiles of radius {sp['r']} deg cover the {sp['R']}-deg cone", flush=True)
    parts = []
    for k, (ra, dec) in enumerate(tl):
        pf = os.path.join(part_dir, f"tile_{k:03d}.ecsv")
        if os.path.exists(pf):
            parts.append(Table.read(pf)); continue
        q = (f"SELECT {sp['cols']} FROM {schema}.gaia_source "
             f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra},{dec},{sp['r']})) {sp['where']}")
        t, _ = T.tap_retry(q, f"{name}_tile{k}", tries=6, base=6.0, timeout=120)
        t.write(pf, format="ascii.ecsv", overwrite=True); parts.append(t)
        if k % 10 == 0:
            print(f"  tile {k + 1}/{len(tl)}: {len(t)} rows", flush=True)
        time.sleep(1.0)
    allt = vstack([p for p in parts if len(p)], metadata_conflicts="silent")
    allt = unique(allt, keys="source_id")
    c0 = SkyCoord(RA16 * u.deg, DEC16 * u.deg)
    sep = c0.separation(SkyCoord(np.asarray(allt["ra"], float) * u.deg, np.asarray(allt["dec"], float) * u.deg)).deg
    inside = allt[sep <= sp["R"]]
    inside.sort("random_index")
    sel = inside[:sp["n"]]
    T.save(sel, name)
    T.log("controls", name=name, tiles=len(tl), union=len(allt), in_cone=len(inside), kept=len(sel), mode="tiled")
    print(f"{name}: union {len(allt)}, inside the {sp['R']}-deg cone {len(inside)}, kept the {len(sel)} with the smallest random_index", flush=True)


if __name__ == "__main__":
    for nm in (sys.argv[1:] or ["controls", "controls_rv"]):
        run(nm)
