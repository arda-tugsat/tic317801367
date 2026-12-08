"""Novelty check for a star: has anybody already reported a planet / candidate / EB / variable here?

python novelty.py <TIC> [<TIC> ...]
Sources: ExoFOP-TESS target JSON (TOIs, CTOIs, observing notes), NASA Exoplanet Archive (pscomppars + toi, 60"),
SIMBAD (15"), VizieR all-catalog cone (5") with catalogue titles, Gaia DR3 vari_eclipsing_binary (via VizieR I/358).
"""
import json
import sys
import urllib.parse
import urllib.request
import warnings

warnings.filterwarnings("ignore")
from astroquery.mast import Catalogs

UA = {"User-Agent": "Mozilla/5.0 (exo-hunt novelty check)"}


def get(url, timeout=90):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def nea(adql):
    u = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?" + urllib.parse.urlencode({"query": adql, "format": "csv"})
    return get(u).strip()


for tic in map(int, sys.argv[1:]):
    r = Catalogs.query_criteria(catalog="Tic", ID=tic)[0]
    ra, dec, gaia = float(r["ra"]), float(r["dec"]), r["GAIA"]
    print(f"\n=================== TIC {tic}  RA {ra:.5f} Dec {dec:.5f}  Gaia DR3 {gaia}  Tmag {float(r['Tmag']):.2f}")
    # ExoFOP
    try:
        j = json.loads(get(f"https://exofop.ipac.caltech.edu/tess/target.php?id={tic}&json"))
        keys = list(j.keys())
        print("ExoFOP keys:", keys)
        for k in ("tois", "ctois", "toi", "ctoi"):
            if k in j:
                print(f"  ExoFOP {k}: {j[k]}")
        for k in ("observing_notes", "obs_notes", "imaging", "spectroscopy", "time_series", "files", "tags"):
            if k in j and j[k]:
                print(f"  ExoFOP {k}: {str(j[k])[:600]}")
    except Exception as ex:
        print("ExoFOP err", repr(ex)[:200])
    # NASA Exoplanet Archive
    try:
        print("NEA pscomppars <60\":", nea(f"select pl_name,pl_orbper,disc_facility from pscomppars where contains(point('icrs',ra,dec),circle('icrs',{ra},{dec},0.0167))=1").splitlines()[1:] or "none")
        print("NEA toi <60\":", nea(f"select toi,tid,pl_orbper,tfopwg_disp from toi where contains(point('icrs',ra,dec),circle('icrs',{ra},{dec},0.0167))=1").splitlines()[1:] or "none")
    except Exception as ex:
        print("NEA err", repr(ex)[:200])
    # SIMBAD
    try:
        from astroquery.simbad import Simbad
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        s = Simbad()
        s.add_votable_fields("otype")
        t = s.query_region(SkyCoord(ra, dec, unit="deg"), radius=15 * u.arcsec)
        print("SIMBAD 15\":", "none" if t is None or len(t) == 0 else [(str(x["main_id"]), str(x["otype"])) for x in t])
    except Exception as ex:
        print("SIMBAD err", repr(ex)[:200])
    # VizieR: every catalogue with a row within 5"
    try:
        from astroquery.vizier import Vizier
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        v = Vizier(columns=["*"], row_limit=5)
        v.VIZIER_SERVER = "vizier.cfa.harvard.edu"
        tl = v.query_region(SkyCoord(ra, dec, unit="deg"), radius=5 * u.arcsec)
        print(f"VizieR 5\": {len(tl)} catalogue tables")
        for name in tl.keys():
            desc = tl[name].meta.get("description", "")
            flag = any(w in (name + " " + desc).lower() for w in
                       ("eclips", "binar", "variab", "transit", "planet", "toi", "candidate", "period", "rotation", "flare", "vsx", "asas", "atlas", "ztf", "wasp", "hat", "ngts", "kelt", "kepler", "k2"))
            print(f"  {'**' if flag else '  '} {name:28s} {desc[:110]}")
    except Exception as ex:
        print("VizieR err", repr(ex)[:300])
