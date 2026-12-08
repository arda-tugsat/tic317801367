"""External-catalogue checks for a candidate host via VizieR (Gaia archive-independent).

python ext_check.py <TIC> [<TIC> ...]
Reports: Gaia DR3 RUWE / NSS flag / variability flag / RV error, Gaia DR3 eclipsing-binary table,
VSX variables, TESS EB catalogue (Prsa+2022), SIMBAD identifiers, all within small radii.
"""
import json
import sys
import warnings

warnings.filterwarnings("ignore")
import astropy.units as u
from astropy.coordinates import SkyCoord
from astroquery.mast import Catalogs
from astroquery.simbad import Simbad
from astroquery.simbad import conf as simbad_conf
from astroquery.vizier import Vizier
from astroquery.vizier import conf as vizier_conf

# CDS VOTable endpoint returned 404 on 2026-11-30; use the CfA mirrors
vizier_conf.server = "vizier.cfa.harvard.edu"
try:
    simbad_conf.server = "simbad.harvard.edu"
except TypeError:
    pass

out = {}
for tic in sys.argv[1:]:
    rec = {}
    t = Catalogs.query_criteria(catalog="Tic", ID=int(tic))
    ra, dec = float(t["ra"][0]), float(t["dec"][0])
    rec.update(ra=ra, dec=dec, Tmag=float(t["Tmag"][0]), Teff=float(t["Teff"][0]), rad=float(t["rad"][0]),
               mass=float(t["mass"][0]), dist_pc=float(t["d"][0]), gaia=str(t["GAIA"][0]))
    c = SkyCoord(ra, dec, unit="deg")
    v = Vizier(columns=["**"], row_limit=20)
    try:
        g = v.query_region(c, radius=5 * u.arcsec, catalog="I/355/gaiadr3")
        if len(g):
            g = g[0]
            row = g[g["Source"] == int(rec["gaia"])] if rec["gaia"] not in ("", "--") else g[:1]
            row = row if len(row) else g[:1]
            keep = ["Source", "Gmag", "BP-RP", "Plx", "RUWE", "NSS", "VarFlag", "RV", "e_RV", "IPDfmp", "Dup"]
            rec["gaia_dr3"] = {k: (str(row[k][0]) if k in row.colnames else None) for k in keep}
            rec["gaia_within5as"] = int(len(g))
    except Exception as ex:
        rec["gaia_err"] = repr(ex)
    for cat, name, rad in (("I/358/veb", "GaiaDR3_EB", 5), ("B/vsx/vsx", "VSX", 30),
                           ("J/ApJS/258/16", "TESS_EB_Prsa2022", 30)):
        try:
            r = v.query_region(c, radius=rad * u.arcsec, catalog=cat)
            rec[name] = 0 if len(r) == 0 else [dict((k, str(x[k])) for k in r[0].colnames[:8]) for x in r[0][:3]]
        except Exception as ex:
            rec[name] = f"err {ex!r}"
    try:
        s = Simbad.query_region(c, radius=10 * u.arcsec)
        rec["simbad"] = [] if s is None else [str(x) for x in s[s.colnames[0]]][:5]
    except Exception as ex:
        rec["simbad"] = f"err {ex!r}"
    out[tic] = rec
print(json.dumps(out, indent=1))
