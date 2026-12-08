"""External-catalogue checks for candidate hosts via the CfA VizieR/SIMBAD mirrors (plain HTTP TSV;
the CDS VOTable endpoint and the ESA Gaia archive were down on 2026-11-30).

python extcheck.py <TIC> [<TIC> ...]
"""
import json
import sys
import urllib.parse
import urllib.request
import warnings

warnings.filterwarnings("ignore")
from astroquery.mast import Catalogs

VZ = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
SB = "https://simbad.cfa.harvard.edu/simbad/sim-coo"


def vizier(source, ra, dec, radius_as, out="**"):
    q = {"-source": source, "-c": f"{ra:.6f} {dec:+.6f}", "-c.rs": str(radius_as), "-out": out,
         "-out.max": "20", "-out.add": "_r"}
    url = VZ + "?" + urllib.parse.urlencode(q)
    txt = urllib.request.urlopen(url, timeout=60).read().decode("utf-8", "replace")
    lines = [l for l in txt.splitlines() if l and not l.startswith("#")]
    if len(lines) < 3:
        return []
    hdr = lines[0].split("\t")
    rows = []
    for l in lines[3:]:
        vals = l.split("\t")
        rows.append({h.strip(): v.strip() for h, v in zip(hdr, vals)})
    return rows


def simbad(ra, dec, radius_as=10):
    q = {"Coord": f"{ra:.6f} {dec:+.6f}", "Radius": str(radius_as), "Radius.unit": "arcsec",
         "output.format": "ASCII", "list.idsel": "off", "obj.bibsel": "off"}
    try:
        txt = urllib.request.urlopen(SB + "?" + urllib.parse.urlencode(q), timeout=60).read().decode("utf-8", "replace")
    except Exception as ex:
        return f"err {ex!r}"
    keep = [l.strip() for l in txt.splitlines() if l.strip() and ("Object" in l or "|" in l or "No astronomical" in l)]
    return keep[:12]


out = {}
for tic in sys.argv[1:]:
    rec = {}
    t = Catalogs.query_criteria(catalog="Tic", ID=int(tic))
    ra, dec = float(t["ra"][0]), float(t["dec"][0])
    rec.update(ra=ra, dec=dec, Tmag=float(t["Tmag"][0]), Teff=float(t["Teff"][0]), rad=float(t["rad"][0]),
               mass=float(t["mass"][0]), dist_pc=float(t["d"][0]), gaia=str(t["GAIA"][0]))
    try:
        rec["gaia_dr3_within10as"] = vizier("I/355/gaiadr3", ra, dec, 10,
                                            "Source,Gmag,BP-RP,Plx,RUWE,NSS,VarFlag,RV,e_RV,IPDfmp,Dup")
    except Exception as ex:
        rec["gaia_err"] = repr(ex)
    for src, name, rad in (("I/358/veb", "GaiaDR3_EB", 5), ("B/vsx/vsx", "VSX", 30),
                           ("J/ApJS/258/16/tess-ebs", "TESS_EB_Prsa2022", 30)):
        try:
            rec[name] = vizier(src, ra, dec, rad)
        except Exception as ex:
            rec[name] = f"err {ex!r}"
    rec["simbad_10as"] = simbad(ra, dec)
    out[tic] = rec
print(json.dumps(out, indent=1))
