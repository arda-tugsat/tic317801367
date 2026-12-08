"""Targeted VizieR cone search (CfA mirror) of variable-star, EB and transit-candidate catalogues.

python novelty_vizier.py <ra> <dec> [radius_arcsec=10]
"""
import sys
import warnings

warnings.filterwarnings("ignore")
import astropy.units as u
from astropy.coordinates import SkyCoord
from astroquery.vizier import Vizier

CATS = {
    "B/vsx/vsx": "AAVSO VSX variable star index",
    "I/358/vclassre": "Gaia DR3 variability classification",
    "I/358/veb": "Gaia DR3 eclipsing binaries",
    "I/358/vst": "Gaia DR3 short timescale variables",
    "J/A+A/674/A16": "Gaia DR3 eclipsing binary candidates (Mowlavi+2023)",
    "J/A+A/663/A101": "Gaia DR3 transit candidates (Panahi+2022)",
    "II/366": "ASAS-SN variable stars",
    "J/AJ/156/241": "ATLAS variable stars",
    "J/ApJS/249/18": "ZTF periodic variables (Chen+2020)",
    "J/ApJS/258/16": "TESS 2-min eclipsing binaries S1-26 (Prsa+2022)",
    "J/ApJS/279/50": "TESS FFI eclipsing binaries (Kostov+2025)",
    "J/AJ/161/273": "TESS FFI planet candidates via neural net (Olmschenk+2021)",
    "J/MNRAS/498/1726": "DIAmante TESS FFI planet candidates (Montalto+2020)",
    "J/AJ/162/223": "Planet Hunters TESS candidates (Eisner+2021)",
    "J/MNRAS/501/4669": "Planet Hunters TESS CTOIs (Eisner+2021)",
    "J/AJ/163/290": "TESS faint-star search (Kunimoto+2022)",
    "J/ApJS/254/39": "TOI catalog (Guerrero+2021)",
    "J/A+A/652/A120": "TESS OBA eclipsing binaries (IJspeert+2021)",
    "J/MNRAS/510/1716": "WASP-South / TESS EBs",
    "J/AJ/164/111": "TESS single transits / long-period",
    "J/AJ/165/178": "TESS EB catalog",
    "I/345/gaia2": "Gaia DR2",
}
ra, dec = float(sys.argv[1]), float(sys.argv[2])
rad = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
c = SkyCoord(ra, dec, unit="deg")
for server in ("vizier.cfa.harvard.edu", "vizier.cds.unistra.fr"):
    v = Vizier(columns=["*", "_r"], row_limit=10, timeout=120)
    v.VIZIER_SERVER = server
    ok = True
    print(f"--- server {server}")
    for cat, desc in CATS.items():
        try:
            tl = v.query_region(c, radius=rad * u.arcsec, catalog=cat)
            if len(tl) == 0:
                print(f"  {cat:22s} {desc:55s} -> no rows")
            for name in tl.keys():
                t = tl[name]
                cols = [x for x in t.colnames if x.lower() in ("_r", "name", "type", "vartype", "period", "per", "class", "best_class_name", "source", "tic", "toi", "depth", "gmag", "vmag")]
                print(f"  {cat:22s} {desc:55s} -> {len(t)} rows in {name}: {t[cols][:3].pformat(max_width=200) if cols else ''}")
        except Exception as ex:
            print(f"  {cat:22s} ERROR {repr(ex)[:120]}")
            ok = False
    if ok:
        break
