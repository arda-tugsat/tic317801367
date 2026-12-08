"""Host-star parameter table for TIC 317801367 from primary catalogues -> results/host_317801367.json
TIC v8.2 (MAST), Gaia DR3 gaia_source + astrophysical_parameters (GSP-Phot, FLAME) via the AIP TAP mirror."""
import json
import warnings

warnings.filterwarnings("ignore")
import numpy as np
from astroquery.mast import Catalogs
import pyvo

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
out = {}
tic = Catalogs.query_criteria(catalog="Tic", ID=317801367).to_pandas().iloc[0]
keep = ["ID", "ra", "dec", "Tmag", "e_Tmag", "Vmag", "e_Vmag", "Bmag", "Jmag", "e_Jmag", "Hmag", "e_Hmag", "Kmag", "e_Kmag",
        "w1mag", "w2mag", "w3mag", "gaiamag", "gaiabp", "gaiarp", "Teff", "e_Teff", "logg", "e_logg", "MH", "e_MH", "rad", "e_rad",
        "mass", "e_mass", "rho", "e_rho", "lum", "e_lum", "d", "e_d", "ebv", "e_ebv", "lumclass", "contratio", "pmRA", "pmDEC",
        "TWOMASS", "GAIA", "plx", "e_plx"]
out["tic"] = {k: (None if (isinstance(tic[k], float) and np.isnan(tic[k])) else (tic[k].item() if hasattr(tic[k], "item") else tic[k]))
              for k in keep if k in tic.index}
print("TIC v8.2:", {k: out["tic"][k] for k in ("Tmag", "Vmag", "Jmag", "Kmag", "Teff", "e_Teff", "logg", "MH", "rad", "e_rad",
                                               "mass", "e_mass", "rho", "lum", "d", "e_d", "ebv", "contratio")})
s = pyvo.dal.TAPService("https://gaia.aip.de/tap")
q = ("SELECT g.source_id, g.phot_g_mean_mag, g.bp_rp, g.radial_velocity, g.radial_velocity_error, g.rv_nb_transits, "
     "g.vbroad, g.vbroad_error, g.phot_variable_flag, g.non_single_star, g.ruwe, g.parallax, g.parallax_error, "
     "a.teff_gspphot, a.teff_gspphot_lower, a.teff_gspphot_upper, a.logg_gspphot, a.mh_gspphot, a.mh_gspphot_lower, a.mh_gspphot_upper, "
     "a.radius_gspphot, a.distance_gspphot, a.ag_gspphot, a.ebpminrp_gspphot, "
     "a.radius_flame, a.radius_flame_lower, a.radius_flame_upper, a.mass_flame, a.mass_flame_lower, a.mass_flame_upper, "
     "a.lum_flame, a.lum_flame_lower, a.lum_flame_upper, a.age_flame, a.age_flame_lower, a.age_flame_upper, a.evolstage_flame, "
     "a.teff_gspspec, a.mh_gspspec, a.vsini_esphs, a.classprob_dsc_combmod_star "
     "FROM gaiadr3.gaia_source AS g LEFT JOIN gaiadr3.astrophysical_parameters AS a ON g.source_id = a.source_id "
     "WHERE g.source_id = 2991678303464551808")
r = s.search(q).to_table().to_pandas().iloc[0]
out["gaia"] = {k: (None if (isinstance(v, float) and np.isnan(v)) else (v.item() if hasattr(v, "item") else v)) for k, v in r.items()}
for k, v in out["gaia"].items():
    print(f"   gaia {k:28s} {v}")
json.dump(out, open(f"{PROJ}/results/host_317801367.json", "w"), indent=1, default=str)
print("saved")
