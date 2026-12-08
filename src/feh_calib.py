"""Calibrated [Fe/H] for TIC 317801367 from the Gaia DR3 GSP-Phot [M/H] (Andrae et al. 2023 MARS calibration, gdr3apcal).

Also calibrates a control sample of GSP-Phot stars with LAMOST DR6... not available offline; instead it reports the calibrated
values for the target from the best GSP-Phot library and the MCMC-free point estimates, plus the spread between libraries.
Output: results/feh_calib_317801367.json
"""
import json, warnings
import numpy as np
import pandas as pd
import pyvo

warnings.filterwarnings("ignore")
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
SID = 2991678303464551808
svc = pyvo.dal.TAPService("https://gaia.aip.de/tap")
cols = ("a.source_id, g.ra, g.dec, g.l, g.b, a.teff_gspphot, a.teff_gspphot_lower, a.teff_gspphot_upper, a.logg_gspphot, a.mh_gspphot, "
        "a.mh_gspphot_lower, a.mh_gspphot_upper, a.azero_gspphot, a.ebpminrp_gspphot, a.ag_gspphot, a.mg_gspphot, a.libname_gspphot")
t = svc.run_sync(f"select {cols} from gaiadr3.astrophysical_parameters as a join gaiadr3.gaia_source as g on a.source_id=g.source_id "
                 f"where a.source_id={SID}").to_table().to_pandas()
print(t.T)
# all-library results (MARCS, PHOENIX) for a library-to-library spread
lib = None
for tab in ("gaiadr3.astrophysical_parameters_supp",):
    try:
        lib = svc.run_sync(f"select source_id, teff_gspphot_marcs, logg_gspphot_marcs, mh_gspphot_marcs, azero_gspphot_marcs, ag_gspphot_marcs, "
                           f"ebpminrp_gspphot_marcs, mg_gspphot_marcs, teff_gspphot_phoenix, logg_gspphot_phoenix, mh_gspphot_phoenix, "
                           f"azero_gspphot_phoenix, ag_gspphot_phoenix, ebpminrp_gspphot_phoenix, mg_gspphot_phoenix, "
                           f"logposterior_gspphot_marcs, logposterior_gspphot_phoenix from {tab} where source_id={SID}").to_table().to_pandas()
        print(lib.T)
    except Exception as e:
        print("supp table failed:", str(e)[:200])

import gdr3apcal
cal = gdr3apcal.GaiaDR3_GSPPhot_cal() if hasattr(gdr3apcal, "GaiaDR3_GSPPhot_cal") else None
if cal is None:
    from gdr3apcal import calibrateGspphot as cg
    cal = cg.GaiaDR3_GSPPhot_cal()
out = {"gspphot": t.iloc[0].to_dict()}
out["feh_calibrated_best_library"] = float(np.ravel(cal.calibrateMetallicity(t))[0])
# propagate the GSP-Phot [M/H] interval through the calibration (lower / upper percentiles)
for k in ("mh_gspphot_lower", "mh_gspphot_upper"):
    tt = t.copy(); tt["mh_gspphot"] = t[k]
    out[f"feh_calibrated_from_{k}"] = float(np.ravel(cal.calibrateMetallicity(tt))[0])
if lib is not None and len(lib):
    for L in ("marcs", "phoenix"):
        tt = pd.DataFrame({"teff_gspphot": lib[f"teff_gspphot_{L}"], "logg_gspphot": lib[f"logg_gspphot_{L}"], "mh_gspphot": lib[f"mh_gspphot_{L}"],
                           "azero_gspphot": lib[f"azero_gspphot_{L}"], "ebpminrp_gspphot": lib[f"ebpminrp_gspphot_{L}"],
                           "ag_gspphot": lib[f"ag_gspphot_{L}"], "mg_gspphot": lib[f"mg_gspphot_{L}"], "libname_gspphot": [L.upper()],
                           "ra": t["ra"], "dec": t["dec"], "l": t["l"], "b": t["b"]})
        try:
            out[f"feh_calibrated_{L}"] = float(np.ravel(cal.calibrateMetallicity(tt))[0])
            out[f"mh_raw_{L}"] = float(lib[f"mh_gspphot_{L}"][0]); out[f"logpost_{L}"] = float(lib[f"logposterior_gspphot_{L}"][0])
        except Exception as e:
            out[f"feh_calibrated_{L}_error"] = str(e)[:200]
print(json.dumps(out, indent=1, default=str))
json.dump(out, open(f"{PROJ}/results/feh_calib_317801367.json", "w"), indent=1, default=str)
