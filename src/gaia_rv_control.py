"""(1) Gaia DR3 RV diagnostics and line broadening of TIC 317801367; (2) per-star control arrays for simulator calibration.

Control = same look-alike selection as gaia_astrometry.py (VizieR I/355/gaiadr3 on the CfA mirror, 4-deg cone, G 12.6-13.6,
BP-RP 0.55-0.85, plx 0.9-2.0 mas, IPDfmp<=2, IPDgofha<0.1), with DR2 proper motions from AIP by source_id.
The RV control uses the same selection plus an RV measurement, to place the target's RV scatter among look-alike stars.
Outputs: results/gaia_rv_317801367.json, exo-hunt/fresh/gaia_control_stars.csv
"""
import csv, json, warnings
import numpy as np
import pyvo
import astropy.units as u
from astropy.coordinates import SkyCoord
from astroquery.vizier import Vizier

warnings.filterwarnings("ignore")
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
FRESH = "C:/Users/tugsat/AppData/Local/exo-hunt/fresh"
SID = 2991678303464551808
C0 = SkyCoord(89.19579037581262 * u.deg, -17.248902635966477 * u.deg)
svc = pyvo.dal.TAPService("https://gaia.aip.de/tap")
val = lambda x: x.item() if hasattr(x, "item") else x

cols = ("grvs_mag, grvs_mag_error, rv_method_used, rv_nb_transits, rv_nb_deblended_transits, rv_visibility_periods_used, "
        "rv_expected_sig_to_noise, rv_renormalised_gof, rv_chisq_pvalue, rv_time_duration, rv_amplitude_robust, rv_template_teff, "
        "rv_template_logg, rv_template_fe_h, rv_atm_param_origin, radial_velocity, radial_velocity_error, vbroad, vbroad_error, "
        "vbroad_nb_transits, phot_variable_flag, has_epoch_rv, has_epoch_photometry")
t = svc.run_sync(f"select {cols} from gaiadr3.gaia_source where source_id={SID}").to_table()
star = {c: val(t[c][0]) for c in t.colnames}
print("TARGET:", json.dumps(star, indent=0, default=str))

# --- per-star control (astrometry) -------------------------------------------------------------------------------
V = Vizier(vizier_server="vizier.cfa.harvard.edu", row_limit=-1, timeout=600,
           columns=["Source", "Gmag", "BP-RP", "RUWE", "epsi", "sepsi", "Dup", "pmRA", "pmDE", "NSS", "RV", "e_RV"],
           column_filters={"Gmag": "12.6..13.6", "BP-RP": "0.55..0.85", "Plx": "0.9..2.0", "IPDfmp": "<=2", "IPDgofha": "<0.1"})
tab = V.query_region(C0, radius=4 * u.deg, catalog="I/355/gaiadr3")[0]
ids = [int(s) for s in tab["Source"]]
assert SID in ids
dr2 = {}
for j in range(0, len(ids), 400):
    r = svc.run_sync("select source_id, pmra, pmdec from gaiadr2.gaia_source where source_id in (%s)" % ",".join(map(str, ids[j:j + 400]))).to_table()
    for s, a, d in zip(r["source_id"], r["pmra"], r["pmdec"]):
        dr2[int(s)] = (float(a), float(d))
with open(f"{FRESH}/gaia_control_stars.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["source_id", "G", "bp_rp", "ruwe", "aen", "aen_sig", "dup", "nss", "dpm"])
    n = 0
    for r in tab:
        s = int(r["Source"])
        if s not in dr2:
            continue
        dpm = float(np.hypot(float(r["pmRA"]) - dr2[s][0], float(r["pmDE"]) - dr2[s][1]))
        w.writerow([s, float(r["Gmag"]), float(r["BP-RP"]), float(r["RUWE"]), float(r["epsi"]), float(r["sepsi"]), int(r["Dup"]), int(r["NSS"]), dpm])
        n += 1
print("control stars written:", n, "of", len(tab))

# --- RV-scatter control among stars with a Gaia RV of similar grvs_mag (AIP by source_id) -------------------------------
rvrows = []
for j in range(0, len(ids), 400):
    r = svc.run_sync("select source_id, grvs_mag, rv_method_used, rv_nb_transits, rv_chisq_pvalue, rv_renormalised_gof, rv_amplitude_robust, "
                     "radial_velocity_error, rv_template_teff, vbroad, ruwe from gaiadr3.gaia_source where radial_velocity is not null and "
                     "source_id in (%s)" % ",".join(map(str, ids[j:j + 400]))).to_table()
    rvrows += [{c: val(x[c]) for c in r.colnames} for x in r]
g0 = star["grvs_mag"]
sim = [x for x in rvrows if x["grvs_mag"] is not None and abs(x["grvs_mag"] - g0) < 0.3]
def pct(key):
    v = np.array([x[key] for x in sim if x[key] is not None and np.isfinite(x[key])], float)
    if not len(v) or star.get(key) is None:
        return None
    return dict(n=int(len(v)), target=star[key], percentile=float((v < star[key]).mean() * 100), median=float(np.median(v)),
                p16_84=np.percentile(v, [16, 84]).tolist())
rvc = {"n_rv": len(rvrows), "n_similar_grvs": len(sim),
       "method_counts": {str(k): sum(1 for x in sim if x["rv_method_used"] == k) for k in (1, 2)},
       "radial_velocity_error": pct("radial_velocity_error"), "rv_amplitude_robust": pct("rv_amplitude_robust"),
       "rv_renormalised_gof": pct("rv_renormalised_gof"), "rv_chisq_pvalue": pct("rv_chisq_pvalue"), "vbroad": pct("vbroad")}
print("RV CONTROL:", json.dumps(rvc, indent=1))
json.dump({"target": star, "rv_control": rvc}, open(f"{PROJ}/results/gaia_rv_317801367.json", "w"), indent=1, default=str)
print("written")
