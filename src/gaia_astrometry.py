"""Gaia checks on the astrometric excess of TIC 317801367 (Gaia DR3 2991678303464551808).

A (AIP TAP)   : the star's DR3 record, its DR2 counterpart (PM, excess noise, RUWE from gaiadr2_contrib.ruwe) and the
                DR2 -> DR3 proper-motion difference with conservative error inflation.
B (VizieR I/355 on the CfA mirror; AIP cone queries time out): control sample of look-alike stars around the target,
                split by the duplicated_source flag.
Output: results/gaia_checks_317801367.json
"""
import json, warnings
import numpy as np
import pyvo
from scipy.stats import chi2 as C2, norm

warnings.filterwarnings("ignore")
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
SID = 2991678303464551808
RA, DEC = 89.19579037581262, -17.248902635966477
svc = pyvo.dal.TAPService("https://gaia.aip.de/tap")
q = lambda adql: svc.run_sync(adql).to_table()
val = lambda x: x.item() if hasattr(x, "item") else x
J = {}

# ------------------------------------------------------------------ A. the star, DR3 and DR2
cols = ("source_id, ra, dec, parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error, ruwe, astrometric_excess_noise, "
        "astrometric_excess_noise_sig, astrometric_params_solved, astrometric_matched_transits, visibility_periods_used, "
        "astrometric_n_good_obs_al, astrometric_gof_al, ipd_gof_harmonic_amplitude, ipd_frac_multi_peak, ipd_frac_odd_win, "
        "duplicated_source, scan_direction_strength_k1, scan_direction_strength_k2, scan_direction_mean_k1, scan_direction_mean_k2, "
        "phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, bp_rp, non_single_star, ecl_lon, ecl_lat")
t = q(f"select {cols} from gaiadr3.gaia_source where source_id={SID}")
J["dr3_star"] = {c: val(t[c][0]) for c in t.colnames}
nb = q(f"select dr2_source_id, angular_distance, magnitude_difference from gaiadr3.dr2_neighbourhood where dr3_source_id={SID} order by angular_distance")
J["dr2_neighbourhood"] = [{c: val(r[c]) for c in nb.colnames} for r in nb]
d2id = int(nb["dr2_source_id"][0])
t2 = q(f"select source_id, parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error, astrometric_excess_noise, astrometric_excess_noise_sig, "
       f"astrometric_chi2_al, astrometric_n_good_obs_al, visibility_periods_used, duplicated_source, phot_g_mean_mag from gaiadr2.gaia_source where source_id={d2id}")
dr2 = {c: val(t2[c][0]) for c in t2.colnames}
try:
    r = q(f"select ruwe from gaiadr2_contrib.ruwe where source_id={d2id}")
    dr2["ruwe"] = float(r["ruwe"][0]) if len(r) else None
except Exception as e:
    dr2["ruwe_error"] = str(e)[:200]
J["dr2"] = dr2
s3 = J["dr3_star"]
dpa, dpd = s3["pmra"] - dr2["pmra"], s3["pmdec"] - dr2["pmdec"]
tests = {}
for infl, floor in ((1.0, 0.0), (1.5, 0.05), (2.0, 0.1), (3.0, 0.1), (3.0, 0.2)):
    sa = np.sqrt((infl * dr2["pmra_error"]) ** 2 + s3["pmra_error"] ** 2 + floor ** 2)
    sd = np.sqrt((infl * dr2["pmdec_error"]) ** 2 + s3["pmdec_error"] ** 2 + floor ** 2)
    c2 = (dpa / sa) ** 2 + (dpd / sd) ** 2; p = C2.sf(c2, 2)
    tests[f"dr2err_x{infl}_plus_floor_{floor}"] = dict(chi2=float(c2), p=float(p), gauss_sigma=float(norm.isf(p / 2)) if p > 0 else 99.0)
J["dr2_dr3_pm_test"] = dict(dpm_mas_yr=[dpa, dpd], dpm_total=float(np.hypot(dpa, dpd)), tests=tests,
                            note="DR2 = 22 months (2014.6-2016.4), DR3 = 34 months (2014.6-2017.4): different time averages of the photocentre motion")
print("DR3:", {k: s3[k] for k in ("ruwe", "astrometric_excess_noise", "astrometric_matched_transits", "visibility_periods_used",
                                  "duplicated_source", "ipd_gof_harmonic_amplitude", "phot_rp_mean_mag", "pmra_error", "pmdec_error")})
print("DR2:", {k: dr2.get(k) for k in ("source_id", "ruwe", "ruwe_error", "astrometric_excess_noise", "duplicated_source", "pmra_error", "pmdec_error",
                                       "visibility_periods_used")})
print("PM test:", json.dumps(J["dr2_dr3_pm_test"], indent=0))
json.dump(J, open(f"{PROJ}/results/gaia_checks_317801367.json", "w"), indent=1, default=val)

# ------------------------------------------------------------------ B. control sample from VizieR I/355/gaiadr3
import astropy.units as u
from astropy.coordinates import SkyCoord
from astroquery.vizier import Vizier
V = Vizier(vizier_server="vizier.cfa.harvard.edu", row_limit=-1, timeout=600,
           columns=["Source", "Gmag", "BP-RP", "Plx", "RUWE", "epsi", "sepsi", "Dup", "IPDfmp", "IPDgofha", "NSS"],
           column_filters={"Gmag": "12.6..13.6", "BP-RP": "0.55..0.85", "Plx": "0.9..2.0", "IPDfmp": "<=2", "IPDgofha": "<0.1"})
tab = V.query_region(SkyCoord(RA * u.deg, DEC * u.deg), radius=4 * u.deg, catalog="I/355/gaiadr3")[0]
assert SID in set(int(x) for x in tab["Source"]), "positive control failed: target not returned by the control query"
dup = np.array(tab["Dup"]).astype(int) == 1
ruwe = np.array(tab["RUWE"], float); sepsi = np.array(tab["sepsi"], float); nss = np.array(tab["NSS"], int)
hi = (ruwe >= 1.7576) & (sepsi >= 22.1)


def frac(m, sel):
    n = int(sel.sum()); k = int((m & sel).sum())
    if n == 0:
        return dict(n=0, k=0)
    p = k / n; z = 1.0; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return dict(n=n, k=k, frac=p, lo=max(c - h, 0.0), hi=c + h)


C = {"selection": "VizieR I/355/gaiadr3, 4-deg cone; G 12.6-13.6; BP-RP 0.55-0.85; plx 0.9-2.0 mas; IPDfmp<=2; IPDgofha<0.1 "
                  "(no resolved-double signature); target included (positive control)",
     "N_total": int(len(tab)), "N_dup": int(dup.sum()),
     "dup_true": {"ruwe>=1.758&sepsi>=22": frac(hi, dup), "ruwe>=1.4": frac(ruwe >= 1.4, dup), "median_ruwe": float(np.median(ruwe[dup])) if dup.any() else None},
     "dup_false": {"ruwe>=1.758&sepsi>=22": frac(hi, ~dup), "ruwe>=1.4": frac(ruwe >= 1.4, ~dup), "median_ruwe": float(np.median(ruwe[~dup]))},
     "nss_among_hi": {"dup_true": frac(nss > 0, dup & hi), "dup_false": frac(nss > 0, ~dup & hi)}}
r1, r0 = C["dup_true"]["ruwe>=1.758&sepsi>=22"], C["dup_false"]["ruwe>=1.758&sepsi>=22"]
if r1.get("k", 0) > 0:
    C["artefact_fraction_upper"] = max(0.0, (r1["frac"] - r0["frac"]) / r1["frac"])
J["control"] = C
print(json.dumps(C, indent=1))
json.dump(J, open(f"{PROJ}/results/gaia_checks_317801367.json", "w"), indent=1, default=val)
print("written")
