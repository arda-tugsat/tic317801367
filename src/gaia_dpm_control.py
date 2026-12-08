"""Empirical calibration of the DR2 -> DR3 proper-motion change for look-alike stars around TIC 317801367.

Same control selection as gaia_astrometry.py (VizieR I/355/gaiadr3, CfA mirror, 4-deg cone, G 12.6-13.6, BP-RP 0.55-0.85,
plx 0.9-2.0 mas, IPDfmp<=2, IPDgofha<0.1), matched by source_id to Gaia DR2 (I/345/gaia2). For each star:
dpm = |mu_DR3 - mu_DR2|. Rates of dpm >= 0.798 mas/yr (the target's value) are tabulated by RUWE class and by the
duplicated_source flag. This calibrates (i) how often ordinary single-looking stars show such a change (false-alarm rate of
the test) and (ii) whether the duplicate flag itself produces proper-motion jumps.
Updates results/gaia_checks_317801367.json under 'dpm_control'.
"""
import json, warnings
import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astroquery.vizier import Vizier

warnings.filterwarnings("ignore")
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
SID = 2991678303464551808
C0 = SkyCoord(89.19579037581262 * u.deg, -17.248902635966477 * u.deg)
J = json.load(open(f"{PROJ}/results/gaia_checks_317801367.json"))
DPM_T = J["dr2_dr3_pm_test"]["dpm_total"]

v3 = Vizier(vizier_server="vizier.cfa.harvard.edu", row_limit=-1, timeout=600,
            columns=["Source", "Gmag", "RUWE", "sepsi", "Dup", "pmRA", "pmDE", "e_pmRA", "e_pmDE"],
            column_filters={"Gmag": "12.6..13.6", "BP-RP": "0.55..0.85", "Plx": "0.9..2.0", "IPDfmp": "<=2", "IPDgofha": "<0.1"})
t3 = v3.query_region(C0, radius=4 * u.deg, catalog="I/355/gaiadr3")[0]
# DR2 by source_id on AIP (indexed; the VizieR I/345 cone query returned nothing). Most sources keep their id DR2->DR3.
import pyvo
svc = pyvo.dal.TAPService("https://gaia.aip.de/tap")
allids = [int(s) for s in t3["Source"]]
parts = []
for j in range(0, len(allids), 400):
    chunk = ",".join(str(x) for x in allids[j:j + 400])
    parts.append(svc.run_sync(f"select source_id, pmra, pmdec from gaiadr2.gaia_source where source_id in ({chunk})").to_table())
import astropy.table as at
t2 = at.vstack(parts)
t2.rename_columns(["source_id", "pmra", "pmdec"], ["Source", "pmRA", "pmDE"])
print("DR2 rows returned:", len(t2), "of", len(allids))
i2 = {int(s): k for k, s in enumerate(t2["Source"])}
rows = []
for r in t3:
    s = int(r["Source"])
    if s not in i2:
        continue
    k = i2[s]
    da, dd = float(r["pmRA"]) - float(t2["pmRA"][k]), float(r["pmDE"]) - float(t2["pmDE"][k])
    rows.append((s, float(r["RUWE"]), float(r["sepsi"]), int(r["Dup"]), np.hypot(da, dd)))
A = np.array([x[1:] for x in rows]); ids = np.array([x[0] for x in rows], dtype=np.int64)
assert SID in set(ids.tolist()), "positive control failed: target missing from the DR2-DR3 match"
ruwe, sepsi, dup, dpm = A[:, 0], A[:, 1], A[:, 2].astype(bool), A[:, 3]
print("matched DR2-DR3:", len(ids), "of", len(t3), "| target dpm =", float(dpm[ids == SID][0]))


def rate(sel):
    n = int(sel.sum()); k = int((sel & (dpm >= DPM_T)).sum())
    return dict(n=n, k=k, frac=k / n if n else None)


normal = ruwe < 1.2
high = (ruwe >= 1.7576) & (sepsi >= 22.1)
out = {"N_matched": int(len(ids)), "threshold_mas_yr": DPM_T,
       "ruwe<1.2 & dup=F": rate(normal & ~dup), "ruwe<1.2 & dup=T": rate(normal & dup),
       "1.2<=ruwe<1.758": rate((ruwe >= 1.2) & ~high), "high & dup=F": rate(high & ~dup), "high & dup=T": rate(high & dup),
       "median_dpm": {"ruwe<1.2": float(np.median(dpm[normal])), "high": float(np.median(dpm[high]))},
       "target_rank_among_high": float((dpm[high] < DPM_T).mean())}
J["dpm_control"] = out
print(json.dumps(out, indent=1))
json.dump(J, open(f"{PROJ}/results/gaia_checks_317801367.json", "w"), indent=1)
