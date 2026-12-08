"""Prepare a DR4-day population test: how many TESS giant-planet candidates are really stars, judged by Gaia DR4 epoch RVs
at each candidate's own TESS ephemeris (idea 8 in research/04_ideas.md).

Sample (ExoFOP TOI table, fresh/toi.csv): 6 < Rp < 30 R_earth, 0.5 < P < 40 d, Tmag <= 13.8; matched to Gaia DR3
(ARI TAP mirror, upload + 3" cone at epoch 2016 after proper-motion propagation from J2000), kept if DR3 grvs_mag <= 14
(DR4 publishes epoch RVs for external_apparent_grvs <= 14). Categories from TFOPWG disposition:
  KP/CP  -> known planets  = negative controls (K should be ~0 at Gaia precision)
  FP     -> false positives = mostly eclipsing binaries, positive controls when stellar-mass
  PC/APC -> candidates      = the measurement
Output: results/dr4_population_sample.csv (TOI, TIC, DR3 source_id, ephemeris, Rp, Tmag, G, grvs, DR3 RV error, nb transits, category).
"""
import os, sys, io
import numpy as np
import pandas as pd

FRESH = "C:/Users/tugsat/AppData/Local/exo-hunt/fresh"
OUT = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/results/dr4_population_sample.csv"
t = pd.read_csv(f"{FRESH}/toi.csv", comment="#", low_memory=False)
m = (t["Planet Radius (R_Earth)"].between(6, 30)) & (t["Period (days)"].between(0.5, 40)) & (t["TESS Mag"] <= 13.8)
s = t[m].copy()
cat = s["TFOPWG Disposition"].fillna("").astype(str).str.upper()
s["category"] = np.select([cat.isin(["KP", "CP"]), cat.eq("FP"), cat.isin(["PC", "APC", ""])], ["planet", "false_positive", "candidate"], "other")
# propagate J2000 -> J2016 for the cone match (TIC positions are epoch 2000)
dt = 16.0
pmra = s["PM RA (mas/yr)"].fillna(0).values; pmde = s["PM Dec (mas/yr)"].fillna(0).values
s["ra16"] = s["RA"].values if np.issubdtype(s["RA"].dtype, np.number) else np.nan
if not np.issubdtype(s["RA"].dtype, np.number):
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    c = SkyCoord(s["RA"].values, s["Dec"].values, unit=(u.hourangle, u.deg))
    s["ra2000"], s["de2000"] = c.ra.deg, c.dec.deg
else:
    s["ra2000"], s["de2000"] = s["RA"].values, s["Dec"].values
s["ra16"] = s["ra2000"] + pmra * dt / 3.6e6 / np.cos(np.radians(s["de2000"]))
s["de16"] = s["de2000"] + pmde * dt / 3.6e6
print("selected TOIs:", len(s), s["category"].value_counts().to_dict(), flush=True)

import pyvo
from astropy.table import Table
up = Table(dict(toi=s["TOI"].values.astype(float), ra=s["ra16"].values, dec=s["de16"].values, tmag=s["TESS Mag"].values))
svc = pyvo.dal.TAPService("https://gaia.ari.uni-heidelberg.de/tap")
q = """SELECT u.toi, g.source_id, g.phot_g_mean_mag, g.grvs_mag, g.rv_nb_transits, g.radial_velocity, g.radial_velocity_error,
       g.ruwe, g.bp_rp, DISTANCE(POINT('ICRS', u.ra, u.dec), POINT('ICRS', g.ra, g.dec))*3600 AS sep
FROM TAP_UPLOAD.u AS u JOIN gaiadr3.gaia_source AS g
ON 1 = CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', u.ra, u.dec, 3.0/3600))"""
res = svc.run_sync(q, uploads={"u": up}, maxrec=100000).to_table().to_pandas()
print("DR3 matches:", len(res), flush=True)
# keep the brightest match per TOI that is consistent with Tmag (G - T between -0.5 and 2)
res = res.merge(s[["TOI", "TESS Mag"]].rename(columns={"TOI": "toi"}), on="toi", how="left")
res["dGT"] = res["phot_g_mean_mag"] - res["TESS Mag"]
res = res[res["dGT"].between(-0.5, 2.0)].sort_values(["toi", "phot_g_mean_mag"]).groupby("toi").head(1)
s2 = s.merge(res.drop(columns=["TESS Mag", "dGT"]).rename(columns={"toi": "TOI"}), on="TOI", how="inner")
s2 = s2[s2["grvs_mag"].notna() & (s2["grvs_mag"] <= 14.0)]
cols = ["TOI", "TIC ID", "source_id", "category", "TFOPWG Disposition", "Period (days)", "Period (days) err", "Epoch (BJD)",
        "Epoch (BJD) err", "Planet Radius (R_Earth)", "Stellar Mass (M_Sun)", "TESS Mag", "phot_g_mean_mag", "grvs_mag",
        "rv_nb_transits", "radial_velocity", "radial_velocity_error", "ruwe", "bp_rp", "sep"]
s2[cols].to_csv(OUT, index=False)
print("final sample (grvs <= 14):", len(s2), s2["category"].value_counts().to_dict())
print("per-epoch RV error estimate (DR3 err*sqrt(n)) median by category:",
      (s2["radial_velocity_error"] * np.sqrt(s2["rv_nb_transits"])).groupby(s2["category"]).median().round(2).to_dict())
