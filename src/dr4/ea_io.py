"""Gaia DR4 epoch astrometry: loading and CCD-level design data.

Format (DR4 draft data model, section 3.1; pre-release VOTable 2026-06-26): one row per FoV transit with
10-element per-CCD arrays (CCD 0 = sky mapper, 1-9 = AF1-AF9). The along-scan observable is
centroid_pos_al (local-plane coordinate w of the image centroid relative to the reference point ra0/dec0, mas),
modelled for a single star as
    w = da* sin(theta) + dd cos(theta) + plx * f_plx + t (mu_a* sin(theta) + mu_d cos(theta)) [+ colour term]
with theta = scan_pos_angle and t in Julian years from the reference epoch J2017.5 (TCB).
ESA's gaiasupdate (github.com/esa/gaia-supdate) is used for the AGIS-like loading/filtering, so the CCD-level
table here is exactly what ESA's own source-update code consumes.
"""
import numpy as np
import pandas as pd
from astropy.table import Table

DR4_REF_JYEAR = 2017.5


def read_votable(path):
    return Table.read(path, format="votable").to_pandas()


def ccd_table(df_source, use_agis_filter=True, drop_sm=True):
    """Explode one source's epoch_astrometry rows to CCD level with gaiasupdate and return the columns needed
    for fitting: t_yr (rel. J2017.5, barycentric), sin/cos theta, parallax factor, w, sigma_w, transit_id, ccd."""
    from gaiasupdate.epoch_astrometry import GaiaEpochAstrometryArchive
    ea = GaiaEpochAstrometryArchive.from_dataframe(df_source.copy())
    acc = ea.epoch_data.epochastrometryarchive
    if use_agis_filter:
        ea.epoch_data = acc.filter_on_used_by_agis()
    acc = ea.epoch_data.epochastrometryarchive
    acc.sort_by_column("obs_time_tcb")
    acc.set_relative_time()
    ea.epoch_data = acc.set_scan_angle_derived_columns()
    d = ea.epoch_data
    out = pd.DataFrame({
        "transit_id": d["transit_id"].astype(np.int64).values,
        "t_yr": d["relative_time_year"].astype(float).values,
        "sin_t": d["sin_theta"].astype(float).values,
        "cos_t": d["cos_theta"].astype(float).values,
        "pf": d["parallax_factor_al"].astype(float).values,
        "w": d["centroid_pos_al"].astype(float).values,
        "sig": d["centroid_pos_error_al"].astype(float).values,
    })
    for c in ("ccd_number", "ccd", "ccd_index"):
        if c in d.columns:
            out["ccd"] = d[c].values
            break
    if "colour_factor_al" in d.columns:
        out["cf"] = d["colour_factor_al"].astype(float).values
    exn = d["agis_source_excess_noise"].astype(float).values if "agis_source_excess_noise" in d.columns else None
    out = out[np.isfinite(out["w"]) & np.isfinite(out["sig"]) & (out["sig"] > 0)].reset_index(drop=True)
    meta = {"agis_source_excess_noise": float(np.nanmedian(exn)) if exn is not None else np.nan,
            "n_ccd": int(len(out)), "n_transits": int(out["transit_id"].nunique())}
    return out, meta
