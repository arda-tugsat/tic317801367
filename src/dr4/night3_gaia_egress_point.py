"""EXPLORATORY (2026-12-04, third referee round; NOT pre-registered).

How good is the Gaia epoch on the egress of the transit of 2017-11-11? The frozen script (run_day_one.py, block D) gives every
epoch of a band the same error, the robust scatter of the out-of-transit epochs. The third science referee pointed out that the
catalogue error of the egress epoch is much larger than typical and that one of its CCD fluxes disagrees with the others.
This script reads the epoch photometry and the per-CCD photometry of the live download and reports
  - the catalogue error of every epoch in mmag, the additional scatter ("floor") that makes the out-of-transit epochs of a
    band scatter by one standard deviation, and the resulting error of each in-transit point;
  - for the G band, the fluxes of the single astrometric-field CCDs of each visit, each divided by the out-of-transit median
    of its CCD strip: their scatter within a visit, and for the egress visit the mean of all, the median, and the mean without
    the most deviant CCD.
Output: results/dr4_night3_gaia_egress_point.json
"""
import glob, json, os, sys
import numpy as np
from astropy.table import Table
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_day_one as R          # frozen code: used for its time conversion and ephemeris constants only
import night2_precession as N
LIVE = N.LIVE; PROJ = N.PROJ
REP = json.load(open(f"{LIVE}/report_run2_controls/report.json"))["D"]
ep = Table.read(glob.glob(f"{LIVE}/dl_target_EPOCH_PHOTOMETRY/*.xml")[0], format="votable")
arr = lambda c: np.ma.filled(np.ma.asarray(ep[c], dtype=float), np.nan)
out = dict(bands={})
for band, tcol, fcol, ecol, mcol in (("G", "g_obs_time", "g_flux", "g_flux_error", "g_mag"), ("BP", "bp_obs_time", "bp_flux", "bp_flux_error", "bp_mag"), ("RP", "rp_obs_time", "rp_flux", "rp_flux_error", "rp_mag")):
    t = R.tcb2tdb(arr(tcol) + R.JD_OFF); m = arr(mcol); fe = 2.5e3 / np.log(10) * arr(ecol) / arr(fcol); ok = np.isfinite(t) & np.isfinite(m); t, m, fe = t[ok], m[ok], fe[ok]; tid = np.asarray(ep["transit_id"])[ok]
    n = np.round((t - R.T0_B) / R.P_B); dt = t - (R.T0_B + n * R.P_B); intr = np.abs(dt) < R.T14 / 2; oot = np.abs(dt) > R.T14
    med = np.median(m[oot]); res = 1e3 * (m - med); mad = 1.4826 * np.median(np.abs(res[oot]))
    assert abs(mad - REP[band]["oot_robust_sd_mmag"]) < 1e-6 and intr.sum() == len(REP[band]["in_transit"]), (band, mad)      # the same selection as the frozen script
    # floor: additional scatter, in quadrature, that gives the out-of-transit epochs a robust scatter of 1 in units of their error
    lo, hi = 0.0, 10.0
    for _ in range(60):
        fl = 0.5 * (lo + hi); z = res[oot] / np.hypot(fe[oot], fl); s = 1.4826 * np.median(np.abs(z - np.median(z)))
        lo, hi = (fl, hi) if s > 1 else (lo, fl)
    floor = 0.5 * (lo + hi)
    pts = []
    for i in np.where(intr)[0]:
        pts.append(dict(bjd_tdb=float(t[i]), dt_h=float(dt[i] * 24), dmag_mmag=float(res[i]), catalogue_error_mmag=float(fe[i]), error_with_floor_mmag=float(np.hypot(fe[i], floor)),
                        frac_epochs_with_smaller_error=float(np.mean(fe < fe[i])), transit_id=int(tid[i])))
    big = oot & (fe >= 2.0)
    out["bands"][band] = dict(n=int(len(m)), oot_robust_sd_mmag=float(mad), median_catalogue_error_mmag=float(np.median(fe)), floor_mmag=float(floor), in_transit=pts,
                              oot_epochs_with_error_ge_2mmag=dict(n=int(big.sum()), abs_residuals_mmag=[float(abs(x)) for x in res[big]], catalogue_errors_mmag=[float(x) for x in fe[big]]),
                              oot_scatter_worst_fifth_mmag=float(np.std(res[oot][fe[oot] >= np.percentile(fe[oot], 80)])), oot_scatter_rest_mmag=float(np.std(res[oot][fe[oot] < np.percentile(fe[oot], 80)])))
    b = out["bands"][band]
    print(f"{band}: {b['n']} epochs; scatter {mad:.2f} mmag; median catalogue error {b['median_catalogue_error_mmag']:.2f} mmag; floor {floor:.2f} mmag; in transit: "
          + "; ".join(f"dt {p['dt_h']:+.2f} h: {p['dmag_mmag']:+.2f} mmag, catalogue error {p['catalogue_error_mmag']:.2f} (larger than {100 * p['frac_epochs_with_smaller_error']:.0f} % of epochs), with floor {p['error_with_floor_mmag']:.2f}" for p in pts))
    if band == "G":
        print(f"   out-of-transit epochs with a catalogue error of 2 mmag or more: {b['oot_epochs_with_error_ge_2mmag']}; scatter of the fifth with the largest errors {b['oot_scatter_worst_fifth_mmag']:.2f} mmag, of the rest {b['oot_scatter_rest_mmag']:.2f}")
        g_t, g_dt, g_oot, g_tid = t, dt, oot, tid
# ---- per-CCD fluxes of the G band
cc = Table.read(glob.glob(f"{LIVE}/dl_target_EPOCH_PHOTOMETRY_CCD/*.xml")[0], format="votable")
AF = np.array([np.ma.filled(np.ma.asarray(r, dtype=float), np.nan) for r in cc["af_flux"]]); ctid = np.asarray(cc["transit_id"]); AF[AF <= 0] = np.nan
is_oot = np.array([bool(g_oot[np.where(g_tid == i)[0][0]]) if i in set(g_tid.tolist()) else False for i in ctid])
strip = np.nanmedian(AF[is_oot], axis=0); rel = AF / strip[None, :]; dm = -2.5e3 * np.log10(rel)                       # mmag relative to the median of the same CCD strip; positive = fainter
sc = np.array([np.nanstd(r, ddof=1) if np.isfinite(r).sum() >= 4 else np.nan for r in dm])
eg = out["bands"]["G"]["in_transit"]; res_ccd = {}
for nm, p in (("flat_bottom", eg[0]), ("egress", eg[1])):
    j = int(np.where(ctid == p["transit_id"])[0][0]); v = dm[j][np.isfinite(dm[j])]; dev = np.abs(v - np.median(v)); k = int(np.argmax(dev)); rest = np.delete(v, k)
    res_ccd[nm] = dict(n_ccd=int(len(v)), relative_flux=[float(x) for x in rel[j][np.isfinite(rel[j])]], dmag_mmag=[float(x) for x in v], scatter_mmag=float(np.std(v, ddof=1)),
                       frac_visits_with_smaller_scatter=float(np.nanmean(sc < np.std(v, ddof=1))), mean_all_mmag=float(v.mean()), median_mmag=float(np.median(v)),
                       most_deviant_mmag=float(v[k]), mean_without_most_deviant_mmag=float(rest.mean()), sem_without_most_deviant_mmag=float(rest.std(ddof=1) / np.sqrt(len(rest))), catalogue_dmag_mmag=p["dmag_mmag"])
    r_ = res_ccd[nm]
    print(f"G, {nm}: {r_['n_ccd']} CCDs, relative fluxes {[round(x, 4) for x in r_['relative_flux']]}; scatter {r_['scatter_mmag']:.2f} mmag (larger than in {100 * r_['frac_visits_with_smaller_scatter']:.0f} % of visits; median {np.nanmedian(sc):.2f}); "
          f"mean {r_['mean_all_mmag']:+.2f}, median {r_['median_mmag']:+.2f}, most deviant {r_['most_deviant_mmag']:+.2f}, mean without it {r_['mean_without_most_deviant_mmag']:+.2f} +- {r_['sem_without_most_deviant_mmag']:.2f} mmag (catalogue {r_['catalogue_dmag_mmag']:+.2f})")
out["ccd"] = res_ccd; out["ccd_scatter_median_mmag"] = float(np.nanmedian(sc))
json.dump(out, open(f"{PROJ}/results/dr4_night3_gaia_egress_point.json", "w"), indent=1)
