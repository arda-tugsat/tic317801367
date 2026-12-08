"""EXPLORATORY (2026-12-04; NOT pre-registered): is Gaia's "rotation period" of 32.6 d for TIC 317801367 real?

Gaia DR4 vari_rotation_modulation lists P = 32.61 +- 1.22 d (3 of 12 segments). Gaia's spin axis precesses around the
Sun's direction every 63 d, so the scan angle at a given star repeats with that period and signals that depend on the scan
direction show up at 63 d and its harmonics (31.5 d). DR4's own spurious_signal table reports a scan-angle term of
1.5 mmag in G at 5.6 sigma for this source. Test with the epoch photometry on disk: periodogram of G before and after
removing a scan-angle model (cos/sin of 2*psi and 4*psi), plus the periodogram of the scan-angle terms themselves.
Output: results/dr4_night2_gaia_rotation.json
"""
import json, os, sys, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_day_one as R
from astropy.timeseries import LombScargle
from astropy.table import Table
LIVE = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live"; PROJ = R.PROJ
fs = R.dl_files(LIVE, "target", "EPOCH_PHOTOMETRY")
df = pd.concat([R.as_df(R.read_any(f)) for f in fs], ignore_index=True)
print("epoch photometry columns:", [c for c in df.columns][:30], len(df))
t = pd.to_numeric(df["g_obs_time"], errors="coerce").values; m = pd.to_numeric(df["g_mag"], errors="coerce").values
tid = df["transit_id"].astype("int64").values if "transit_id" in df else None
ea = Table.read(glob.glob(f"{LIVE}/dl_target_EPOCH_ASTROMETRY/*.xml")[0], format="votable")
psi_of = {int(r["transit_id"]): float(np.nanmedian(np.asarray(r["scan_pos_angle"], float))) for r in ea}
psi = np.array([psi_of.get(int(k), np.nan) for k in tid]) if tid is not None else np.full(len(t), np.nan)
ok = np.isfinite(t) & np.isfinite(m) & np.isfinite(psi)
n = np.round((R.tcb2tdb(t + R.JD_OFF) - R.T0_B) / R.P_B); dt = R.tcb2tdb(t + R.JD_OFF) - (R.T0_B + n * R.P_B)
ok &= np.abs(dt) > R.T14            # drop the visits near transit
med = np.nanmedian(m[ok]); mad = 1.4826 * np.nanmedian(np.abs(m[ok] - med)); ok &= np.abs(m - med) < 5 * mad
t, m, psi = t[ok], (m[ok] - med) * 1e3, np.radians(psi[ok])
print(f"n = {len(t)} visits with scan angle, span {t.max() - t.min():.0f} d, robust sd {mad * 1e3:.2f} mmag")
X = np.column_stack([np.ones(len(t)), np.cos(2 * psi), np.sin(2 * psi), np.cos(4 * psi), np.sin(4 * psi)])
c, *_ = np.linalg.lstsq(X, m, rcond=None); model = X @ c; res = m - model
amp2 = float(np.hypot(c[1], c[2])); amp4 = float(np.hypot(c[3], c[4]))
freq = np.linspace(1 / 200.0, 1 / 5.0, 40000)
def pg(y):
    ls = LombScargle(t, y); p = ls.power(freq); return ls, p
ls0, p0 = pg(m); ls1, p1 = pg(res); ls2, p2 = pg(model)
def at(p, P, w=0.04):
    k = (1 / freq > P * (1 - w)) & (1 / freq < P * (1 + w)); return float(p[k].max()), float(1 / freq[k][np.argmax(p[k])])
out = dict(n=int(len(t)), robust_sd_mmag=float(mad * 1e3), scan_angle_amp_2psi_mmag=amp2, scan_angle_amp_4psi_mmag=amp4, var_explained=float(1 - res.var() / m.var()))
for P in (32.61, 31.5, 63.0, 11.6245):
    a0, b0 = at(p0, P); a1, _ = at(p1, P); a2, b2 = at(p2, P)
    out[f"P={P}"] = dict(power_raw=a0, period_raw=b0, power_after_scan_angle_removal=a1, power_of_scan_angle_model=a2, fap_raw=float(ls0.false_alarm_probability(a0)), fap_after=float(ls1.false_alarm_probability(a1)))
    print(f"P ~ {P:7.3f} d: raw power {a0:.3f} (peak at {b0:.2f} d, FAP {ls0.false_alarm_probability(a0):.2g}); after removing the scan-angle model {a1:.3f} (FAP {ls1.false_alarm_probability(a1):.2g}); power of the scan-angle model itself {a2:.3f} (peak {b2:.2f} d)")
kb = int(np.argmax(p0)); kb1 = int(np.argmax(p1))
out["strongest_raw"] = dict(period=float(1 / freq[kb]), power=float(p0[kb]), fap=float(ls0.false_alarm_probability(p0[kb])))
out["strongest_after"] = dict(period=float(1 / freq[kb1]), power=float(p1[kb1]), fap=float(ls1.false_alarm_probability(p1[kb1])))
print(f"scan-angle model: 2psi amplitude {amp2:.2f} mmag, 4psi {amp4:.2f} mmag, explains {100 * out['var_explained']:.1f} % of the variance")
print("strongest peak 5-200 d, raw:", out["strongest_raw"], " after:", out["strongest_after"])
# null for the scan-angle amplitude: shuffle the magnitudes among the visits
rng = np.random.default_rng(2); nul = []
for _ in range(5000):
    cc, *_ = np.linalg.lstsq(X, rng.permutation(m), rcond=None); nul.append(np.hypot(cc[1], cc[2]))
out["p_scan_angle_2psi_shuffle"] = float(np.mean(np.array(nul) >= amp2)); print("shuffle p for the 2psi amplitude:", out["p_scan_angle_2psi_shuffle"])
json.dump(out, open(f"{PROJ}/results/dr4_night2_gaia_rotation.json", "w"), indent=1)
