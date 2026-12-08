"""RV follow-up windows for TIC 317801367 b: quadratures (phase 0.25 / 0.75 from mid-transit, |K| maximal) between
2026-12-02 and 2027-04-15, with the hours the star is above 30 deg in astronomical night at four sites.
Phase window used: +-0.06 in phase (+-0.70 d; RV within 93 % of K). Output: results/followup_quadratures.csv + .md table.
"""
import numpy as np
from astropy import units as u
from astropy.coordinates import EarthLocation, SkyCoord, AltAz, get_sun
from astropy.time import Time
from astropy.utils import iers
iers.conf.auto_download = False

P, T0, SP, ST0 = 11.6245058, 2458475.81296, 0.0000114, 0.00233
star = SkyCoord(89.19579037581262 * u.deg, -17.248902635966477 * u.deg)
SITES = {"TUG RTT150 (Antalya)": (36.8244, 30.3353, 2500), "ESO La Silla": (-29.2567, -70.7346, 2400),
         "CTIO (SMARTS/CHIRON)": (-30.1690, -70.8063, 2200), "SAAO Sutherland (SALT)": (-32.3794, 20.8107, 1800)}
t_start, t_end = Time("2026-12-02T00:00:00", scale="utc"), Time("2027-04-15T00:00:00", scale="utc")
n0 = int(np.ceil((t_start.jd - T0) / P)) - 1
rows = []
grid = np.linspace(-0.70, 0.70, 169)        # days around quadrature, 10-min steps
for n in range(n0, n0 + 20):
    for q, lab in ((0.25, "approaching (v < gamma)"), (0.75, "receding (v > gamma)")):
        tq = T0 + (n + q) * P
        if not (t_start.jd <= tq <= t_end.jd):
            continue
        sig_min = 1440 * np.hypot(ST0, (n + q) * SP)
        tt = Time(tq + grid, format="jd", scale="tdb")
        rec = dict(quadrature_utc=Time(tq, format="jd", scale="tdb").utc.iso[:16], phase=q, star=lab, ephem_sigma_min=round(sig_min, 1))
        for name, (lat, lon, h) in SITES.items():
            loc = EarthLocation(lat=lat * u.deg, lon=lon * u.deg, height=h * u.m)
            fr = AltAz(obstime=tt, location=loc)
            alt = star.transform_to(fr).alt.deg
            sun = get_sun(tt).transform_to(fr).alt.deg
            ok = (alt > 30) & (sun < -12)
            rec[name] = round(ok.sum() * (grid[1] - grid[0]) * 24, 1)
        rows.append(rec)
import csv
keys = list(rows[0].keys())
with open("C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/results/followup_quadratures.csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
print("| " + " | ".join(keys) + " |"); print("|" + "---|" * len(keys))
for r in rows:
    print("| " + " | ".join(str(r[k]) for k in keys) + " |")
