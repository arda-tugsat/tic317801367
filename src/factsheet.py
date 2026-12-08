"""Derived physical quantities + observing windows for TIC 317801367 b (all inputs from results/*.json)."""
import json
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord, EarthLocation, AltAz, get_sun, get_body
from astropy.time import Time

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
fit = json.load(open(f"{PROJ}/results/fitF_317801367.json"))
eph = json.load(open(f"{PROJ}/results/ephem_317801367.json"))
P, sP, T0, sT0 = eph["P"], eph["P_err"], eph["T0_btjd"], eph["T0_err"]
Rs, sRs, Ms, Teff = 1.30, 0.07, 1.29, 6491.0
plx, splx = 1.3414, 0.0195
G = 6.674e-11; Msun = 1.989e30; Rsun = 6.957e8; AU = 1.496e11; RJ = 7.1492e7; MJ = 1.898e27; RE = 6.371e6

a = (G * Ms * Msun * (P * 86400) ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
aR_kepler = a / (Rs * Rsun)
k = fit["k"][1]; Rp = k * Rs * Rsun
L = Rs ** 2 * (Teff / 5772) ** 4
S = L / (a / AU) ** 2
Teq = Teff * np.sqrt(Rs * Rsun / (2 * a))
print(f"a = {a / AU:.4f} AU   a/R* (Kepler, catalog M,R) = {aR_kepler:.1f}   a/R* (transit fit) = {fit['aR'][1]:.1f} (+{fit['aR'][2] - fit['aR'][1]:.1f}/-{fit['aR'][1] - fit['aR'][0]:.1f})")
print(f"L* = {L:.2f} Lsun   insolation S = {S:.0f} S_earth   Teq(A=0, full redistr.) = {Teq:.0f} K   Teq(dayside, no redistr.) = {Teq * (8 / 3) ** 0.25:.0f} K")
print(f"Rp = {Rp / RJ:.3f} RJ = {Rp / RE:.1f} RE   (fit 16-50-84%: {fit['Rp_jup']})")
print(f"transit probability R*/a = {1 / aR_kepler * 100:.1f} %")
Pyr = P / 365.25
for lab, m in (("0.3 MJ (Saturn-ish)", 0.3), ("1 MJ", 1), ("5 MJ", 5), ("13 MJ (deuterium limit)", 13), ("80 MJ (H-burning limit)", 80), ("0.15 Msun M dwarf", 157)):
    K = 28.4329 * m * np.sin(np.radians(fit["inc_deg"][1])) * Ms ** (-2 / 3) * Pyr ** (-1 / 3) / (1 + m * MJ / (Ms * Msun)) ** (2 / 3)
    print(f"   RV semi-amplitude if {lab:24s}: K = {K:8.1f} m/s")
d = 1000 / plx
print(f"distance 1/plx = {d:.0f} pc (+{1000 / (plx - splx) - d:.0f}/-{d - 1000 / (plx + splx):.0f}) = {d * 3.2616:.0f} ly;  with Gaia zero-point (+0.017 mas, Lindegren+2021 typical) ~ {1000 / (plx + 0.017):.0f} pc")
# scale height + TSM assuming Jupiter mass (Kempton+2018 scale factor 1.15 for Rp>10 RE; J mag from 2MASS)
mu = 2.3 * 1.6605e-27; kB = 1.380649e-23
for m in (0.3, 1.0):
    g = G * m * MJ / Rp ** 2
    H = kB * Teq / (mu * g)
    sig = 2 * Rp * H / (Rs * Rsun) ** 2
    print(f"if Mp = {m} MJ: g = {g:.1f} m/s2, scale height H = {H / 1e3:.0f} km, 1-H transmission signal = {sig * 1e6:.0f} ppm")
Jmag = 12.138  # 2MASS J05564698-1714561 (TIC)
for m in (0.3, 1.0):
    TSM = 1.15 * (Rp / RE) ** 3 * Teq / ((m * MJ / 5.972e24) * Rs ** 2) * 10 ** (-Jmag / 5)
    print(f"TSM (Kempton+2018) if {m} MJ: {TSM:.0f}")
# expected secondary-eclipse (thermal, TESS band ~ 800 nm blackbody) + reflected
lam = 0.8e-6; h = 6.626e-34; c = 3e8
B = lambda T: 1 / (np.exp(h * c / (lam * kB * T)) - 1)
for Tday in (Teq, Teq * (8 / 3) ** 0.25):
    th = k ** 2 * B(Tday) / B(Teff)
    print(f"   thermal eclipse depth (TESS) at Tday={Tday:.0f} K: {th * 1e6:.1f} ppm; reflected (Ag=0.3): {0.3 * (Rp / a) ** 2 * 1e6:.1f} ppm")

c = SkyCoord(89.1957802 * u.deg, -17.2489311 * u.deg)
print("galactic l, b =", round(c.galactic.l.deg, 3), round(c.galactic.b.deg, 3), " constellation:", c.get_constellation())
print("ecliptic lat =", round(c.barycentrictrueecliptic.lat.deg, 2))

# upcoming transits (BTJD -> JD_TDB; mid-time uncertainty propagated)
loc = EarthLocation(lat=41.0082 * u.deg, lon=28.9784 * u.deg, height=40 * u.m)
now = Time("2026-11-30T05:00:00", scale="utc")
n0 = int(np.ceil((now.tdb.jd - 2457000 - T0) / P))
T14 = fit["T14_h"][1] / 24
print(f"\nnext transits (T14 = {T14 * 24:.2f} h). sigma(Tc) grows as sqrt(sT0^2 + (n sP)^2):")
for n in range(n0, n0 + 13):
    tc = T0 + n * P
    s = np.sqrt(sT0 ** 2 + (n * sP) ** 2) * 1440
    t = Time(tc + 2457000, format="jd", scale="tdb")
    fr = AltAz(obstime=t.utc, location=loc)
    alt = c.transform_to(fr).alt.deg
    sun = get_sun(t.utc).transform_to(fr).alt.deg
    altI = c.transform_to(AltAz(obstime=(t - T14 / 2 * u.day).utc, location=loc)).alt.deg
    altE = c.transform_to(AltAz(obstime=(t + T14 / 2 * u.day).utc, location=loc)).alt.deg
    tag = "DARK, star up" if sun < -12 and alt > 15 else ("twilight" if sun < -6 and alt > 10 else "")
    print(f"  E{n}: {t.utc.iso[:16]} UTC ±{s:.0f} min | Istanbul alt ingress/mid/egress {altI:5.1f}/{alt:5.1f}/{altE:5.1f}°, sun {sun:6.1f}° {tag}")
