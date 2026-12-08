"""Additional quantities for the paper on TIC 317801367 b.

1 final linear ephemeris from all 18 transit times (system_317801367.json, incl. blind S109/S110), errors
  inflated by sqrt(chi2_red)
2 predicted mid-transit + secondary-eclipse times 2027-2028 (UTC, 1-sigma)
3 Galactic space velocities UVW (Gaia DR3 astrometry + RV), LSR-corrected (Schoenrich+2010), and
  thin/thick/halo membership ratios with the Bensby+2014 kinematic prescription
4 Rossiter-McLaughlin amplitude scale, Hill radius, Roche limit, tidal synchronisation context
Writes results/extra_317801367.json
"""
import json
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord, Galactic
from astropy.time import Time

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
sysj = json.load(open(f"{PROJ}/results/system_317801367.json"))
fit = json.load(open(f"{PROJ}/results/fitF_317801367.json"))
eph0 = json.load(open(f"{PROJ}/results/ephem_317801367.json"))
out = {}

# ---- 1 ephemeris
ev = [e for e in sysj["b_events"] if e["oc_err_min"] > 0]
n = np.array([e["epoch"] for e in ev], float)
tc = np.array([e["tc_pred"] + e["oc_min"] / 1440 for e in ev])
er = np.array([max(e["oc_err_min"], 1.0) / 1440 for e in ev])
W = 1 / er ** 2
A = np.vstack([np.ones_like(n), n]).T
cov = np.linalg.inv(A.T @ (A * W[:, None]))
p = cov @ (A.T @ (W * tc))
res = tc - A @ p
chi2 = float(np.sum(res ** 2 * W)); dof = len(n) - 2
scale = max(1.0, np.sqrt(chi2 / dof))
cov *= scale ** 2
# reference epoch near the middle of the data to decorrelate T0 and P
nmid = int(round(np.average(n, weights=W)))
T0m = p[0] + p[1] * nmid
sT0m = float(np.sqrt(cov[0, 0] + nmid ** 2 * cov[1, 1] + 2 * nmid * cov[0, 1]))
out["ephemeris"] = dict(n_transits=len(n), P=float(p[1]), P_err=float(np.sqrt(cov[1, 1])), T0_btjd_E0=float(p[0]),
                        T0_err_E0=float(np.sqrt(cov[0, 0])), ref_epoch=nmid, T0_btjd_ref=float(T0m), T0_err_ref=sT0m,
                        chi2=chi2, dof=dof, err_inflation=float(scale), rms_min=float(np.std(res) * 1440),
                        span_days=float(tc.max() - tc.min()), first=float(tc.min()), last=float(tc.max()))
E = out["ephemeris"]
print(f"ephemeris from {len(n)} transits: P = {E['P']:.7f} ± {E['P_err']:.7f} d ({E['P_err']*86400:.2f} s); "
      f"T0(E{nmid}) = BTJD {T0m:.5f} ± {sT0m*1440:.1f} min; chi2/dof {chi2:.1f}/{dof}; inflation x{scale:.2f}; "
      f"O-C rms {E['rms_min']:.1f} min; span {E['span_days']:.1f} d")
print(f"   previous (14 transits): P = {eph0['P']:.7f} ± {eph0['P_err']:.7f}; difference {(E['P']-eph0['P'])/eph0['P_err']:+.2f} sigma")

# ---- 2 predictions
pred = []
for k in range(int(np.ceil((Time('2027-01-01').tdb.jd - 2457000 - p[0]) / p[1])), 10 ** 6):
    t = p[0] + k * p[1]
    if t + 2457000 > Time("2029-01-01").tdb.jd:
        break
    s = np.sqrt(cov[0, 0] + k ** 2 * cov[1, 1] + 2 * k * cov[0, 1])
    pred.append(dict(epoch=k, utc=Time(t + 2457000, format="jd", scale="tdb").utc.iso[:16], btjd=float(t),
                     sigma_min=float(s * 1440),
                     secondary_utc=Time(t + 0.5 * p[1] + 2457000, format="jd", scale="tdb").utc.iso[:16]))
out["predictions_2027_2028"] = pred
print(f"\n{len(pred)} transits in 2027-2028; first five:")
for r in pred[:5]:
    print(f"   E{r['epoch']}: {r['utc']} UTC ± {r['sigma_min']:.1f} min   (secondary eclipse {r['secondary_utc']})")
print(f"   last: E{pred[-1]['epoch']} {pred[-1]['utc']} ± {pred[-1]['sigma_min']:.1f} min")

# ---- 3 kinematics
plx, splx = 1.3414, 0.0195
pmra, pmdec, rv, srv = 2.20878, 6.41461, 55.576588, 2.126127
rng = np.random.default_rng(3)
N = 20000
plxs = rng.normal(plx, splx, N); rvs = rng.normal(rv, srv, N)
c = SkyCoord(ra=89.1957802 * u.deg, dec=-17.2489311 * u.deg, distance=(1000 / plxs) * u.pc,
             pm_ra_cosdec=np.full(N, pmra) * u.mas / u.yr, pm_dec=np.full(N, pmdec) * u.mas / u.yr,
             radial_velocity=rvs * u.km / u.s, frame="icrs")
g = c.galactic
vel = g.velocity  # heliocentric cartesian in Galactic frame
U = vel.d_x.to(u.km / u.s).value; V = vel.d_y.to(u.km / u.s).value; Wv = vel.d_z.to(u.km / u.s).value
Ul, Vl, Wl = U + 11.1, V + 12.24, Wv + 7.25  # Schoenrich, Binney & Dehnen 2010 solar motion
vtot = np.sqrt(Ul ** 2 + Vl ** 2 + Wl ** 2)


def fpop(X, su, sv, sw, va):
    k = 1 / ((2 * np.pi) ** 1.5 * su * sv * sw)
    return X * k * np.exp(-Ul ** 2 / (2 * su ** 2) - (Vl - va) ** 2 / (2 * sv ** 2) - Wl ** 2 / (2 * sw ** 2))


D = fpop(0.94, 35, 20, 16, -15); TD = fpop(0.06, 67, 38, 35, -46); H = fpop(0.0015, 160, 90, 90, -220)
td_d = TD / D; td_h = TD / H
q = lambda x: (float(np.median(x)), float(np.percentile(x, 16)), float(np.percentile(x, 84)))
out["kinematics"] = dict(U_lsr=q(Ul), V_lsr=q(Vl), W_lsr=q(Wl), v_tot=q(vtot), TD_over_D=q(td_d), TD_over_H=q(td_h),
                         z_pc=float(np.median(g.cartesian.z.to(u.pc).value)),
                         l=float(SkyCoord(89.1957802 * u.deg, -17.2489311 * u.deg).galactic.l.deg),
                         b=float(SkyCoord(89.1957802 * u.deg, -17.2489311 * u.deg).galactic.b.deg))
K = out["kinematics"]
print(f"\nUVW_LSR = ({K['U_lsr'][0]:.1f}, {K['V_lsr'][0]:.1f}, {K['W_lsr'][0]:.1f}) km/s "
      f"[1sig U {K['U_lsr'][1]:.1f}..{K['U_lsr'][2]:.1f}, V {K['V_lsr'][1]:.1f}..{K['V_lsr'][2]:.1f}]; "
      f"v_tot {K['v_tot'][0]:.1f} km/s; z = {K['z_pc']:.0f} pc")
print(f"   TD/D = {K['TD_over_D'][0]:.3f} ({K['TD_over_D'][1]:.3f}-{K['TD_over_D'][2]:.3f})  "
      f"(Bensby+2014: <0.1 = thin disk, 0.1-1 = transition, >1 = thick disk)")

# ---- 4 dynamics / follow-up scales
k_rp = fit["k"][1]; b = fit["b"][1]
Ms, Rs = 1.29, 1.30
a_au = 0.1093
for vs in (5, 10, 20, 30):
    out.setdefault("RM_m_s", {})[vs] = float(k_rp ** 2 * np.sqrt(1 - b ** 2) * vs * 1000)
print("\nRossiter-McLaughlin semi-amplitude ~ k^2 sqrt(1-b^2) vsini:", {k: round(v) for k, v in out["RM_m_s"].items()},
      "m/s for vsini = 5/10/20/30 km/s")
MJ_MS = 9.546e-4
for m in (0.3, 1.0, 5.0):
    rh = a_au * (m * MJ_MS / (3 * Ms)) ** (1 / 3)
    out.setdefault("hill_AU", {})[m] = float(rh)
print("Hill radius (AU) for 0.3/1/5 MJ:", {k: round(v, 4) for k, v in out["hill_AU"].items()},
      " = ", {k: round(v * 1.496e8 / 71492 / 1.358, 0) for k, v in out["hill_AU"].items()}, "planet radii")
json.dump(out, open(f"{PROJ}/results/extra_317801367.json", "w"), indent=1)
print("saved")
