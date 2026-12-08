"""Which Gaia field-of-view transits of TIC 317801367 (GOST forecast, DR4 window) fall inside a transit or a
secondary eclipse of b, according to the TESS ephemeris of the paper?

Gaia resolves the red dwarf 21.8" away, so a Gaia G/BP/RP epoch-photometry point taken inside the transit should
be ~11 mmag faint if the F star (within Gaia's ~0.1-0.2" window) is the host. This is a prediction registered
before DR4: it tests the host independently of TESS pixels and extends the ephemeris back to 2014-2020.

Times: GOST 'ObservationTimeAtBarycentre' is BJD(TCB); the ephemeris is BJD(TDB). TCB - TDB ~ 19 s in 2016,
negligible against a 3.74-h transit (handled anyway).
"""
import csv, json
import numpy as np

PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
P, SP = 11.6245058, 0.0000114          # d (paper Table 3, macros nPval/nPerr)
T0, ST0 = 2458475.81296, 0.00233       # BJD_TDB
T14 = 3.74 / 24.0                      # d
T12 = 0.45 / 24.0                      # ingress duration (b = 0.77, k = 0.107; approximate) - for labelling only
DEPTH_MMAG = -2500.0 * np.log10(1 - 0.01153)   # area-equivalent depth k^2 = 0.01153 -> mmag (flat bottom, TESS band)
L_B = 1.550519768e-8
TDB0 = 2443144.5003725


def tcb_to_tdb(jd_tcb):
    return jd_tcb - L_B * (jd_tcb - TDB0)


rows = list(csv.reader(open(f"{PROJ}/data/gost/gost_target.csv", encoding="utf-8")))
hdr = [h.strip() for h in rows[0]]
iT = hdr.index("ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]")
iU = hdr.index("ObservationTimeAtGaia[UTC]")
iR = hdr.index("CcdRow[1-7]")
iF = hdr.index("Fov[FovP=preceding/FovF=following]")
out = []
for r in rows[1:]:
    t = tcb_to_tdb(float(r[iT]))
    n = np.round((t - T0) / P)
    dt = t - (T0 + n * P)                       # days from mid-transit
    sig = np.hypot(ST0, n * SP)
    ph = ((t - T0) / P) % 1.0
    dsec = (ph - 0.5) * P                       # days from phase 0.5
    inT = abs(dt) < T14 / 2
    status = "in transit (flat bottom)" if abs(dt) < T14 / 2 - T12 else ("in transit (ingress/egress)" if inT else "")
    if abs(dt) < T14 / 2 + 0.05 or abs(dsec) < T14 / 2:
        out.append(dict(utc_at_gaia=r[iU].strip(), bjd_tdb=round(t, 5), epoch=int(n), dt_hours=round(dt * 24, 2),
                        sigma_pred_min=round(sig * 1440, 1), status=status or ("phase 0.5 (secondary)" if abs(dsec) < T14 / 2 else "near transit, outside"),
                        ccd_row=int(r[iR]), fov=r[iF].strip(), rvs_row=int(r[iR]) >= 4))
ntot = len(rows) - 1
res = dict(n_gost_fov_transits=ntot, duty_cycle=T14 / P, expected_in_transit=ntot * T14 / P,
           depth_mmag_flat=round(DEPTH_MMAG, 2), events=out)
json.dump(res, open(f"{PROJ}/results/dr4_gaia_transit_epochs.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "events"}))
for o in out:
    print(o)
