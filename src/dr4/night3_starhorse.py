"""EXPLORATORY (2026-12-04, second referee round; NOT pre-registered).

A second, independent set of extinctions for the neighbours of TIC 317801367: StarHorse 2021 (Anders et al. 2022; VizieR
I/354/starhorse2021), which fits Gaia EDR3 astrometry and photometry together with 2MASS, WISE, Pan-STARRS and SkyMapper.
The second science referee found that it gives about twice the GSP-Phot extinction for the same stars. This script repeats
that comparison with my own download and matching.
Output: live/starhorse_1deg.ecsv (download), results/dr4_night3_starhorse.json
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_tools as T
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
RA, DEC = 89.19579, -17.24894
fn = os.path.join(T.LIVE, "starhorse_1deg.ecsv")


def fetch():
    q = f"SELECT * FROM \"I/354/starhorse2021\" WHERE 1 = CONTAINS(POINT('ICRS', RA_ICRS, DE_ICRS), CIRCLE('ICRS', {RA}, {DEC}, 1.0)) AND Gmag < 15.6"
    try:
        t, url = T.tap_retry(q, "starhorse", urls=("https://tapvizier.cds.unistra.fr/TAPVizieR/tap", "http://tapvizier.u-strasbg.fr/TAPVizieR/tap", "https://tapvizier.cfa.harvard.edu/TAPVizieR/tap"), tries=4, base=5.0, timeout=120)
        t.write(fn, overwrite=True); print(f"StarHorse: {len(t)} rows ({url})"); return
    except Exception as e:
        print("TAP failed:", repr(e)[:300], flush=True)
    from astroquery.vizier import Vizier
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    for k in range(6):
        for srv in ("vizier.cfa.harvard.edu", "vizier.cds.unistra.fr", "vizier.idia.ac.za", "vizier.nao.ac.jp"):
            try:
                v = Vizier(vizier_server=srv, columns=["**"], row_limit=-1, column_filters={"Gmag": "<15.6"})
                r = v.query_region(SkyCoord(RA, DEC, unit="deg"), radius=1.0 * u.deg, catalog="I/354/starhorse2021")
                if len(r) and len(r[0]) > 100:
                    r[0].write(fn, overwrite=True); print(f"StarHorse: {len(r[0])} rows (astroquery, {srv})"); return
            except Exception as e:
                print("  astroquery", srv, repr(e)[:200], flush=True)
        time.sleep(5 + 5 * k)
    raise SystemExit("StarHorse could not be downloaded")


def main():
    from astropy.table import Table
    if not os.path.exists(fn) or "refetch" in sys.argv:
        fetch()
    sh = Table.read(fn); nb = Table.read(os.path.join(T.LIVE, "neighbours_extinction.ecsv"))
    idc = [c for c in sh.colnames if c.lower() in ("source", "source_id", "edr3name", "gaiaedr3")]; agc = [c for c in sh.colnames if c.lower() in ("ag50", "ag_50")]
    assert idc and agc, sh.colnames
    sid_sh = np.array(sh[idc[0]]).astype(np.int64); ag_sh = np.array(sh[agc[0]], float)
    dc = [c for c in sh.colnames if c.lower() in ("dist50", "dist_50")]; d_sh = np.array(sh[dc[0]], float) * (1000.0 if np.nanmedian(np.array(sh[dc[0]], float)) < 50 else 1.0)
    fl = [c for c in sh.colnames if "outflag" in c.lower()]
    sid = np.array(nb["source_id"]).astype(np.int64); d = 1000.0 / np.array(nb["parallax"], float); ag = np.array(nb["ag_gspphot"], float); teff = np.array(nb["teff_gspphot"], float)
    me = sid == 2991678303464551808; pos = {s: i for i, s in enumerate(sid_sh)}; j = np.array([pos.get(s, -1) for s in sid]); has = j >= 0
    agS = np.where(has, ag_sh[np.clip(j, 0, None)], np.nan); dS = np.where(has, d_sh[np.clip(j, 0, None)], np.nan)
    fg = ~me & (teff > 5500) & (teff < 7000)
    out = dict(n_starhorse=int(len(sh)), n_neighbours=int(len(nb)), n_matched=int(has.sum()), id_column=idc[0], ag_column=agc[0], flag_columns=fl, bins=[], at_the_star={})
    if me.any() and has[me][0]:
        out["target"] = dict(A_G_starhorse=float(agS[me][0]), A_G_gspphot=float(ag[me][0]), d_starhorse_pc=float(dS[me][0]))
        print("target itself:", out["target"])
    for lo, hi in ((150, 450), (450, 600), (600, 750), (750, 900), (900, 1200)):
        k = fg & has & (d >= lo) & (d < hi)
        if k.sum() < 5: continue
        b = dict(d_lo=lo, d_hi=hi, n=int(k.sum()), A_G_gspphot=float(np.median(ag[k])), A_G_starhorse=float(np.median(agS[k]))); out["bins"].append(b)
        print(f"  F and G stars {lo:4d}-{hi:4d} pc (Gaia distance): n = {b['n']:4d}; median A_G GSP-Phot {b['A_G_gspphot']:.3f}, StarHorse {b['A_G_starhorse']:.3f}")
    from scipy.stats import spearmanr
    for lab, d0 in (("corr", 1000.0 / (1.2844182881697660 + 0.0651093)), ("raw", 1000.0 / 1.2844182881697660)):
        k0 = fg & (np.abs(d - d0) < 75.0) & (d > 300) & (d < 1300); k = k0 & has; v = agS[k]
        bs = np.median(np.random.default_rng(2).choice(v, (2000, len(v))), axis=1)
        out["at_the_star"][lab] = dict(d_pc=float(d0), n_gspphot=int(k0.sum()), n_matched=int(k.sum()), A_G_starhorse=[float(x) for x in v], A_G_starhorse_median=float(np.median(v)), A_G_starhorse_median_err=float(np.std(bs)),
                                       A_G_starhorse_q16=float(np.percentile(v, 16)), A_G_starhorse_q84=float(np.percentile(v, 84)), A_G_gspphot_median_same_stars=float(np.median(ag[k])),
                                       frac_starhorse_above_0p24=float(np.mean(v >= 0.24)), spearman=float(spearmanr(ag[k], v)[0]))
        o = out["at_the_star"][lab]
        print(f"[{lab}] {d0:.0f} pc: {o['n_matched']} of {o['n_gspphot']} F and G neighbours have a StarHorse entry: median A_G {o['A_G_starhorse_median']:.3f} +- {o['A_G_starhorse_median_err']:.3f} "
              f"(16-84 %: {o['A_G_starhorse_q16']:.3f}-{o['A_G_starhorse_q84']:.3f}) against GSP-Phot {o['A_G_gspphot_median_same_stars']:.3f} for the same stars; rank correlation {o['spearman']:+.2f}; {100 * o['frac_starhorse_above_0p24']:.0f} % at 0.24 or more")
    json.dump(out, open(f"{PROJ}/results/dr4_night3_starhorse.json", "w"), indent=1)


if __name__ == "__main__":
    main()
