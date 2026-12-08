"""EXPLORATORY (2026-12-04, after the referees' reports on paper v4; NOT pre-registered).

Does the colour and absolute magnitude of TIC 317801367 allow a second bright star (hypothesis H1: the outer companion is
the bright root of the astrometric mass equation, about 30 % of the light)?

The test uses no stellar models. It compares the target with real stars: Gaia sources within 100 pc (negligible extinction)
with precise parallaxes and RUWE < 1.2.
  H0  one star carries the light: how common is the target's dereddened colour among local stars of its absolute magnitude?
  H1  two stars share the light (share beta of the G flux for the companion): draw both from the local sample at their
      absolute magnitudes, add their BP and RP fluxes, and ask how common the target's dereddened colour is among the sums.
The answer depends on the extinction, because with no extinction the target is redder and fainter and both hypotheses fit.
So the likelihood ratio is given as a function of A_G and for three priors on A_G (stated in the output).
E(BP-RP)/A_G is taken from the target's own GSP-Phot row (0.12 / 0.24). The priors on A_G must not rest on the target's own
GSP-Phot fit, which assumes a single star.
v2 (2026-12-04, same day): v1 took the prior from the dust map of Schlafly & Finkbeiner (2011), E(B-V) = 0.095 for the whole
sightline (A_G = 0.26), with the argument that the star lies 249 pc below the plane and so behind most of the dust. That
argument is wrong for this sightline. The GSP-Phot extinctions of other F and G stars within 1 degree (night3_extinction.py)
rise from 0.03 mag at 150-450 pc to 0.09 at 600-750 pc and 0.17 at 750-900 pc: much of the dust is at the distance of the
star or behind it. v2 adopts as prior the extinctions of the F and G neighbours within 75 pc of the star's distance, and
keeps the v1 priors for comparison. v1 output: results/dr4_night3_cmd_v1_extinction_from_dust_map.json.

The two stars of a pair share their composition, so their colours are not independent draws. Two versions are computed:
"independent" (each star drawn freely at its absolute magnitude) and "correlated" (both stars at the same quantile of the
colour distribution at their absolute magnitude, as if composition alone set the colour). The second is kinder to H1 in the
blue tail, where the target lies; the larger of the two likelihood ratios is the one to adopt.

v3 (2026-12-04, second referee round). Both referees reproduced the factor with their own code and showed that it moves
under choices that v2 had fixed without saying so. v3 makes them arguments, so that night3_alternatives.py can tabulate them:
the kernel width and the magnitude window, for the ADOPTED (larger of independent and same-rank) version; the release of the
target's photometry (the sample is DR3, so DR3 is the consistent choice; DR4 is 0.009 mag redder); a comparison sample
restricted in metallicity (fetch_mh); a prior on the extinction from StarHorse instead of GSP-Phot (night3_starhorse.py).
The calibration (calibrate) now uses the adopted statistic, adds mock pairs with same-rank colours, and adds mocks analysed
with the extinction prior of the real target although their true extinction is zero. The adopted result is unchanged.

Usage:  night3_cmd.py fetch      download the local sample (one TAP query) -> live/local_cmd.ecsv
        night3_cmd.py fetch_mh   metallicities of the same stars -> live/local_cmd_mh.ecsv
        night3_cmd.py calibrate  -> results/dr4_night3_cmd_calibration.json
        night3_cmd.py            compute -> results/dr4_night3_cmd.json
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_tools as T

PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
G_T, BPRP_T = 13.0906, 0.7004          # filled from the live gaia_source row in load_target()
AG_GSP, E_GSP = 0.24, 0.12


def fetch():
    q = ("SELECT source_id, parallax, parallax_over_error, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, ruwe "
         "FROM {s}.gaia_source WHERE parallax > 10 AND parallax_over_error > 50 AND ruwe < 1.2 "
         "AND phot_bp_mean_mag IS NOT NULL AND phot_rp_mean_mag IS NOT NULL "
         "AND phot_g_mean_mag + 5 * LOG10(parallax) - 10 BETWEEN 2.6 AND 5.8")
    last = None
    for schema in ("gaiadr4", "gaiadr3"):
        try:
            t, url = T.tap_retry(q.format(s=schema), f"local_cmd_{schema}", tries=4, base=6.0, timeout=170)
            t.meta["schema"] = schema
            t.write(os.path.join(T.LIVE, "local_cmd.ecsv"), overwrite=True)
            print(f"local sample: {len(t)} stars from {schema}.gaia_source ({url})")
            return
        except Exception as e:
            last = e; print(f"{schema}: {e!r}"[:300])
    raise SystemExit(f"no local sample: {last!r}")


def fetch_mh():
    """metallicities of the local sample (second referee round): GSP-Phot from gaia_source, GSP-Spec from astrophysical_parameters"""
    from astropy.table import Table
    schema = Table.read(os.path.join(T.LIVE, "local_cmd.ecsv")).meta.get("schema", "gaiadr3"); assert schema == "gaiadr3", schema
    q = ("SELECT g.source_id, g.mh_gspphot, g.teff_gspphot, ap.mh_gspspec, ap.flags_gspspec "
         "FROM gaiadr3.gaia_source AS g LEFT JOIN gaiadr3.astrophysical_parameters AS ap ON g.source_id = ap.source_id "
         "WHERE g.parallax > 10 AND g.parallax_over_error > 50 AND g.ruwe < 1.2 "
         "AND g.phot_bp_mean_mag IS NOT NULL AND g.phot_rp_mean_mag IS NOT NULL "
         "AND g.phot_g_mean_mag + 5 * LOG10(g.parallax) - 10 BETWEEN 2.6 AND 5.8")
    t, url = T.tap_retry(q, "local_cmd_mh", tries=6, base=6.0, timeout=170)
    t.write(os.path.join(T.LIVE, "local_cmd_mh.ecsv"), overwrite=True)
    print(f"metallicities: {len(t)} rows ({url}); GSP-Spec for {int(np.sum(np.isfinite(np.array(t['mh_gspspec'], float))))}, GSP-Phot for {int(np.sum(np.isfinite(np.array(t['mh_gspphot'], float))))}")


_CACHE = {}


def load_local():
    if "loc" not in _CACHE:
        _CACHE["loc"] = _load_local()
    return _CACHE["loc"]


def _load_local():
    from astropy.table import Table
    t = Table.read(os.path.join(T.LIVE, "local_cmd.ecsv"))
    dm = 5 * np.log10(1000.0 / np.array(t["parallax"], float)) - 5
    MG = np.array(t["phot_g_mean_mag"], float) - dm; MBP = np.array(t["phot_bp_mean_mag"], float) - dm; MRP = np.array(t["phot_rp_mean_mag"], float) - dm
    return MG, MBP, MRP, t.meta.get("schema", "?")


def load_local_mh():
    """GSP-Spec and GSP-Phot metallicities in the order of the local sample (NaN where missing)"""
    from astropy.table import Table
    a = Table.read(os.path.join(T.LIVE, "local_cmd.ecsv")); b = Table.read(os.path.join(T.LIVE, "local_cmd_mh.ecsv"))
    pos = {int(s): i for i, s in enumerate(np.array(b["source_id"]).astype(np.int64))}; j = np.array([pos.get(int(s), -1) for s in np.array(a["source_id"]).astype(np.int64)])
    assert (j >= 0).mean() > 0.99, f"only {(j >= 0).mean():.3f} of the local sample found in the metallicity table"
    f = lambda col: np.where(j >= 0, np.ma.filled(np.ma.array(b[col], dtype=float), np.nan)[np.clip(j, 0, None)], np.nan)
    return f("mh_gspspec"), f("mh_gspphot")


def load_target_dr4():
    from astropy.table import Table
    g = Table.read(os.path.join(T.LIVE, "tab_gaia_source.ecsv"))[0]
    return float(g["phot_g_mean_mag"]), float(g["phot_bp_mean_mag"]) - float(g["phot_rp_mean_mag"])


def starhorse_prior(d_pc, A):
    """weights on the grid A from the StarHorse extinctions of the same F and G neighbours (results/dr4_night3_starhorse.json)"""
    fn = f"{PROJ}/results/dr4_night3_starhorse.json"
    if not os.path.exists(fn):
        return None
    sh = json.load(open(fn))["at_the_star"]; lab = min(sh, key=lambda k_: abs(sh[k_]["d_pc"] - d_pc))
    if abs(sh[lab]["d_pc"] - d_pc) > 5:
        return None
    step = A[1] - A[0]; edges = np.concatenate([A - step / 2, [A[-1] + step / 2]])
    return np.histogram(np.clip(np.array(sh[lab]["A_G_starhorse"]), A[0], A[-1]), edges)[0].astype(float)


def load_target():
    """photometry of the target from the same release as the local sample (DR3 if the sample is DR3), so that the two are on one system"""
    from astropy.table import Table
    schema = Table.read(os.path.join(T.LIVE, "local_cmd.ecsv")).meta.get("schema", "gaiadr3")
    if schema == "gaiadr4":
        g = Table.read(os.path.join(T.LIVE, "tab_gaia_source.ecsv"))[0]
        return float(g["phot_g_mean_mag"]), float(g["phot_bp_mean_mag"]) - float(g["phot_rp_mean_mag"])
    h = json.load(open(f"{PROJ}/paper/data/host_317801367.json"))

    def find(d, key):
        if isinstance(d, dict):
            if key in d and isinstance(d[key], (int, float)):
                return d[key]
            for v in d.values():
                r = find(v, key)
                if r is not None:
                    return r
        return None
    return float(find(h, "phot_g_mean_mag")), float(find(h, "bp_rp"))


def neighbour_prior(d_pc, A, window=75.0):
    """weights on the grid A from the GSP-Phot extinctions of F and G stars near the sightline and the distance of the target
    (results/dr4_night3_extinction.json); second set: the same values minus the median of the neighbours at 150-450 pc, in
    case GSP-Phot, which cannot return negative extinctions, is biased high at low extinction. None if there are no neighbours."""
    fn = f"{PROJ}/results/dr4_night3_extinction.json"
    if not os.path.exists(fn):
        return None
    ex = json.load(open(fn)); nb = ex["FG_neighbours"]; dd = np.array(nb["d_pc"]); aa = np.array(nb["A_G"]); k = np.abs(dd - d_pc) < window
    if k.sum() < 20:
        return None
    step = A[1] - A[0]; edges = np.concatenate([A - step / 2, [A[-1] + step / 2]]); zero = ex["near_field_FG_150_450pc"]["A_G_median"]
    w1 = np.histogram(np.clip(aa[k], A[0], A[-1]), edges)[0].astype(float); w2 = np.histogram(np.clip(aa[k] - zero, A[0], A[-1]), edges)[0].astype(float)
    return w1, w2


def kde(x, x0, h):
    """Gaussian kernel density of the sample x at x0"""
    x = np.asarray(x, float)
    return float(np.mean(np.exp(-0.5 * ((x - x0) / h) ** 2)) / (h * np.sqrt(2 * np.pi))) if len(x) else 0.0


def colour_density_single(MG, MBP, MRP, MG0, c0, h, dM=0.10):
    k = np.abs(MG - MG0) < dM
    return kde((MBP - MRP)[k], c0, h), int(k.sum())


def colour_density_pair(MG, MBP, MRP, MG_tot, beta, c0, h, rng, dM=0.10, n=200000, correlated=False):
    """two stars with G-flux shares (1 - beta) and beta of a total absolute magnitude MG_tot"""
    MA, MB = MG_tot - 2.5 * np.log10(1 - beta), MG_tot - 2.5 * np.log10(beta)
    ka, kb = np.where(np.abs(MG - MA) < dM)[0], np.where(np.abs(MG - MB) < dM)[0]
    if len(ka) < 20 or len(kb) < 20:
        return 0.0, (len(ka), len(kb)), (MA, MB), np.nan
    if correlated:                                                  # same quantile of the colour distribution for both stars
        ka, kb = ka[np.argsort((MBP - MRP)[ka])], kb[np.argsort((MBP - MRP)[kb])]
        u = rng.random(n); ia, ib = ka[(u * len(ka)).astype(int)], kb[(u * len(kb)).astype(int)]
    else:
        ia, ib = rng.choice(ka, n), rng.choice(kb, n)
    # shift each drawn star to the exact magnitude it must have, keeping its colours
    fbp = 10 ** (-0.4 * (MBP[ia] - MG[ia] + MA)) + 10 ** (-0.4 * (MBP[ib] - MG[ib] + MB))
    frp = 10 ** (-0.4 * (MRP[ia] - MG[ia] + MA)) + 10 ** (-0.4 * (MRP[ib] - MG[ib] + MB))
    c = -2.5 * np.log10(fbp / frp)
    return kde(c, c0, h), (len(ka), len(kb)), (float(MA), float(MB)), float(np.median(c))


def likelihood_ratio(beta, plx_mas, G=None, bprp=None, h=0.02, seed=7, grid=None, correlated=False, n=200000, dM=0.10, sel=None, prior_weights=None):
    """P(colour | H1) / P(colour | H0) as a function of A_G, and marginalised over priors on A_G.
    dM: half-width of the magnitude window; sel: mask on the local sample (comparison stars to use);
    prior_weights: {name: weights on the grid} to use INSTEAD of the built-in priors (for the calibration)"""
    MG, MBP, MRP, schema = load_local()
    if sel is not None:
        MG, MBP, MRP = MG[sel], MBP[sel], MRP[sel]
    if G is None:
        G, bprp = load_target()
    rng = np.random.default_rng(seed)
    dm = 5 * np.log10(1000.0 / plx_mas) - 5
    grid = np.linspace(0.0, 0.45, 46) if grid is None else grid
    rows = []
    for AG in grid:
        MG0 = G - dm - AG; c0 = bprp - (E_GSP / AG_GSP) * AG
        l0, n0 = colour_density_single(MG, MBP, MRP, MG0, c0, h, dM=dM)
        l1, n1, mags, cmed = colour_density_pair(MG, MBP, MRP, MG0, beta, c0, h, rng, correlated=correlated, n=n, dM=dM)
        k = np.abs(MG - MG0) < dM
        rows.append(dict(A_G=float(AG), MG0=float(MG0), colour0=float(c0), L0=l0, L1=l1, n_single=n0, n_pair=n1, MG_components=mags,
                         median_colour_single=float(np.median((MBP - MRP)[k])) if k.sum() else None, median_colour_pair=cmed))
    A = np.array([r["A_G"] for r in rows]); L0 = np.array([r["L0"] for r in rows]); L1 = np.array([r["L1"] for r in rows])
    if len(A) == 1:
        return dict(LR=float(L1[0] / L0[0]) if L0[0] > 0 else float("inf"), L0=float(L0[0]), L1=float(L1[0]))

    def marg(w):
        w = w / w.sum(); return float(np.sum(w * L1) / np.sum(w * L0))
    if prior_weights is not None:
        return dict(LR_by_prior={k_: marg(np.asarray(v_, float)) for k_, v_ in prior_weights.items()}, LR_at_AG_0=float(L1[0] / L0[0]) if L0[0] > 0 else None)
    pri = {}
    nb = neighbour_prior(1000.0 / plx_mas, A)
    shp = starhorse_prior(1000.0 / plx_mas, A)
    if shp is not None and shp.sum() > 20:
        pri["StarHorse extinctions of the same neighbours"] = shp
    if nb is not None:
        pri["neighbours: F and G stars within 1 deg and 75 pc in distance"] = nb[0]
        pri["neighbours, minus the near-field median"] = nb[1]
    pri.update({"dust map: A_G = 0.24 +- 0.05": np.exp(-0.5 * ((A - 0.24) / 0.05) ** 2),
           "at least half of the mapped dust: flat 0.12-0.30": ((A >= 0.12 - 1e-9) & (A <= 0.30 + 1e-9)).astype(float),
           "extinction unknown: flat 0-0.30": (A <= 0.30 + 1e-9).astype(float)})
    return dict(beta_G=float(beta), parallax_mas=float(plx_mas), G=float(G), bp_rp=float(bprp), kernel=h, sample=schema, n_local=int(len(MG)), correlated=bool(correlated),
                E_over_AG=E_GSP / AG_GSP, grid=rows, LR_by_prior={k: marg(v) for k, v in pri.items()},
                LR_at_AG_0p24=float(np.interp(0.24, A, L1) / np.interp(0.24, A, L0)), LR_at_AG_0=float(L1[0] / L0[0]) if L0[0] > 0 else None)


def main():
    out = {}
    for lab, plx in (("corr", 1.2844182881697660 + 0.0651093), ("raw", 1.2844182881697660)):
        for beta in (0.25, 0.30, 0.35):
            r = likelihood_ratio(beta, plx)
            out[f"{lab}/beta={beta:.2f}"] = r
            rc = likelihood_ratio(beta, plx, correlated=True); out[f"{lab}/beta={beta:.2f}/correlated"] = rc
            print(f"[{lab}] companion's share of the G light {beta:.2f}: LR(H1/H0) from the colour = " + "; ".join(f"{v:.3f} ({k})" for k, v in r["LR_by_prior"].items())
                  + "  | correlated colours: " + "; ".join(f"{v:.3f}" for v in rc["LR_by_prior"].values()))
        r = out[f"{lab}/beta=0.30"]
        print(f"   local sample {r['n_local']} stars ({r['sample']}); at A_G = 0.24: target M_G {r['grid'][24]['MG0']:.2f}, colour {r['grid'][24]['colour0']:.3f}; "
              f"single stars of that M_G have median colour {r['grid'][24]['median_colour_single']:.3f} (n = {r['grid'][24]['n_single']}); pairs {r['grid'][24]['median_colour_pair']:.3f}")
        print("   A_G: LR  " + "  ".join(f"{g['A_G']:.2f}: {(g['L1'] / g['L0'] if g['L0'] > 0 else float('nan')):.2f}" for g in r["grid"][::4]))
    # sensitivity to the kernel
    for h in (0.012, 0.03):
        r = likelihood_ratio(0.30, 1.2844182881697660 + 0.0651093, h=h)
        out[f"corr/beta=0.30/kernel={h}"] = r
        print(f"[corr] kernel {h}: " + "; ".join(f"{v:.3f}" for v in r["LR_by_prior"].values()))
    json.dump(out, open(f"{PROJ}/results/dr4_night3_cmd.json", "w"), indent=1)


def calibrate(beta=0.29, n_each=1500, n_wrong=400, seed=3):
    """How often does the test mislead? Real stars within 100 pc (no extinction) are used as mock targets.
    'singles': single catalogue entries with M_G between 3.3 and 3.7.
    'pairs_independent' / 'pairs_same_rank': sums of two entries in which the fainter one gives the share beta of the G light and
    the sum has M_G between 3.3 and 3.7; the two colours are drawn independently, or at the same rank among stars of their magnitude.
    The statistic is the ADOPTED one: the larger of the likelihood ratios with independent and with same-rank colours.
    Block 'known_extinction': the mocks are analysed at their true extinction (zero).
    Block 'target_prior': the same mocks are analysed with the extinction prior of the real target (neighbours of the star), although
    their true extinction is zero - what happens if the prior is too high by its full size."""
    MG, MBP, MRP, schema = load_local(); rng = np.random.default_rng(seed); col = MBP - MRP
    dA, dB = -2.5 * np.log10(1 - beta), -2.5 * np.log10(beta)
    alt = json.load(open(f"{PROJ}/results/dr4_night3_alternatives.json")); LR_T = float(alt["v3"]["corr"]["cmd_H1"]["LR_by_prior"]["neighbours: F and G stars within 1 deg and 75 pc in distance"])
    gridW = np.linspace(0.0, 0.30, 16); wN = neighbour_prior(1000.0 / (1.2844182881697660 + 0.0651093), gridW)[0]

    def stat(G, c, seed_, wrong):
        if wrong:
            a = likelihood_ratio(beta, 100.0, G=G, bprp=c, grid=gridW, seed=seed_, n=20000, prior_weights={"nb": wN})["LR_by_prior"]["nb"]
            b = likelihood_ratio(beta, 100.0, G=G, bprp=c, grid=gridW, seed=seed_, n=20000, correlated=True, prior_weights={"nb": wN})["LR_by_prior"]["nb"]
        else:
            a = likelihood_ratio(beta, 100.0, G=G, bprp=c, grid=np.array([0.0]), seed=seed_, n=20000)["LR"]
            b = likelihood_ratio(beta, 100.0, G=G, bprp=c, grid=np.array([0.0]), seed=seed_, n=20000, correlated=True)["LR"]
        return max(a, b)

    def mock_pair(same_rank):
        while True:
            Mtot = rng.uniform(3.3, 3.7); ka = np.where(np.abs(MG - (Mtot + dA)) < 0.05)[0]; kb = np.where(np.abs(MG - (Mtot + dB)) < 0.05)[0]
            if len(ka) >= 5 and len(kb) >= 5:
                break
        if same_rank:
            u = rng.random(); ia = ka[np.argsort(col[ka])][int(u * len(ka))]; ib = kb[np.argsort(col[kb])][int(u * len(kb))]
        else:
            ia, ib = rng.choice(ka), rng.choice(kb)
        fg = 10 ** (-0.4 * MG[ia]) + 10 ** (-0.4 * MG[ib]); fb = 10 ** (-0.4 * MBP[ia]) + 10 ** (-0.4 * MBP[ib]); fr = 10 ** (-0.4 * MRP[ia]) + 10 ** (-0.4 * MRP[ib])
        return float(-2.5 * np.log10(fg)), float(-2.5 * np.log10(fb / fr))

    ks = np.where((MG > 3.3) & (MG < 3.7))[0]; out = dict(beta=beta, LR_target=LR_T, statistic="larger of independent and same-rank", sample=schema)
    for block, wrong, nn in (("known_extinction", False, n_each), ("target_prior", True, n_wrong)):
        lr = {"singles": [stat(float(MG[i]), float(col[i]), int(i), wrong) for i in rng.choice(ks, nn, replace=False)]}
        for nm, sr in (("pairs_independent", False), ("pairs_same_rank", True)):
            lr[nm] = [stat(*mock_pair(sr), seed_=k_, wrong=wrong) for k_ in range(nn)]
        res = {}
        for k_, v in lr.items():
            v = np.array(v); res[k_] = dict(n=int(len(v)), median=float(np.median(v)), q05=float(np.percentile(v, 5)), q95=float(np.percentile(v, 95)), frac_below_target=float(np.mean(v < LR_T)),
                                            frac_below_1=float(np.mean(v < 1.0)), frac_above_1=float(np.mean(v > 1.0)), frac_below={str(t_): float(np.mean(v < t_)) for t_ in (0.006, 0.01, 0.06, 0.15, 0.35, 1.0)})
            print(f"[{block}] {k_}: n = {len(v)}; ratio median {np.median(v):.2f} (5-95 %: {np.percentile(v, 5):.3f}-{np.percentile(v, 95):.1f}); below the target's {LR_T:.3f}: {100 * np.mean(v < LR_T):.1f} %; below 1: {100 * np.mean(v < 1):.1f} %", flush=True)
        out[block] = res
    json.dump(out, open(f"{PROJ}/results/dr4_night3_cmd_calibration.json", "w"), indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fetch":
        fetch()
    elif len(sys.argv) > 1 and sys.argv[1] == "fetch_mh":
        fetch_mh()
    elif len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        calibrate()
    else:
        main()
