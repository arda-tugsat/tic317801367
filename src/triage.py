"""Triage search output: flatten signals, match against known objects, apply vetting cuts.

Known-object matching (same TIC): TOI, CTOI, NASA Exoplanet Archive, SPOC TCEs (S93-S108 single
+ multi-sector runs). A match = period ratio within 0.3% of {1, 2, 1/2, 3, 1/3}.
Systematics: periods (and t0-free) recurring across >= 4 unrelated stars are flagged.
Usage: python triage.py <gpu_pass.jsonl> <out_prefix>
"""
import glob
import json
import sys

import numpy as np
import pandas as pd

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
DATA = r"C:/Users/tugsat/AppData/Local/exo-hunt"
RATIOS = np.array([1, 2, 0.5, 3, 1 / 3, 1.5, 2 / 3])


def per_match(p, plist, tol=0.003):
    plist = np.asarray([x for x in plist if np.isfinite(x) and x > 0])
    if plist.size == 0:
        return None
    r = p / plist
    for k in RATIOS:
        hit = np.abs(r / k - 1) < tol
        if hit.any():
            return float(plist[np.argmax(hit)]), float(k)
    return None


def load_known():
    toi = pd.read_csv(f"{PROJ}/catalogs/toi.csv", comment="#")
    ctoi = pd.read_csv(f"{PROJ}/catalogs/ctoi.csv", comment="#")
    nea = pd.read_csv(f"{PROJ}/catalogs/nea_ps.csv")
    nea["tic"] = pd.to_numeric(nea.tic_id.astype(str).str.replace("TIC ", ""), errors="coerce")
    known = {}
    for tid, p, lab in zip(toi["TIC ID"], toi["Period (days)"], "TOI-" + toi["TOI"].astype(str) + "/" + toi["TFOPWG Disposition"].astype(str)):
        known.setdefault(int(tid), []).append((float(p) if pd.notna(p) else np.nan, lab))
    for tid, p, lab in zip(ctoi["TIC ID"], ctoi["Period (days)"], "CTOI-" + ctoi["CTOI"].astype(str)):
        known.setdefault(int(tid), []).append((float(p) if pd.notna(p) else np.nan, lab))
    for tid, p, lab in zip(nea.tic, nea.pl_orbper, nea.pl_name):
        if pd.notna(tid):
            known.setdefault(int(tid), []).append((float(p) if pd.notna(p) else np.nan, str(lab)))
    # independent public search (eumemic/exoplanets, GitHub; candidates posted from 2026-10-07 on)
    for f in glob.glob(f"{PROJ}/catalogs/eumemic/candidates*.csv") + glob.glob(f"{PROJ}/catalogs/eumemic/tiers_earlier_candidates.csv") \
            + glob.glob(f"{PROJ}/catalogs/eumemic/overrides.csv"):
        d = pd.read_csv(f, low_memory=False)
        tiers = d["tier"].astype(str) if "tier" in d.columns else pd.Series(["?"] * len(d))
        for tid, p, tr in zip(d["TIC"], d["P_d"], tiers):
            if pd.notna(tid):
                known.setdefault(int(tid), []).append((float(p) if pd.notna(p) else np.nan, f"eumemic-cand[{tr}]"))
    global EUM_SIG
    EUM_SIG = {}
    for f in glob.glob(f"{PROJ}/catalogs/eumemic/all_signals*.csv.gz"):
        d = pd.read_csv(f, usecols=["tic", "period"], low_memory=False)
        for tid, p in zip(d["tic"], d["period"]):
            if pd.notna(tid) and pd.notna(p):
                EUM_SIG.setdefault(int(tid), []).append(float(p))
    tce = {}
    tce_files = glob.glob(f"{PROJ}/catalogs/tce_all/*tcestats.csv") or glob.glob(f"{PROJ}/catalogs/tce/*tcestats.csv")
    for f in tce_files:
        d = pd.read_csv(f, comment="#", usecols=["ticid", "tce_period", "sectors"])
        for tid, p, s in zip(d.ticid, d.tce_period, d.sectors):
            tce.setdefault(int(tid), []).append((float(p), str(s)))
    return known, tce


def main():
    res_path, out_prefix = sys.argv[1], sys.argv[2]
    recs = [json.loads(l) for l in open(res_path)]
    rows = []
    for r in recs:
        for s in r.get("signals", []):
            row = {k: v for k, v in s.items() if k != "sector_depths"}
            row.update(tic=r["tic"], nsec=len(r.get("sectors", [])), sectors=",".join(map(str, r.get("sectors", []))),
                       cdpp10=r.get("cdpp10"), rstar=r.get("rstar"), mstar=r.get("mstar"), baseline=r.get("baseline"))
            # rotation-period match (fundamental or 2x / 0.5x harmonic, within 2%)
            prots = [x[0] for x in r.get("rot", []) if len(x) == 2]
            row["rot_match"] = any(abs(s["period"] / (pr * k) - 1) < 0.02 for pr in prots for k in (0.5, 1, 2))
            # same period already found in an earlier iteration of this star -> unmasked residual
            prev = [q["period"] for q in r.get("signals", []) if q["iter"] < s["iter"]]
            row["iter_repeat"] = any(abs(s["period"] / pp - 1) < 0.002 for pp in prev)
            # harmonic (P/2, 2P, P/3, 3P, 3:2) of an earlier, stronger signal on the same star: the residual
            # of an imperfectly masked EB (secondary eclipses) -- found 3 such false 'new' signals in pass 3
            row["iter_harmonic"] = any(abs(s["period"] / (pp * k) - 1) < 0.003 for pp in prev
                                       for k in (0.5, 2.0, 1 / 3, 3.0, 1.5, 2 / 3))
            sd = s.get("sector_depths", {})
            pos = [v[0] / v[1] for v in sd.values() if v[1] > 0]
            row["n_sec_pos2"] = int(sum(x > 2 for x in pos))      # sectors with >2-sigma positive depth
            row["n_sec_with_data"] = len(pos)
            rows.append(row)
    df = pd.DataFrame(rows)
    print("stars:", len(recs), " signals:", len(df), " errors:", sum("error" in r for r in recs))
    known, tce = load_known()

    def kmatch(row):
        lst = known.get(int(row.tic), [])
        m = per_match(row.period, [p for p, _ in lst])
        if m:
            lab = [l for p, l in lst if np.isfinite(p) and abs(p - m[0]) < 1e-9][0]
            return f"{lab} (x{m[1]:.2f})"
        return ""

    def tmatch(row):
        lst = tce.get(int(row.tic), [])
        m = per_match(row.period, [p for p, _ in lst])
        if m:
            secs = [s for p, s in lst if abs(p - m[0]) < 1e-9]
            return f"TCE P={m[0]:.4f} {secs[0]} (x{m[1]:.2f})"
        return ""

    df["known"] = df.apply(kmatch, axis=1)
    df["tce"] = df.apply(tmatch, axis=1)
    df["eum_searched"] = df.tic.map(lambda t: int(t) in EUM_SIG)
    df["eum_sig"] = df.apply(lambda r: bool(per_match(r.period, EUM_SIG.get(int(r.tic), []))), axis=1)
    df["host_known"] = df.tic.map(lambda t: ";".join(sorted(set(l for _, l in known.get(int(t), []))))[:80])
    # a TOI/CTOI with NO period (single-transit / duo CTOIs) can be the very signal we found -> period matching
    # cannot clear it. Flag the host; such signals are never reported as new (bug found on TIC 409696823).
    df["host_periodless"] = df.tic.map(lambda t: any(not (np.isfinite(p) and p > 0) for p, _ in known.get(int(t), [])))
    df.loc[df.host_periodless & (df.known == ""), "known"] = "host has period-less TOI/CTOI"

    # systematics: same period (0.1%) in >= 4 different stars among decent detections
    dec = df[(df.sde > 7)]
    lp = np.log(dec.period.values)
    counts = np.array([np.sum(np.abs(lp - x) < 0.001) for x in np.log(df.period.values)])
    df["period_recur"] = counts

    cuts = {
        "sde>=8.5": df.sde >= 8.5,
        "bls_snr>=9": df.bls_snr >= 9,
        "ntr>=3": df.n_transits >= 3,
        "single<0.5": df.max_single_frac < 0.5,
        "oddeven<3": df.odd_even_sigma.fillna(0) < 3,
        # positive secondary = eclipse (EB) -> strict; strong NEGATIVE = brightening at phase 0.5,
        # the sinusoid/spot signature -> allowed only in proportion to SNR (LHS 3844 b sits at -6 / SNR 74)
        "sec ok": (df.sec_snr.fillna(0) < 3) & (df.sec_snr.fillna(0) > -np.maximum(4, 0.15 * df.bls_snr)),
        "durR 0.25-1.5": df.dur_ratio.between(0.25, 1.5),
        "no rot match": ~df.rot_match,
        "no iter repeat": ~df.iter_repeat,
        "no iter harmonic": ~df.iter_harmonic,
        "rp<20": df.rp_re < 20,
        "recur<4": df.period_recur < 4,
        "sectors>=2": df.n_sec_pos2 >= 2,
        "chi2<4": df.event_chi2_red.fillna(0) < 4,
    }
    ok = np.ones(len(df), bool)
    for name, c in cuts.items():
        ok &= c.values
        print(f"  after {name:14s}: {ok.sum()}")
    df["pass"] = ok
    df.to_csv(f"{out_prefix}_all_signals.csv", index=False)
    surv = df[ok].sort_values("sde", ascending=False)
    surv.to_csv(f"{out_prefix}_survivors.csv", index=False)
    cols = ["tic", "iter", "period", "depth", "duration", "sde", "bls_snr", "n_transits", "odd_even_sigma",
            "sec_snr", "dur_ratio", "rp_re", "rstar", "nsec", "n_sec_pos2", "known", "tce", "eum_searched", "eum_sig", "host_known"]
    pd.set_option("display.width", 250)
    print("\nRECOVERED KNOWN (sanity):", (surv.known != "").sum())
    print(surv[surv.known != ""][cols].head(30).to_string(index=False))
    new = surv[(surv.known == "")]
    print("\nNOT IN TOI/CTOI/NEA:", len(new), "  of which also no TCE:", (new.tce == "").sum())
    print(new[cols].head(60).to_string(index=False))
    # known TOIs in sample: how many recovered at all (any iteration, matching period)?
    hosts = set(t for t in df.tic.unique() if any(lab.startswith("TOI") and "FP" not in lab and "FA" not in lab
                                                   for _, lab in known.get(int(t), [])))
    rec_hosts = set(df[(df.known.str.startswith("TOI")) & (df.sde >= 8.5)].tic)
    print(f"\nTOI hosts (non-FP) in sample: {len(hosts)}; recovered with SDE>=8.5: {len(rec_hosts & hosts)}")


if __name__ == "__main__":
    main()
