"""Triage for the TOI-host (additional-planet) search, pass 4.

python triage_multi.py results/gpu_pass4.jsonl results/p4
Known = every TOI (any disposition), CTOI, NASA archive planet, SPOC TCE (all 133 runs S1-S108), eumemic candidate.
A signal is 'new' only if its period matches NONE of those (nor any earlier BLS iteration on the star) at any
simple or complex harmonic ratio (n/m, n,m <= 5) within 0.3 %.
"""
import json
import sys
from fractions import Fraction

import numpy as np
import pandas as pd

sys.path.insert(0, r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/src")
import triage  # noqa: E402

RATIOS = sorted(set(float(Fraction(n, m)) for n in range(1, 6) for m in range(1, 6)))


def harm(p, plist, tol=0.003):
    for q in plist:
        if not (np.isfinite(q) and q > 0):
            continue
        for r in RATIOS:
            if abs(p / (q * r) - 1) < tol:
                return q, r
    return None


res_path, out_prefix = sys.argv[1], sys.argv[2]
recs = [json.loads(l) for l in open(res_path)]
known, tce = triage.load_known()
rows = []
for r in recs:
    sigs = r.get("signals", [])
    for s in sigs:
        row = {k: v for k, v in s.items() if k != "sector_depths"}
        tic = int(r["tic"])
        row.update(tic=tic, nsec=len(r.get("sectors", [])), sectors=",".join(map(str, r.get("sectors", []))),
                   cdpp10=r.get("cdpp10"), rstar=r.get("rstar"), mstar=r.get("mstar"))
        prev = [q["period"] for q in sigs if q["iter"] < s["iter"]]
        h = harm(s["period"], prev)
        row["iter_harm"] = f"{h[1]:.3f}x{h[0]:.4f}" if h else ""
        kl = known.get(tic, [])
        h = harm(s["period"], [p for p, _ in kl])
        row["known_harm"] = (next(l for p, l in kl if p == h[0]) + f" r={h[1]:.3f}") if h else ""
        if not row["known_harm"] and any(not (np.isfinite(p) and p > 0) for p, _ in kl):
            row["known_harm"] = "host has period-less TOI/CTOI"
        h = harm(s["period"], [p for p, _ in tce.get(tic, [])])
        row["tce_harm"] = f"TCE {h[0]:.4f} r={h[1]:.3f}" if h else ""
        # eumemic RAW signal tables (all_signals*, incl. their TOI-host search): public detections, even if unvetted
        h = harm(s["period"], triage.EUM_SIG.get(tic, []))
        row["eum_raw_harm"] = f"eumemic-raw {h[0]:.4f} r={h[1]:.3f}" if h else ""
        prots = [x[0] for x in r.get("rot", []) if len(x) == 2]
        row["rot_match"] = any(abs(s["period"] / (pr * k) - 1) < 0.02 for pr in prots for k in (0.5, 1, 2))
        sd = s.get("sector_depths", {})
        pos = [v[0] / v[1] for v in sd.values() if v[1] > 0]
        row["n_sec_pos2"] = int(sum(x > 2 for x in pos))
        row["host_labels"] = ";".join(sorted(set(l for _, l in kl)))[:90]
        rows.append(row)
df = pd.DataFrame(rows)
dec = df[df.sde > 7]
lp = np.log(dec.period.values)
df["period_recur"] = [int(np.sum(np.abs(lp - x) < 0.001)) for x in np.log(df.period.values)]
print("stars", len(recs), "signals", len(df), "errors", sum("error" in r for r in recs))
print("signals matching a known TOI/CTOI/NEA/eumemic period (any n/m harmonic):", (df.known_harm != "").sum(),
      " on", df[df.known_harm != ""].tic.nunique(), "stars")
cuts = {
    "not known/TCE/iter-harmonic": (df.known_harm == "") & (df.tce_harm == "") & (df.iter_harm == ""),
    "not in eumemic raw signals": df.eum_raw_harm == "",
    "sde>=7.5": df.sde >= 7.5,
    "bls_snr>=8": df.bls_snr >= 8,
    "ntr>=3": df.n_transits >= 3,
    "single<0.5": df.max_single_frac < 0.5,
    "oddeven<3": df.odd_even_sigma.fillna(0) < 3,
    "sec ok": (df.sec_snr.fillna(0) < 3) & (df.sec_snr.fillna(0) > -np.maximum(4, 0.15 * df.bls_snr)),
    "durR 0.25-1.5": df.dur_ratio.between(0.25, 1.5),
    "no rot": ~df.rot_match,
    "rp<10": df.rp_re < 10,
    "recur<4": df.period_recur < 4,
    "sectors>=2": df.n_sec_pos2 >= 2,
    "chi2<4": df.event_chi2_red.fillna(0) < 4,
}
ok = np.ones(len(df), bool)
for name, c in cuts.items():
    ok &= c.values
    print(f"  after {name:30s}: {ok.sum()}")
df["pass"] = ok
df.to_csv(f"{out_prefix}_all_signals.csv", index=False)
surv = df[ok].sort_values("bls_snr", ascending=False)
surv.to_csv(f"{out_prefix}_survivors.csv", index=False)
pd.set_option("display.width", 260)
cols = ["tic", "iter", "period", "t0", "depth", "duration", "sde", "bls_snr", "n_transits", "odd_even_sigma", "sec_snr",
        "dur_ratio", "rp_re", "rstar", "nsec", "n_sec_pos2", "event_chi2_red", "host_labels"]
print(surv[cols].to_string(index=False))
