"""Re-simulation of the PRE-REGISTERED DR4 forecasts through the CODED procedure (referee review, 2026-12-01).

Why this file exists: the numbers frozen in research/05_DR4_PREREGISTRATION.md (P_det = 0.997, RUWE 3.36, Delta-BIC
medians) were produced by dr4_predict.py with a CCD-level statistic and a 5-sigma clip. The code that will decide on
release day now uses the transit-level likelihood (astrofit.TL: one point per FoV transit, jitter profiled per model,
nothing clipped) and a physical cap on the photocentre orbit. Pre-registered numbers must describe the coded statistics,
so they are regenerated here by importing run_day_one.astro_stats and feeding it simulated data.

H1 draws come from the paper's companion posterior (posterior_s*.npz, four seeds, weighted), H0 from noise only.
Outputs results/dr4_predictions_v2_{nominal,pessimistic}.json.
Usage: python dr4_predict2.py nominal [n_h1] [n_h0] [nproc]      (shards internally)
"""
import os, sys, json, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dr4_predict import epochs, orbit_xy, load_posterior, SIG_CCD, S_TR
import run_day_one as RDO

OUT = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/results"
NPROC = 14
PLX_TRUE = 1.3793103


def _one(job):
    kind, seed, s_tr, plx_true, row = job
    rng = np.random.default_rng(seed)
    if kind == "h1":
        truth = row
        d, tt, noise = epochs(rng, SIG_CCD, s_tr)
        dra, ddec = orbit_xy(tt, row["Pyr"], row["e"], row["om"], row["Om"], row["inc"], row["ph0"], row["alpha"])
        w = dra * d.sin_t.values + ddec * d.cos_t.values + plx_true * d.pf.values + noise
    else:
        truth = None
        d, tt, noise = epochs(rng, SIG_CCD, s_tr)
        w = plx_true * d.pf.values + noise
    d = d.assign(w=w)
    t0 = time.time()
    st = RDO.astro_stats(d, nP=160, jitter_fit=True)
    tl = st["transit_level"]
    out = dict(kind=kind, uwe5=st["uwe_5p"], dbic_accel=tl["dbic_accel"], dbic_jerk=tl["dbic_jerk"],
               dbic_kep=tl["dbic_kep"], dbic_kep_vs_jerk=tl["dbic_kep_vs_jerk"], jitter5=tl["jitter_5p"],
               jitter_kep=tl["jitter_kep"], sec=round(time.time() - t0))
    if kind == "h1":
        k = st.get("kep")
        out.update(P_yr=float(truth["Pyr"]), Mc=float(truth["Mc"]), cls=str(truth["cls"]), alpha=float(truth["alpha"]),
                   P_fit=(k["P_d"] / 365.25 if k else None), a0_fit=(k["a0_mas"] if k else None),
                   P_rel_err=(abs(k["P_d"] / 365.25 - truth["Pyr"]) / truth["Pyr"] if k else None),
                   a0_rel_err=(abs(k["a0_mas"] - truth["alpha"]) / truth["alpha"] if k else None))
    return out


def main():
    import multiprocessing as mp
    variant = sys.argv[1] if len(sys.argv) > 1 else "nominal"
    n_h1 = int(sys.argv[2]) if len(sys.argv) > 2 else 240
    n_h0 = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    global _POST
    s_tr = S_TR if variant == "nominal" else float(np.sqrt(0.092 ** 2 - SIG_CCD ** 2 / 9))
    post = load_posterior()
    w = post.w.values / post.w.sum()
    rng = np.random.default_rng(7 if variant == "nominal" else 8)
    jobs = []
    for _ in range(n_h1):
        r = post.iloc[int(rng.choice(len(post), p=w))]
        jobs.append(("h1", int(rng.integers(1e9)), s_tr, PLX_TRUE,
                     dict(Pyr=float(r.Pyr), e=float(r.e), om=float(r.om), Om=float(r.Om), inc=float(r.inc),
                          ph0=float(r.ph0), alpha=float(r.alpha), Mc=float(r.Mc), cls=str(r.cls))))
    jobs += [("h0", int(rng.integers(1e9)), s_tr, PLX_TRUE, None) for _ in range(n_h0)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(NPROC) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(_one, jobs, chunksize=2)):
            rows.append(r)
            if (i + 1) % 20 == 0:
                print(f"{i+1}/{len(jobs)} in {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    h1 = df[df.kind == "h1"]; h0 = df[df.kind == "h0"]
    thr = 20.0
    q = lambda x: [float(v) for v in np.nanpercentile(x, [2.5, 16, 50, 84, 97.5])]
    res = dict(variant=variant, code="run_day_one.astro_stats -> astrofit.TL (transit level, profiled jitter, no clip)",
               noise=dict(sig_ccd=SIG_CCD, s_tr=s_tr),
               h1=dict(n=len(h1), P_det=float(np.mean(h1.dbic_kep > thr)), P_det_vs_jerk=float(np.mean(h1.dbic_kep_vs_jerk > thr)),
                       dbic_kep_q=q(h1.dbic_kep), dbic_jerk_q=q(h1.dbic_jerk), dbic_accel_q=q(h1.dbic_accel),
                       uwe5_q=q(h1.uwe5), P_rel_err_q=q(h1.P_rel_err.dropna()), a0_rel_err_q=q(h1.a0_rel_err.dropna()),
                       P_a0_within10pct=float(np.mean(h1.a0_rel_err.dropna() < 0.10)),
                       by_class={c: dict(n=int(len(g)), P_det=float(np.mean(g.dbic_kep > thr))) for c, g in h1.groupby("cls")}),
               h0=dict(n=len(h0), max_dbic_kep=float(h0.dbic_kep.max()), q_dbic_kep=q(h0.dbic_kep),
                       frac_dbic_kep_gt20=float(np.mean(h0.dbic_kep > thr)), max_dbic_jerk=float(h0.dbic_jerk.max()),
                       q_dbic_jerk=q(h0.dbic_jerk), frac_dbic_jerk_gt20=float(np.mean(h0.dbic_jerk > thr)),
                       uwe5_q=q(h0.uwe5)),
               runtime_s=round(time.time() - t0))
    json.dump(res, open(f"{OUT}/dr4_predictions_v2_{variant}.json", "w"), indent=1, default=str)
    df.to_csv(f"{OUT}/pred_v2_{variant}.csv", index=False)
    print(json.dumps(res, indent=1, default=str))


_POST = None
if __name__ == "__main__":
    main()
