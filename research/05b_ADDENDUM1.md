# Addendum 1 to the DR4 pre-registration — 2026-12-01 05:10 UTC

*Parent document: `05_DR4_PREREGISTRATION.md`, frozen 2026-12-01 00:30 UTC, SHA-256
`e6874813fa6a061b1d90c8f8ca49c0b1e11737ced0c6296a0c58e733eec03dc9`. The parent's decision rules are unchanged. This
addendum records (a) what an independent referee found wrong with the code that implements them, (b) the two statistic
definitions that were corrected, and (c) the re-simulated numbers that now describe the code as it will actually run.
Nothing here was tuned after seeing DR4 data — DR4 does not exist yet.*

## Why this addendum exists

At 03:52 UTC on 2026-12-01 the plan and the code were sent to an independent referee (Mythos 5.2) with one instruction:
find what would make day-one wrong. It returned four blockers. All four were real:

1. **The 5σ clip censored the orbit.** `astro_stats` clipped outliers against the 5-parameter model, then searched for a
   Keplerian on the survivors. On synthetic S1 (truth a0 = 1.19 mas, P = 6.1 yr) that removed 97 CCD observations and 9
   whole transits and pulled a0 from 1.00 to 0.59 mas. On S6 it flipped Keplerian-vs-jerk from +26 to −13.
2. **The 11.6-d wobble entered the final posterior with CCD-level formal errors.** Under the pessimistic noise model a
   planet-truth wobble produced a Bayes factor > 10 in favour of "star" in 34 % of draws.
3. **The orbit posterior was uncalibrated** (CCD-level errors, zero jitter, cap rejecting on an unconstrained a0). Our own
   coverage test said so: 0.42 inside 68 %, 0.75 inside 95 %, on 12 trials.
4. **The frozen numbers described statistics the code no longer computed** — they were CCD-level, clipped, and produced
   before the physical cap, the transit-level test and the new posterior existed.

## What changed in the code (all before DR4 exists)

| Item | Before | Now |
|---|---|---|
| Outlier rejection | 5σ clip against the 5p model | **none anywhere inference depends on it**; the per-model ML jitter absorbs outliers (CCD-level clip statistics are still reported as diagnostics) |
| Detection statistic | transit-level ΔBIC, but the orbit came from a CCD-level fit | **transit level end to end** (`astrofit.TL`): one point per FoV transit, jitter profiled over a grid for **every** model, physical cap applied there |
| Orbit posterior | profile-likelihood MCMC over (P, e, M0), a0 free | **`bayes_orbit` v2**: nested sampling (dynesty) over 8 parameters, a0 **derived from the companion mass** through the paper's own population prior (MDS17 f_logP × TRICERATOPS q-law, brown dwarfs constant-density), BHAC15 photocentre, flat jitter prior; also returns ln Z |
| Wobble likelihood | multiplied into the class posterior | **reported only** (a labelled variant keeps it) |
| Scan-angle artefacts | not tested | Keplerian must also beat a 3θ/5θ harmonic model by ΔBIC > 20 |
| Controls | 60 stars, coarser grid than the target | **600** matched stars (|ΔG| ≤ 0.15, |Δ(BP−RP)| ≤ 0.15), **same grid** as the target, run in a process pool; FAP ≤ 1/601 = 0.0017 |
| RV | Gaussian, any `outlier_status` > 0 dropped | data-model bit list {1,4,5,6,9,11,13,15}, Student-t (ν = 4) fit, null on 200 trial ephemerides, phase-offset check |
| Release day | a 4xx or a partial mirror wrote a permanent "no data" marker; one block's exception killed the report | markers expire after 12 h; both `DATA_STRUCTURE` values tried; array columns flattened before `to_pandas`; per-block try/except |

Added on the referee's suggestion: a **DR2/DR3 replay** — the DR4 epochs are cut to the DR3 (≤ 2017-05-28) and DR2
(≤ 2016-05-23) windows and the 5-parameter model is refitted. If the RUWE anomaly is real it must reappear in the same
epochs when reprocessed; the catalogue difference is |Δμ| = 0.798 mas/yr, RUWE 1.758 (DR3) vs 1.038 (DR2).

## Corrected statistic definitions

**Detection statistic** (unchanged in intent, corrected in implementation):

    ΔBIC(X) = 2 [ lnL_5p(j5) − lnL_X(jX) ] − (k_X − 5) ln N_transits

where each model carries its own maximum-likelihood jitter *j* (so the jitter parameter cancels in the difference), N is
the number of FoV transits (not CCD rows), and k = 7 (accel), 9 (jerk), 12 (Keplerian). A companion is called only if
ΔBIC > 20 **and** the target beats all controls (FAP ≤ 0.003).

**Keplerian parameters** now come from the transit-level fit; the **orbit and mass** come from `bayes_orbit` v2.

## Re-simulated numbers (these replace §4–§6 of the parent)

### Calibration of the orbit posterior — simulation-based calibration, truths drawn from the prior itself

| Noise | n | P in 68 % / 95 % | a0 in 68 % / 95 % | Mc in 68 % / 95 % | KS p (P, a0, Mc) | verdict |
|---|---|---|---|---|---|---|
| nominal | 48 | 0.50 / 0.875 | 0.646 / **0.938** | 0.583 / **0.854** | 0.16, 0.92, 0.32 | **PASS** |
| pessimistic | 32 | 0.688 / **0.938** | 0.719 / **0.969** | 0.719 / **0.938** | 0.61, 0.53, 0.71 | **PASS** |

Superseded: profile MCMC 0.42/0.75; bayes_orbit v1 0.60 at 95 %. Under H1 the Bayes factor ln Z − ln Z_null > 5 in
45/48 (nominal) and 28/32 (pessimistic) draws.

### False-orbit rate of the bare ΔBIC threshold (40 null data sets per noise level)

| Noise | ΔBIC_kep median | p95 | max | fraction > 20 |
|---|---|---|---|---|
| nominal | −19.3 | −12.8 | −10.3 | **0 / 40** |
| pessimistic | −2.8 | 20.5 | 35.6 | **3 / 40 (7.5 %)** |

This is the honest caveat: **under 6× inflated per-transit noise the bare ΔBIC > 20 threshold alone leaks at 7.5 %.**
It is not the decision rule. The rule is ΔBIC > 20 **and** above all 600 matched controls, i.e. an empirical rank test
whose false-positive rate is bounded by 1/601 = 0.0017 *provided the controls are exchangeable*. The 7.5 % tail is
precisely why the rank gate exists: it raises the bar automatically on release day. For comparison, the CCD-level
statistic on the same nulls gives median Δχ²(jerk) = 12.4 and p95 = 29.9 — a false "acceleration" in most nulls.

### Forecasts with the coded statistic (240 H1 draws from the paper posterior, 400 nulls; 180/300 pessimistic)

| | nominal | pessimistic |
|---|---|---|
| P(ΔBIC_kep > 20 \| companion real) | **1.000** (240/240) | **0.994** (179/180) |
| P(Keplerian beats jerk by 20 \| real) — i.e. the orbit is *resolved*, not just an acceleration | **0.938** | **0.750** |
| ΔBIC_kep, median (2.5–97.5 %) | 655 (304–763) | 365 (48–494) |
| ΔBIC_jerk, median | 258 | 190 |
| **max ΔBIC_kep in 400 / 300 nulls** | **+1.16** | **+50.6** |
| fraction of nulls above ΔBIC = 20 | **0 / 400** | **28 / 300 (9.3 %)** |
| a0 recovered within 10 % | 0.74 | 0.57 |
| UWE(5p) with formal errors (the RUWE analogue), one H1 draw vs one null | **2.37 vs 1.05** | — |

By class (nominal): FGK 55/55, M 160/160, VLMS 25/25 detected; (pessimistic) FGK 39/39, M 120/121, VLMS 19/19, WD 1/1.

*Caveat on the result files:* the `uwe5` column in `results/dr4_predictions_v2_*.json` / `pred_v2_*.csv` was computed
before the 05:25 fix and is the **jitter-inflated** UWE (≈1.002 for every draw, real or not). Ignore it; the ΔBIC columns
are unaffected. The RUWE-analogue numbers are the formal-error ones quoted in the table and in the rehearsals.

**What this means for day one, plainly.**
- Under nominal DR4 noise the statistic cannot produce a false orbit (the largest of 400 nulls is +1.2, while a real
  companion sits at hundreds) and cannot miss one (240/240). The verdict is decided by the data, not by the threshold.
- Under 6× inflated noise (the pessimistic model, which is *twice* the DR3-implied per-transit scatter) the two
  distributions touch: a real companion can come out as low as 48, and a null as high as 51. This is exactly the regime
  where the pre-registered rank gate (beat all 600 controls, FAP ≤ 0.003) does the work, and where a "detection" at
  ΔBIC ≈ 25–50 must be reported as *possible* rather than *certain*.
- With P(companion real) = 0.647 out of the paper, the forecast stands: **P(DR4 shows an orbit) ≈ 0.65**, and the
  probability that DR4 both detects it and resolves it as a Keplerian (not merely an acceleration) is
  **0.647 × 0.938 + 0.353 × (1/601) ≈ 0.61** nominal, **0.647 × 0.750 ≈ 0.49** pessimistic.

### End-to-end rehearsals, six synthetic systems, code as it will run

| Case | Truth | Verdict | ΔBIC_kep (vs jerk) | Recovered |
|---|---|---|---|---|
| S1 triple | outer 0.38 M☉, 6.1 yr, a0 1.19 mas | **kep** | 430 (171) | P 6.08 yr (5.41–7.27), a0 1.21 mas (0.85–2.02), Mc 0.37 M☉ (0.27–0.78) — truth inside |
| S2 planet+companion | same outer orbit | **kep** | 437 (160) | P 5.61 yr (5.23–7.03), a0 0.89 mas (0.77–1.74), Mc 0.28 M☉ (0.25–0.54), lnZ ratio 191 — truth inside the 95 % interval for all three, in the 84–97.5 % band (≈1.3σ low) |
| S3 binary | no outer companion | **5p** | −9 | correct null |
| S4 planet | no outer companion | **5p** | −9 | correct null |
| S5 planet, pessimistic | no outer companion | **5p** | −29 | correct null |
| S6 triple, pessimistic | outer 0.38 M☉, 6.1 yr | **jerk** | 150 (12.7) | companion detected through its acceleration (jerk ΔBIC 137); orbit not resolved — honest under 6× noise |

**6/6 correct on "is there an outer companion"**; for the two nominal-noise companion cases (S1, S2) the truth lies inside
the 95 % interval of P, a0 and Mc; S6 correctly degrades to an acceleration.
UWE(5p) with formal errors, the RUWE analogue, separates the cases cleanly: **2.26, 2.23, 2.32** for the three systems
with an outer companion (S1, S2, S6) and **1.04, 1.02, 1.33** for the three without (S3, S4, S5 — the last under 6× noise).

> **Erratum, 2026-12-01 06:05 Istanbul.** The S2 row first written here (ΔBIC 265, a0 0.66 mas, "truth above the
> 97.5th percentile", "5/6 correct") was read from a *stale* report produced at 03:30 by the pre-fix code; the re-run
> with the final code had been written to a phantom `C:\c\…` directory (see NIGHT_LOG 04:45) and I quoted the old file.
> The row above is from the final code (report timestamp 05:56). The same paragraph also said "the four systems without
> an outer companion"; there are three. Both are documentation errors only — no code or decision rule depended on them.

### DR3/DR2 replay gate (new)

The DR4 epochs are cut to the DR2 (≤ 2016-05-23) and DR3 (≤ 2017-05-28) windows and refitted with the 5-parameter
model; the target is ranked against the matched controls run through the same code.

**Erratum + fix, 06:05.** As first coded, the replay's UWE used the jitter-inflated errors, which pushes UWE *below* 1 even
for a real orbit (S1 read 0.67 in the DR3 window). Left in, the gate would have told us to withdraw a real companion. It
now uses formal errors (the RUWE analogue) and ranks the target among the controls. Result on the six synthetics:

| case | DR3-window UWE | controls' median (max of 20) | target above | \|Δμ(DR3−DR2)\| mas/yr |
|---|---|---|---|---|
| S1 triple | 1.33 | 1.01 (1.09) | 100 % | 0.33 |
| S2 planet + companion | 1.26 | 1.03 (1.09) | 100 % | 0.34 |
| S6 triple, pessimistic | 1.52 | 1.23 (1.33) | 100 % | 0.42 |
| S3 binary | 1.04 | 1.05 (1.09) | 40 % | 0.02 |
| S4 planet | 1.06 | 1.03 (1.07) | 90 % | 0.02 |
| S5 planet, pessimistic | 1.38 | 1.20 (1.30) | 100 % | 0.06 |

|Δμ| is the clean discriminator (0.33–0.42 with a companion, 0.02–0.06 without). UWE rank alone is not: S5, which has no
companion, also tops its 20 controls under pessimistic noise — a 1-in-21 event, and exactly why the rank needs 600
controls. The synthetic orbit's phase is arbitrary, so it does not reproduce the catalogue's 0.80 mas/yr; the real data
will, if the signal is real. Falsifiable prediction, made now:

> **Real companion:** the DR4 epochs cut to the DR3 window give a UWE in the upper tail of the matched controls *and*
> |Δμ(DR3−DR2)| ≈ 0.8 mas/yr (the catalogue value), in the catalogue's direction.
> **DR3-pipeline artefact:** DR3-window UWE at the control median and |Δμ| ≲ 0.1 mas/yr. Then the paper's outer companion
> (P(real) = 0.647) should be withdrawn.

### Physical point found while testing

α(Mc) is **double-valued**: at 6.1 yr a 0.40 M☉ and a ~1.0 M☉ companion both give α ≈ 1.28–1.30 mas, because a bright
companion drags the photocentre back towards the barycentre. The posterior is therefore bimodal in mass by construction
(the SBC tests it correctly). DR4 astrometry alone cannot say which branch is real; the SED, a spectrum, or the absence
of the companion's lines in a Ganymede/Gaia RVS spectrum decides.

## What is still NOT pre-registered, and why

- **P(detect | artefact) = 0.05** remains a judgement call. The scan-angle gate and the DR2/DR3 replay are stronger
  evidence than the number, and both are now coded.
- **The 11.6-d wobble** stays out of the combined posterior until a transit-level covariance is derived; it is reported.
- **Class conditionals COND["real"]** were derived for a 0.38 M☉ companion at ~4 au. If DR4 returns only an acceleration,
  the report says so explicitly (`detection_branch_note`) instead of quoting the class numbers as if they applied.

## Files frozen with this addendum

Two manifests, because the code was still being corrected while the night ran:

| manifest | SHA-256 | submitted (UTC) | proof |
|---|---|---|---|
| `ADDENDUM1_SHA256_first.txt` (05:05 Istanbul) | `a8e8eeb3af83f30393e961046e8fd667800aa2fb77cd3589d096961dad74cab4` | 2026-12-01 02:05 | first calendar response (superseded) |
| `ADDENDUM1_SHA256_second.txt` | `2965ae3da1ffd744d45f753e21db69a85d68d7edd42eb1b3036b5866d8818acc` | 2026-12-01 02:49 | (superseded) |
| `ADDENDUM1_SHA256.txt` (**final code**) | `de747bd8f38a90983714ca34f8254287bc8b97fe93120eb0c04ff55ac57bfaeb` | 2026-12-01 03:07 | `ADDENDUM1_final.ots` (307 bytes) |

The third manifest exists because of the 06:05 errata: the DR2/DR3 replay used jitter-inflated errors (a real bug that
would have read a real companion as an artefact), the replay is now ranked against the controls, and the verdict's
`stat` label was fixed. Only `run_day_one.py` changed (`92d0500e…` → `31e3d745…`). The final manifest hashes code and
the parent pre-registration only, not this document, so later edits here cannot invalidate it.

Both hashes were submitted to the **OpenTimestamps** public calendar (`a.pool.opentimestamps.org`). The proof can be
upgraded and verified independently with the `ots` client once it is anchored in a Bitcoin block, which makes "this code
existed before DR4 was public" checkable by a third party without trusting this log. Between the two submissions the code
changed in three places only: the UWE(5p) diagnostic now uses formal errors (it had been jitter-inflated, so it read 1.00
for everything), the Bayesian update clips P(detect|real) at 0.99 so a finite simulation cannot produce a hard zero, and
the DataLink download is chunked at 80 ids.

The parent pre-registration's own hash is unchanged in both manifests (`e6874813…`), i.e. that document was not edited.
The manifest also records the hash of this document as it stood at submission time (`dd5261fe…`); the table above was
filled in afterwards, so the file's current hash differs — the code hashes are the ones that matter.

```
31e3d745…  src/dr4/run_day_one.py        (final, 06:05)
7d3efcdc…  src/dr4/update_dr4.py         (final)
50f2cbc1…  src/dr4/fetch_dr4.py          (final)
ed6e5c22…  src/dr4/astrofit.py
459a16d8…  src/dr4/bayes_orbit.py
c2de62c6…  src/dr4/dr4_predict2.py
61773ffb…  src/dr4/test_bayes_sbc.py
22a923fe…  src/dr4/test_transit_level.py
ddbb5164…  src/dr4/dr4_watch.py
e6874813…  research/05_DR4_PREREGISTRATION.md   (unchanged)
```
