# 05 — Gaia DR4: pre-registered predictions and decision rules for TIC 317801367

Written 2026-12-01, 03:40 Istanbul (00:40 UTC), before Gaia DR4 exists. The SHA-256 of this file is recorded in
NIGHT_LOG.md. Do not edit it after the release; corrections go into a dated addendum below the line at the end.

Target: Gaia DR3 2991678303464551808 = TIC 317801367. G = 13.07, G_RVS = 12.47, BP−RP = 0.69, ϖ(DR3) = 1.341 mas.
Paper v3.2 priors: P(companion real) = 0.647; b is a star 0.655, a brown dwarf 0.143, a planet 0.173, a bound EB 0.029.

## Noise model behind every number below (documented, not tuned)
- **Epoch astrometry.** Per-CCD along-scan error 0.113 mas (interpolated from the DR4 pre-release stars at G = 11.9 and
  14.0). Formal errors are accurate (×1.015). The per-transit correlated term is 0.015 mas ("nominal"). The pessimistic
  variant uses 0.084 mas, which reproduces the DR3-like 0.092 mas per transit. The 140 GOST FoV transits in the DR4
  window are thinned to 92 %, with 9 AF CCDs each.
- **Epoch RVs.** 82 forecast RVS-row transits, 90 % kept (≈74 epochs). The per-epoch error is 12.6 km/s
  (DR3 2.126 km/s × √35); 9 and 16 km/s are the bracketing cases.
- **Companion posterior.** The paper's own posterior (4 seeds × 20,000 draws, re-dumped tonight), with 1,500 draws simulated.

## P1 — Identity
`dr3_neighbourhood` returns one probable match, within 0.1″ and |ΔG| < 0.05. If not, the cone fallback is used.
Any other outcome (no match, or two DR4 sources) is itself a finding: it would mean a close pair that DR3 merged.
In that case **stop and re-plan**, because a resolved close neighbour is one of the artefact routes.

## P2 — Is the outer companion real? (epoch astrometry, catalogue)

| statistic | if real (P = 0.647) | if artefact (0.353) |
|---|---|---|
| single-star UWE from the 66-month epochs ("RUWE") | median 3.4; 95 % 1.6–6.8; > 1.4 in 99.9 % | 1.00–1.06 (nominal); ≤ 1.31 (pessimistic) |
| transit-level ΔBIC, Keplerian vs 5p | ≫ 100 (2.5 % quantile ≈ 1,700) | < 0 typical; > 20 in 0/40 nulls |
| Keplerian preferred over a cubic (jerk) | in 98 % of draws | — |
| Gaia's own NSS table | an orbital-type solution is likely | none |
| photocentre orbit size a0 within 10 % of truth | 72 % of draws (53 % pessimistic) | — |
| ... by period | < 5 yr: 96–97 %; 5–8 yr: 80 %; > 8 yr: 27 % | — |

**Forecast:** P(DR4 shows the orbit) = 0.647 × 0.997 + 0.353 × 0.05 = **0.66**.

**Decision rule (B in run_day_one.py).** The companion counts as *detected* if the transit-level ΔBIC
(maximum-likelihood jitter per model) exceeds 20 **and** exceeds the 99.7th percentile of the matched control stars.
Otherwise it is *not detected*. The model is upgraded to a Keplerian only if it beats the cubic by ΔBIC > 20.

**Update.** P(detect | real) = 0.997, taken from the simulation. P(detect | artefact) = 0.05 is my allowance for an
artefact that recurs; 0.01–0.20 is reported as sensitivity. Detected → P(real) ≈ 0.97 (0.93–0.996 over that range).
Not detected → P(real) ≈ 0.02.

**Ambiguous zone, declared in advance.** RUWE between 1.2 and 1.6 with ΔBIC between 20 and 100 is neither outcome.
It means the noise model is wrong or the companion sits in the far tail (long P, small α). Report it as ambiguous;
do not force a verdict.

## P3 — Is b a star? (epoch radial velocities at the TESS ephemeris)
- **Availability.** Epoch RVs exist (`all_source_flags.has_epoch_rv = true`), with 74 ± 10 valid epochs.
  If none exist, P3 is void.
- **Fit.** v = γ − K sin 2πφ + quadratic trend, with φ from T0 = 2458475.81296 BJD_TDB and P = 11.6245058 d.
  The jitter is fixed in advance as the median maximum-likelihood jitter of the control stars.
- **Expected K̂.** Star: 8.4 ± 2.2 km/s. Planet: 0.08 ± 2.2. Brown dwarf: 1–5.5 ± 2.2.
- **Forecast at 12.6 km/s per epoch** (by mixing the class priors with the simulated power):
  P(RV says star, ln L(star)/L(0) > +3) = **0.60**;
  P(RV says not-star, < −3) = **0.25**;
  ambiguous 0.16.
  At 9 km/s: 0.67 / 0.29 / 0.04. At 16 km/s: 0.48 / 0.20 / 0.32.
- **Sign check.** The star case needs K̂ > 0, not just |K̂| large. Negative K̂ at > 3σ would mean a wrong ephemeris
  or a wrong sign convention. In that case stop: it is not physics.
- **Phase check.** A free-phase fit should give a phase offset consistent with 0. An offset near 180° means a sign error.
  Power at 2P (23.25 d) instead of P would point to an EB at twice the period, which the paper's odd/even test already
  disfavours.
- **Limitation, stated in advance.** This test cannot separate a planet from a 13–30 M_J brown dwarf.

## P4 — Gaia sees the transit (epoch photometry)
Two of Gaia's visits fall inside a transit, both on 2017-11-11:

| BJD_TDB | Δt from mid-transit | predicted ΔG |
|---|---|---|
| 2458068.950 | −0.12 h (flat bottom) | **+12.6 mmag**; up to ≈ +14 with G-band limb darkening |
| 2458069.024 | +1.65 h (egress) | +4 to +9 mmag |

The ephemeris uncertainty there is 3.4 min.

If the host were the red dwarf 21.8″ away, Gaia would see ≈0 mmag, because it resolves the pair.
A null at the flat-bottom point (|ΔG| < 4 mmag at > 3σ) would contradict the paper's host assignment and must be
reported first. Predicted: dip present with P ≈ 0.97, which is the paper's P(on F) plus the bound-EB case, since a
bound EB also dips inside Gaia's PSF.

## P5 — Side tests (reported, low weight)
- **11.6-d photocentre wobble, phase-locked.** Star case 12.0 µas. Expected ln L(star)/L(planet) is only
  +0.35 (median) when b is a star. Not decisive, by design.
- **Light-travel time in the TESS transit times, once DR4 gives the outer orbit.** Transits on the F star need a
  scale |s| = 1; transits on the outer companion need |s| = M_F/M_c ≈ 3.4, with opposite sign; no effect gives s = 0.
- **`vari_planetary_transit` / `vari_eclipsing_binary`.** The star is **not** listed (≈90 %): Gaia has only two
  in-transit points.
- **DR4 parallax.** Consistent with DR3 1.341 ± 0.019 mas within 3σ if there is no companion. If the companion is
  real, the DR3 parallax may be biased; then use the orbit-fitted parallax.

## P6 — Combined outcome table (posterior after DR4), from update_dr4.py

| DR4 shows | P(real) | b star | b BD | b planet | leader |
|---|---|---|---|---|---|
| orbit + K̂ = 8.4 | 0.98 | 0.98 | 0.02 | 0.00 | triple star 0.96 |
| orbit + K̂ = 0 | 0.93 | 0.01 | 0.44 | 0.39 | BD + companion 0.44 |
| no orbit + K̂ = 8.4 | 0.03 | 0.98 | 0.02 | 0.00 | binary star 0.95 |
| no orbit + K̂ = 0 | 0.01 | 0.00 | 0.12 | 0.81 | single giant planet 0.81 |

## What would falsify my *setup* rather than a hypothesis
- The control stars' RVs give K/σ_K with a standard deviation ≠ 1 ± 0.2 at the target's ephemeris.
  Then the RV error model is wrong; refit it with a control-derived jitter before interpreting the target.
- The control stars' transit-level ΔBIC(Kep) exceeds 20 in > 5 % of them.
  Then the astrometric noise model is wrong; raise the threshold to the controls' 99.7th percentile, which the code
  already does, and say so.
- The epoch-astrometry format differs from the pre-release.
  `ea_io.ccd_table` fails loudly; fix the loader and do not touch the statistics.

---
(Addenda after the release go below this line, dated.)
