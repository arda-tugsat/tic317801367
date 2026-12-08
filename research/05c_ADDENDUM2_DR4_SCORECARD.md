# Addendum 2 to the DR4 pre-registration — scorecard after the release (2026-12-04, Istanbul)

*Parent: `05_DR4_PREREGISTRATION.md`, SHA-256
`e6874813fa6a061b1d90c8f8ca49c0b1e11737ced0c6296a0c58e733eec03dc9` (re-checked at 01:37 on 2026-12-04, after the run:
unchanged). Forecasts in force on release day: the parent as amended by `05b_ADDENDUM1.md` (2026-12-01). Frozen code:
manifest `de747bd8…`; `run_day_one.py` = `31e3d745…` (re-checked, unchanged).*

*The parent says addenda go below its last line. I have put this one in a separate file instead, like Addendum 1, so
that the parent's fingerprint stays valid. Nothing in the parent or in Addendum 1 was edited.*

## What was run

| run | when | controls | status |
|---|---|---|---|
| 1 (`live/report_run1_nocontrols/`) | 2026-12-03 22:54 | none (they did not exist yet) | **not** the pre-registered result; kept |
| 2 (`live/report_run2_controls/`) | 2026-12-04 01:20–01:37 | 600 astrometric, 120 RV | **the pre-registered result** |

Deviations from the frozen procedure (all in the download path, none in the statistics; details in
`08_DR4_NIGHT2_LOG.md`, ledger D1–D7): the frozen downloader could not be used because ESA renamed the DataLink
structures (D3) and cancels the single control-star cone query after 55 s (D4); both were replaced by new, unhashed
download scripts that deliver the same files and the same control selection. `run_day_one.py` read those files
unmodified.

## Scorecard

| # | Pre-registered | Observed | Score |
|---|---|---|---|
| P1 | one probable DR3 match, \|ΔG\| < 0.05 | one row, `probable_match` true, 0.18 mas, ΔG 0.015 | **right** |
| P2 rule | detected if ΔBIC(Kep) > 20 **and** above the controls' 99.7th percentile | ΔBIC 344.7; controls' 99.7th percentile 235.5, largest 290.7; target above all 600 (FAP ≤ 0.0017) | **detected** |
| P2 | Keplerian beats the cubic by > 20 | by 348 (and scan-angle harmonics by 362) | **right** |
| P2 | Gaia's own NSS table shows an orbital solution (if real) | `Orbital`, 790.95 ± 3.96 d, significance 43 | **right** |
| P2 forecast | P(DR4 shows the orbit) = 0.66 | it does | consistent (one event) |
| P2 size (parent) | ΔBIC 2.5 % quantile ≈ 1,700; UWE 3.4 (1.6–6.8) | 344.7; 2.09 | **ΔBIC wrong** (already replaced by Addendum 1); UWE inside |
| P2 size (Addendum 1) | ΔBIC 655 (304–763) nominal, 365 (48–494) pessimistic; rehearsal UWE 2.2–2.4 with a companion, 1.0–1.3 without | 344.7; 2.09 | **right** for ΔBIC (inside both ranges, at the low edge of nominal); UWE on the companion side, just below the rehearsed values |
| Addendum 1 replay | DR3-window UWE in the controls' upper tail and \|Δμ(DR3−DR2)\| ≈ 0.8 mas/yr in the catalogue's direction | UWE 1.98, above all 600; Δμ 0.739 mas/yr, 6° from the catalogue direction | **right** |
| P2 setup check | controls with ΔBIC > 20 in ≤ 5 % | 38 of 600 = 6.3 % | **tripped**; consequence as pre-registered: the 99.7th-percentile gate decides (it did) |
| P3 availability | 74 ± 10 valid epochs | 69 epochs, 64 good | **right** |
| P3 noise | 12.6 km/s per epoch (bracket 9–16) | median 7.1 km/s | **wrong** (better than the bracket) |
| P3 rule | "star" if ln L(star)/L(0) > +3 | +23.7 | **star** |
| P3 size | K = 8.4 ± 2.2 km/s for a star | 9.39 ± 1.36 (control jitter 2.85 km/s) | **right** (0.45σ) |
| P3 sign, phase, 2P | K > 0; phase offset ≈ 0; no power at 2P | K > 0; −8.1° (1σ); Δχ² 46.9 at P, 13.3 at 2P; blind peak 11.617 d | **right** |
| P3 setup check | sd of the controls' K/σ = 1 ± 0.2 | **1.58** | **FAILED as written** — see below |
| P4 flat bottom | +12.6 mmag (to +14) at −0.12 h | +13.3 mmag (9.7σ) in G; +10.9 BP, +12.0 RP | **right** |
| P4 egress | +4 to +9 mmag at +1.65 h | −0.8 ± 1.4 mmag | **pre-registration error**: a correct transit model gives +1.4 mmag there |
| P5 wobble | 12.0 µas for a star; not decisive | 17.8 ± 16.1 µas | uninformative, as stated |
| P5 light-travel time | \|s\| = 1 if the transits are on the F star; ≈ 3.4 (opposite sign) if on the outer companion | s = 0.22 ± 1.16; the outer-companion case (4.7 for the real mass) is excluded | on-F and no-effect not separated; **outer-companion host excluded** |
| P5 variability tables | star not listed (≈ 90 %) | not listed | **right** |
| P5 parallax | use the orbit-fitted parallax if the companion is real | 1.2844 ± 0.0081 mas (DR3 1.341, single-star DR4 1.314) | applied |
| P6 | orbit + K = 8.4 → P(real) 0.98, b star 0.98, triple star 0.96 | P(real) 0.982, b star 0.9995, triple star 0.982 | **right** |

## The failed RV setup check

The parent says: if the controls' K/σ does not have a standard deviation of 1 ± 0.2, "the RV error model is wrong; refit
it with a control-derived jitter before interpreting the target". The frozen code already uses a control-derived
jitter (the median, 2.85 km/s), and the standard deviation is still 1.58. The check failed.

Diagnosis, made after the release and therefore exploratory (`src/dr4/night2_rv_controls.py`):

| control sample | n | sd of K/σ | robust sd |
|---|---|---|---|
| all, frozen procedure (everyone gets the median jitter) | 120 | 1.58 | 0.95 |
| without the 37 stars whose own scatter exceeds twice the median | 83 | 0.84 | 0.77 |
| stars whose scatter is within 1.5 km/s of the target's (2.97 km/s) | 33 | 0.83 | 0.64 |
| all, each fitted with its own jitter | 120 | 0.97 | 0.83 |

The width comes from velocity-variable control stars (scatter up to 50 km/s), not from an error model that is too
optimistic for a star like the target. The check was badly designed: a single median jitter cannot describe a sample
with such a tail. What the control sample does and does not support:

- Under the frozen procedure **1 of 120 controls reaches the target's |K/σ| = 6.9** (a star scattering by 20 km/s),
  and 6 of 120 reach |K| ≥ 9.4 km/s. A control-rank false-alarm rate for the target would therefore be about 1 %, not
  the 10⁻¹¹ that a Gaussian 6.9σ suggests.
- With each star's own jitter no control exceeds 3.5.
- The significance I quote for the target rests on tests of the target's own data: 0 of 200,000 permutations of its
  velocities reach the observed K (p < 5×10⁻⁶), and three extractions that do not share Gaia's velocity pipeline
  give the same K (see `10_DR4_SYSTEM_REPORT.md`).

## Where the pre-registered model itself was wrong

1. **The quadratic trend in the P3 fit absorbs part of the outer orbit and biases K high.** With the outer orbit
   fixed at its astrometric amplitude the same velocities give K = 7.86 ± 1.32 km/s (BIC 346.3 against 355.8 for the
   quadratic). The pre-registered 9.39 ± 1.36 stands as the pre-registered number; the mass of b is taken from the
   exploratory 7.9–8.6 km/s. The class verdict does not depend on which is used.
2. **The P4 egress prediction** (+4 to +9 mmag) did not come from the transit model.
3. **P5's mass ratio** (3.4) assumed the paper's 0.38-M☉ companion; the measured 0.26–0.27 M☉ gives 4.7.

## What is exploratory

Everything in `src/dr4/night2_*.py` was designed after seeing the data and is labelled so: the joint velocity model,
the re-extraction of velocities from the epoch spectra, the mutual inclination and precession, the duration trend, the
fourth-body limits, the stability maps. None of it is a pre-registered result.

---

**Correction, 2026-12-04 (found while writing paper v4).** The P4 egress row above says that a correct transit model gives
+1.4 mmag at +1.65 h. I cannot reproduce that number. `results/dr4_night2_gaia_transit.json` gives +3.26 mmag if the
transit geometry in 2017 was the TESS average (`pred_egress_mmag_if_no_change`) and +0.32 mmag if the transit was shorter
then, as the duration trend implies (`pred_egress_mmag_at_trend`). The verdict of the row is unchanged: the pre-registered
forecast of +4 to +9 mmag was not computed from the transit model and was wrong. The row is left as written.
