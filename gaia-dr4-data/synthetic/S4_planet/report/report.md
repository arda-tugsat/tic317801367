# Gaia DR4 day-one report: TIC 317801367

## A. Catalogue
- DR4 source_id 2991678303464551808; RUWE nan (DR3 1.758); AEN nan mas (DR3 0.133)
- astrometric_params nan, astrometry_origin nan; non_single_star 0
- NSS rows: nss_two_body_orbit=0, nss_acceleration_astro=0, nss_masses=0, nss_multiple_orbits=0, nss_non_linear_spectro=0, nss_resolved_pair=0, rvs_two_body_orbit=0, spurious_signal=0, vari_summary=0, vari_planetary_transit=0, vari_eclipsing_binary=0, vari_rad_vel_statistics=0, vari_classifier_result=0

## B. Epoch astrometry
- 1170 CCD obs in 130 transits; UWE(5p) 1.02; jitter(5p) 0.021 mas
- transit level (ML jitter per model): dBIC accel 2.9 (FAP 0.047619047619047616), jerk -2.2 (FAP 0.047619047619047616), Keplerian -8.9 (FAP 0.047619047619047616); Kep vs jerk -6.7; jitter 5p/kep 0.008/0.008 mas
- CCD level (diagnostic only, formal errors, no clip): dBIC accel -1.4, jerk -10.8; 5-sigma outlier fraction 0.0000
- scan-angle harmonics (3th, 5th): the Keplerian beats them by dBIC -3.4
- **verdict: {'best_model': '5p', 'companion_detected': False, 'stat': 0.0, 'level': 'transit'}**
- replay of the DR2/DR3 windows: UWE 1.06 (DR2) / 1.05 (DR3) / 1.02 (full); |dmu(DR3-DR2)| = 0.021 mas/yr vs 0.798 in the catalogues
- FAP calibration: UNCALIBRATED (20 controls; the 0.003 target needs >= 300)
- best Keplerian trial (rejected): P 1426 d, a0 0.083 mas, e 0.95
- b wobble (11.6 d, phase-locked) on Keplerian: dchi2 2.5, amp 13.2 +- 8.2 uas (star predicts 12.0)

## C. Epoch RVs
- 69/69 good epochs, median error 12.6 km/s; control jitter 0.00 km/s (20 stars)
- **K(b) = 1.08 +- 2.23 km/s** (star predicts 8.40, 1 MJ predicts 0.076); ln L(star)/L(K=0) = -5.3
- M_b quantiles (2.5/16/50/84/97.5 %): [1.3, 8.5, 26.5, 51.7, 79.6] MJ
- control K/sigma: {'n': 20, 'mean': 0.1463587946797485, 'sd': 1.0455040912480156}; residual periodogram best {'P': 1.9217253158876193, 'dchi2': 8.4599053621993, 'dchi2_at_P_b': 0.24846210720140505, 'dchi2_at_2P_b': 1.3118173616078437}
- Student-t (nu = 4) fit: K 0.73 +- 2.98 km/s (0 epochs downweighted); selection: {'n_epochs_flagged': 0, 'n_used': 69, 'frac_rv_outlier_p_gt0p5': None}
- K at 200 trial periods away from the ephemeris: mean -0.13, sd 0.88, 99th pct 1.97, max 2.24 (sigma_K calibration)
- free-phase amplitude 1.09 km/s, phase offset 10.8 deg (amp_free/K 1.01)

## D. Epoch photometry
- G: 140 points, 2 in transit; oot sd 1.6 mmag; in-transit: dt -0.12 h -> +14.8 mmag (z +9.1); dt +1.65 h -> +6.5 mmag (z +4.0)
- BP: 140 points, 2 in transit; oot sd 3.1 mmag; in-transit: dt -0.12 h -> +12.5 mmag (z +4.0); dt +1.65 h -> +6.5 mmag (z +2.1)
- RP: 140 points, 2 in transit; oot sd 3.0 mmag; in-transit: dt -0.12 h -> +17.6 mmag (z +5.9); dt +1.65 h -> +7.2 mmag (z +2.4)

## F. Light-travel time in the TESS transit times
- no Keplerian outer orbit

## E. Updated probabilities
```
{
 "prior": {
  "P_real": 0.6476286740140771,
  "GP": 0.17256161148028035,
  "BD": 0.14338778142572672,
  "VLMS": 0.6554409257664984,
  "SEB": 0.028609681327494564,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.4821869809027301,
   "binary star (F + 0.11 Msun, no outer)": 0.17325394486376824,
   "giant planet + outer companion": 0.04098751471829529,
   "giant planet, no outer": 0.13157409676198506,
   "brown dwarf + outer companion": 0.10545205527206983,
   "brown dwarf, no outer": 0.037935726153656896,
   "eclipses not on F (bound EB)": 0.028609681327494564
  }
 },
 "assumptions": {
  "P_det_real": 0.99,
  "P_det_artefact": 0.05,
  "source": "dr4_predictions_v2_nominal.json",
  "horizon_caveat": "COND['real'] (GP 0.063 / BD 0.163 / VLMS 0.744) was derived for a 0.38 Msun companion at ~4 au; an acceleration-only detection allows much wider, heavier companions, for which the giant-planet fraction rises"
 },
 "detection_branch": "5p",
 "astrometry_only": {
  "P_real": 0.018979295015937855,
  "GP": 0.3675105281460336,
  "BD": 0.10870545982859499,
  "VLMS": 0.4964791807838244,
  "SEB": 0.027304831241547062,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.0141308890890745,
   "binary star (F + 0.11 Msun, no outer)": 0.4823482916947499,
   "giant planet + outer companion": 0.001201173087329534,
   "giant planet, no outer": 0.36630935505870404,
   "brown dwarf + outer companion": 0.0030903598734142754,
   "brown dwarf, no outer": 0.10561509995518072,
   "eclipses not on F (bound EB)": 0.027304831241547062
  }
 },
 "rv_likelihoods": {
  "GP": 0.9279367832056772,
  "BD": 0.7200621004197255,
  "VLMS": 0.011249227934763118,
  "SEB": 0.8886649901135741
 },
 "rv_only": {
  "P_real": 0.4601265604314459,
  "GP": 0.5406529533948111,
  "BD": 0.34860860233881247,
  "VLMS": 0.024895008187339984,
  "SEB": 0.08584343607903647,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.018314463387168276,
   "binary star (F + 0.11 Msun, no outer)": 0.0065805448001717065,
   "giant planet + outer companion": 0.12841802237858677,
   "giant planet, no outer": 0.4122349310162243,
   "brown dwarf + outer companion": 0.25637814628712635,
   "brown dwarf, no outer": 0.09223045605168613,
   "eclipses not on F (bound EB)": 0.08584343607903647
  }
 },
 "wobble_likelihoods": {
  "GP": 0.5732199210117884,
  "BD": 0.5377937414154177,
  "VLMS": 0.3008589255872258,
  "SEB": 0.5736800774820262
 },
 "all_with_wobble": {
  "P_real": 0.00856060318290524,
  "GP": 0.7721133968241604,
  "BD": 0.16626800730565844,
  "VLMS": 0.006636793364460661,
  "SEB": 0.05498180250572061,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.0001888977314058498,
   "binary star (F + 0.11 Msun, no outer)": 0.006447895633054811,
   "giant planet + outer companion": 0.002523578949725334,
   "giant planet, no outer": 0.769589817874435,
   "brown dwarf + outer companion": 0.004726790897349168,
   "brown dwarf, no outer": 0.16154121640830926,
   "eclipses not on F (bound EB)": 0.05498180250572061
  }
 },
 "all": {
  "P_real": 0.008891660387841812,
  "GP": 0.7592691122682482,
  "BD": 0.17427250261767066,
  "VLMS": 0.012434585581452632,
  "SEB": 0.0540237995326286,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.0003539156454510426,
   "binary star (F + 0.11 Msun, no outer)": 0.01208066993600159,
   "giant planet + outer companion": 0.0024815986314678028,
   "giant planet, no outer": 0.7567875136367804,
   "brown dwarf + outer companion": 0.00495434865901247,
   "brown dwarf, no outer": 0.16931815395865818,
   "eclipses not on F (bound EB)": 0.0540237995326286
  }
 },
 "sensitivity_P_det_artefact": {
  "0.01": 0.008535467825955668,
  "0.05": 0.008891660387841812,
  "0.1": 0.009381007479799346,
  "0.2": 0.010541272445317247
 }
}
```