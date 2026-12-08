# Gaia DR4 day-one report: TIC 317801367

## A. Catalogue
- DR4 source_id 2991678303464551808; RUWE nan (DR3 1.758); AEN nan mas (DR3 0.133)
- astrometric_params nan, astrometry_origin nan; non_single_star 0
- NSS rows: nss_two_body_orbit=0, nss_acceleration_astro=0, nss_masses=0, nss_multiple_orbits=0, nss_non_linear_spectro=0, nss_resolved_pair=0, rvs_two_body_orbit=0, spurious_signal=0, vari_summary=0, vari_planetary_transit=0, vari_eclipsing_binary=0, vari_rad_vel_statistics=0, vari_classifier_result=0

## B. Epoch astrometry
- 1188 CCD obs in 132 transits; UWE(5p) 2.26; jitter(5p) 0.232 mas
- transit level (ML jitter per model): dBIC accel 5.2 (FAP 0.047619047619047616), jerk 258.8 (FAP 0.047619047619047616), Keplerian 430.2 (FAP 0.047619047619047616); Kep vs jerk 171.4; jitter 5p/kep 0.196/0.008 mas
- CCD level (diagnostic only, formal errors, no clip): dBIC accel 65.3, jerk 842.0; 5-sigma outlier fraction 0.0429
- scan-angle harmonics (3th, 5th): the Keplerian beats them by dBIC 442.5
- **verdict: {'best_model': 'kep', 'companion_detected': True, 'stat': 430.1722917648361, 'level': 'transit'}**
- replay of the DR2/DR3 windows: UWE 1.16 (DR2) / 1.33 (DR3) / 2.26 (full); |dmu(DR3-DR2)| = 0.326 mas/yr vs 0.798 in the catalogues
  - DR3-window UWE: target 1.328 is above 100.0 % of 20 controls (median 1.008)
  - |dmu(DR3-DR2)|: target 0.326 is above 100.0 % of 20 controls (median 0.031)
- FAP calibration: UNCALIBRATED (20 controls; the 0.003 target needs >= 300)
- Keplerian: P 2087 +- 184 d, e 0.45 +- 0.03, a0 0.996 +- 0.343 mas, i 96.3, plx 1.3847
- posterior (2.5/16/50/84/97.5 %): P [5.41, 5.65, 6.08, 6.67, 7.27] yr; e [0.38, 0.41, 0.44, 0.47, 0.5]; a0 [0.851, 0.967, 1.205, 1.712, 2.019] mas; i [93.9, 94.6, 95.5, 96.5, 97.3] deg; jitter [0.001, 0.006, 0.016, 0.023, 0.029] mas
- evidence: lnZ(orbit) - lnZ(no orbit) = 187.8 +- 0.3 (nested sampling, paper prior)
- companion mass (Msun, 2.5/16/50/84/97.5 %): [0.27, 0.3, 0.37, 0.54, 0.78]; P(Mc < 0.6) 0.889, P(Mc > 0.8) 0.01975
- b wobble (11.6 d, phase-locked) on Keplerian: dchi2 1.1, amp 16.1 +- 17.3 uas (star predicts 12.0)

## C. Epoch RVs
- 69/69 good epochs, median error 12.6 km/s; control jitter 0.00 km/s (20 stars)
- **K(b) = 7.34 +- 2.23 km/s** (star predicts 8.40, 1 MJ predicts 0.076); ln L(star)/L(K=0) = 5.3
- M_b quantiles (2.5/16/50/84/97.5 %): [40.1, 70.0, 101.8, 134.6, 167.3] MJ
- control K/sigma: {'n': 20, 'mean': -0.07496103921584314, 'sd': 1.0346724779618242}; residual periodogram best {'P': 7.39391550928937, 'dchi2': 21.255823571598384, 'dchi2_at_P_b': 11.818094568190403, 'dchi2_at_2P_b': 0.06134387092917848}
- Student-t (nu = 4) fit: K 7.43 +- 3.07 km/s (2 epochs downweighted); selection: {'n_epochs_flagged': 0, 'n_used': 69, 'frac_rv_outlier_p_gt0p5': None}
- K at 200 trial periods away from the ephemeris: mean -0.09, sd 1.19, 99th pct 3.03, max 3.13 (sigma_K calibration)
- free-phase amplitude 7.73 km/s, phase offset 18.8 deg (amp_free/K 1.05)

## D. Epoch photometry
- G: 140 points, 2 in transit; oot sd 1.4 mmag; in-transit: dt -0.12 h -> +12.9 mmag (z +8.9); dt +1.65 h -> +8.5 mmag (z +5.9)
- BP: 140 points, 2 in transit; oot sd 3.1 mmag; in-transit: dt -0.12 h -> +15.6 mmag (z +5.0); dt +1.65 h -> +9.5 mmag (z +3.0)
- RP: 140 points, 2 in transit; oot sd 2.9 mmag; in-transit: dt -0.12 h -> +11.1 mmag (z +3.8); dt +1.65 h -> +7.7 mmag (z +2.6)

## F. Light-travel time in the TESS transit times
- over 400 orbit-posterior samples: predicted LTTE half-range [3.306318550853687, 4.527418431608233, 8.651138802541324] min; fitted scale s [-0.44576379374601616, -0.23743082031956225, 0.3270148693209886] +- [0.208458063391282, 0.455676087596927, 0.726549144547132] (on F: |s| = 1; on outer companion: |s| = M_F/M_c [2.530290499585644, 3.573938996441746, 4.352888597570424]; none: 0); marginal lnL onF -9.5, on companion -44.3, zero -8.1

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
 "detection_branch": "kep",
 "astrometry_only": {
  "P_real": 0.9732553990066936,
  "GP": 0.07158230664760092,
  "BD": 0.16135247076465972,
  "VLMS": 0.737779657255125,
  "SEB": 0.029285565332614494,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.7246298709808499,
   "binary star (F + 0.11 Msun, no outer)": 0.013149786274275101,
   "giant planet + outer companion": 0.061595975583039295,
   "giant planet, no outer": 0.009986331064561623,
   "brown dwarf + outer companion": 0.15847319034497134,
   "brown dwarf, no outer": 0.002879280419688371,
   "eclipses not on F (bound EB)": 0.029285565332614494
  }
 },
 "rv_likelihoods": {
  "GP": 0.0069387253225844485,
  "BD": 0.18730490932267344,
  "VLMS": 0.8083622622955737,
  "SEB": 0.004507969016686575
 },
 "rv_only": {
  "P_real": 0.7345713609114686,
  "GP": 0.002145735766239253,
  "BD": 0.04812975626911445,
  "VLMS": 0.9494933832970414,
  "SEB": 0.00023112466760505943,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.6985119938058656,
   "binary star (F + 0.11 Msun, no outer)": 0.25098138949117577,
   "giant planet + outer companion": 0.00050966362417376,
   "giant planet, no outer": 0.0016360721420654932,
   "brown dwarf + outer companion": 0.0353961939284966,
   "brown dwarf, no outer": 0.012733562340617847,
   "eclipses not on F (bound EB)": 0.00023112466760505943
  }
 },
 "wobble_likelihoods": {
  "GP": 0.5687394486431455,
  "BD": 0.562470060873794,
  "VLMS": 0.5181258853984316,
  "SEB": 0.5688271954742801
 },
 "all_with_wobble": {
  "P_real": 0.9820684816823356,
  "GP": 0.0008655602549584594,
  "BD": 0.05208621032313092,
  "VLMS": 0.9468181310979842,
  "SEB": 0.00023009832392636217,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.9299425559284703,
   "binary star (F + 0.11 Msun, no outer)": 0.01687557516951392,
   "giant planet + outer companion": 0.0007448073529194855,
   "giant planet, no outer": 0.00012075290203897387,
   "brown dwarf + outer companion": 0.051156749467598676,
   "brown dwarf, no outer": 0.0009294608555322388,
   "eclipses not on F (bound EB)": 0.00023009832392636217
  }
 },
 "all": {
  "P_real": 0.9820776714369397,
  "GP": 0.0007918607803609755,
  "BD": 0.04818237789952206,
  "VLMS": 0.9508152875485076,
  "SEB": 0.00021047377160934736,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.9338684692205353,
   "binary star (F + 0.11 Msun, no outer)": 0.016946818327972336,
   "giant planet + outer companion": 0.0006813895720405065,
   "giant planet, no outer": 0.00011047120832046905,
   "brown dwarf + outer companion": 0.047322579616901,
   "brown dwarf, no outer": 0.0008597982826210625,
   "eclipses not on F (bound EB)": 0.00021047377160934736
  }
 },
 "sensitivity_P_det_artefact": {
  "0.01": 0.9963633931166536,
  "0.05": 0.9820776714369397,
  "0.1": 0.9647864516571509,
  "0.2": 0.9319685326776911
 }
}
```