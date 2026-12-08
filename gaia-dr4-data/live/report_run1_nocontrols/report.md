# Gaia DR4 day-one report: TIC 317801367

## A. Catalogue
- DR4 source_id 2991678303464551808; RUWE nan (DR3 1.758); AEN nan mas (DR3 0.133)
- astrometric_params 2079, astrometry_origin nss_two_body_orbit; non_single_star 3
- NSS rows: nss_two_body_orbit=2, nss_acceleration_astro=0, nss_masses=2, nss_multiple_orbits=0, nss_non_linear_spectro=0, nss_resolved_pair=0, rvs_two_body_orbit=1, spurious_signal=1, vari_summary=0, vari_planetary_transit=0, vari_eclipsing_binary=0, vari_rad_vel_statistics=1, vari_classifier_result=1

## B. Epoch astrometry
- 1095 CCD obs in 125 transits; UWE(5p) 2.09; jitter(5p) 0.185 mas
- transit level (ML jitter per model): dBIC accel -1.8 (FAP nan), jerk -3.6 (FAP nan), Keplerian 344.7 (FAP nan); Kep vs jerk 348.4; jitter 5p/kep 0.196/0.008 mas
- CCD level (diagnostic only, formal errors, no clip): dBIC accel 46.1, jerk 91.3; 5-sigma outlier fraction 0.0164
- scan-angle harmonics (3th, 5th): the Keplerian beats them by dBIC 361.7
- **verdict: {'best_model': 'kep', 'companion_detected': True, 'stat': 344.7239954040127, 'level': 'transit'}**
- replay of the DR2/DR3 windows: UWE 1.12 (DR2) / 1.98 (DR3) / 2.09 (full); |dmu(DR3-DR2)| = 0.739 mas/yr vs 0.798 in the catalogues
- FAP calibration: UNCALIBRATED (0 controls; the 0.003 target needs >= 300)
- Keplerian: P 790 +- 4 d, e 0.05 +- 0.04, a0 0.432 +- 0.010 mas, i 73.5, plx 1.2844
- posterior (2.5/16/50/84/97.5 %): P [2.14, 2.15, 2.17, 2.17, 2.18] yr; e [0.0, 0.02, 0.06, 0.11, 0.15]; a0 [0.411, 0.421, 0.431, 0.44, 0.451] mas; i [71.1, 72.2, 73.5, 74.8, 76.4] deg; jitter [0.016, 0.021, 0.025, 0.03, 0.035] mas
- evidence: lnZ(orbit) - lnZ(no orbit) = 150.2 +- 0.3 (nested sampling, paper prior)
- companion mass (Msun, 2.5/16/50/84/97.5 %): [0.26, 0.26, 0.27, 0.28, 0.29]; P(Mc < 0.6) 1.0, P(Mc > 0.8) 0.0
- b wobble (11.6 d, phase-locked) on Keplerian: dchi2 1.7, amp 17.8 +- 16.1 uas (star predicts 12.0)

## C. Epoch RVs
- 64/69 good epochs, median error 7.1 km/s; control jitter 0.00 km/s (0 stars)
- **K(b) = 9.45 +- 1.23 km/s** (star predicts 8.40, 1 MJ predicts 0.076); ln L(star)/L(K=0) = 29.1
- M_b quantiles (2.5/16/50/84/97.5 %): [97.4, 114.8, 133.0, 151.4, 169.7] MJ
- control K/sigma: {'n': 0, 'mean': None, 'sd': None}; residual periodogram best {'P': 11.616795485832474, 'dchi2': 65.9230881857422, 'dchi2_at_P_b': 57.862415087501304, 'dchi2_at_2P_b': 16.164334973053656}
- Student-t (nu = 4) fit: K 9.19 +- 1.67 km/s (3 epochs downweighted); selection: {'n_epochs_flagged': 2, 'n_used': 64, 'frac_rv_outlier_p_gt0p5': 0.17391304347826086}
- K at 200 trial periods away from the ephemeris: mean 0.05, sd 2.25, 99th pct 4.73, max 4.88 (sigma_K calibration)
- free-phase amplitude 9.80 km/s, phase offset -8.6 deg (amp_free/K 1.04)

## D. Epoch photometry
- G: 129 points, 2 in transit; oot sd 1.4 mmag; in-transit: dt -0.12 h -> +13.3 mmag (z +9.7); dt +1.66 h -> -0.8 mmag (z -0.6)
- BP: 117 points, 2 in transit; oot sd 3.2 mmag; in-transit: dt -0.11 h -> +10.9 mmag (z +3.5); dt +1.67 h -> +1.3 mmag (z +0.4)
- RP: 113 points, 2 in transit; oot sd 2.3 mmag; in-transit: dt -0.11 h -> +12.0 mmag (z +5.2); dt +1.67 h -> +1.4 mmag (z +0.6)

## F. Light-travel time in the TESS transit times
- over 400 orbit-posterior samples: predicted LTTE half-range [2.171736158222956, 2.26449473007297, 2.3808991167015563] min; fitted scale s [0.14594831512099984, 0.218385625779274, 0.2668326472037735] +- [1.0868281402459323, 1.160434211478555, 1.2329126268608133] (on F: |s| = 1; on outer companion: |s| = M_F/M_c [4.627194933840847, 4.746198442217866, 4.881036794280232]; none: 0); marginal lnL onF -8.3, on companion -inf, zero -8.1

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
  "GP": 3.4076119188500476e-12,
  "BD": 0.0005367532162691639,
  "VLMS": 0.606573275368495,
  "SEB": 1.64614722473001e-13
 },
 "rv_only": {
  "P_real": 0.7356680550100693,
  "GP": 1.4787454612294126e-12,
  "BD": 0.00019354676145185177,
  "VLMS": 0.9998064532370574,
  "SEB": 1.1843520135997623e-14,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.7355257144031159,
   "binary star (F + 0.11 Msun, no outer)": 0.2642807388339416,
   "giant planet + outer companion": 3.512374556358335e-13,
   "giant planet, no outer": 1.127508005593579e-12,
   "brown dwarf + outer companion": 0.00014234060659431354,
   "brown dwarf, no outer": 5.120615485753822e-05,
   "eclipses not on F (bound EB)": 1.1843520135997623e-14
  }
 },
 "wobble_likelihoods": {
  "GP": 0.4357041028807643,
  "BD": 0.4361245927897252,
  "VLMS": 0.428178698472851,
  "SEB": 0.435690716466456
 },
 "all_with_wobble": {
  "P_real": 0.9821765357340855,
  "GP": 5.545323185318579e-13,
  "BD": 0.00019707895357519637,
  "VLMS": 0.9998029210458594,
  "SEB": 1.095922864214602e-14,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.981982973587478,
   "binary star (F + 0.11 Msun, no outer)": 0.017819947458381443,
   "giant planet + outer companion": 4.771704175509306e-13,
   "giant planet, no outer": 7.736190098092725e-14,
   "brown dwarf + outer companion": 0.00019356214611961433,
   "brown dwarf, no outer": 3.516807455582028e-06,
   "eclipses not on F (bound EB)": 1.095922864214602e-14
  }
 },
 "all": {
  "P_real": 0.9821765358102029,
  "GP": 5.4495649088944e-13,
  "BD": 0.00019348900344309951,
  "VLMS": 0.9998065109960012,
  "SEB": 1.0770312352553999e-14,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.9819864995522867,
   "binary star (F + 0.11 Msun, no outer)": 0.01782001144371451,
   "giant planet + outer companion": 4.689304980334792e-13,
   "giant planet, no outer": 7.602599285596087e-14,
   "brown dwarf + outer companion": 0.00019003625743680314,
   "brown dwarf, no outer": 3.45274600629638e-06,
   "eclipses not on F (bound EB)": 1.0770312352553999e-14
  }
 },
 "sensitivity_P_det_artefact": {
  "0.01": 0.9963837437916155,
  "0.05": 0.9821765358102029,
  "0.1": 0.9649772975041702,
  "0.2": 0.9323247646425977
 }
}
```