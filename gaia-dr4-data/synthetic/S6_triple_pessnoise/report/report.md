# Gaia DR4 day-one report: TIC 317801367

## A. Catalogue
- DR4 source_id 2991678303464551808; RUWE nan (DR3 1.758); AEN nan mas (DR3 0.133)
- astrometric_params nan, astrometry_origin nan; non_single_star 0
- NSS rows: nss_two_body_orbit=0, nss_acceleration_astro=0, nss_masses=0, nss_multiple_orbits=0, nss_non_linear_spectro=0, nss_resolved_pair=0, rvs_two_body_orbit=0, spurious_signal=0, vari_summary=0, vari_planetary_transit=0, vari_eclipsing_binary=0, vari_rad_vel_statistics=0, vari_classifier_result=0

## B. Epoch astrometry
- 1152 CCD obs in 128 transits; UWE(5p) 2.32; jitter(5p) 0.241 mas
- transit level (ML jitter per model): dBIC accel 1.1 (FAP 0.09523809523809523), jerk 136.9 (FAP 0.047619047619047616), Keplerian 149.6 (FAP 0.047619047619047616); Kep vs jerk 12.7; jitter 5p/kep 0.196/0.039 mas
- CCD level (diagnostic only, formal errors, no clip): dBIC accel 40.4, jerk 757.7; 5-sigma outlier fraction 0.0382
- scan-angle harmonics (3th, 5th): the Keplerian beats them by dBIC 161.2
- **verdict: {'best_model': 'jerk', 'companion_detected': True, 'stat': 136.86000518915253, 'level': 'transit'}**
- replay of the DR2/DR3 windows: UWE 1.27 (DR2) / 1.52 (DR3) / 2.32 (full); |dmu(DR3-DR2)| = 0.418 mas/yr vs 0.798 in the catalogues
  - DR3-window UWE: target 1.522 is above 100.0 % of 20 controls (median 1.234)
  - |dmu(DR3-DR2)|: target 0.418 is above 100.0 % of 20 controls (median 0.054)
- FAP calibration: UNCALIBRATED (20 controls; the 0.003 target needs >= 300)
- best Keplerian trial (rejected): P 2612 d, a0 3.584 mas, e 0.57
- b wobble (11.6 d, phase-locked) on Keplerian: dchi2 0.5, amp 13.3 +- 18.2 uas (star predicts 12.0)

## C. Epoch RVs
- 70/70 good epochs, median error 12.6 km/s; control jitter 1.20 km/s (20 stars)
- **K(b) = 11.65 +- 2.18 km/s** (star predicts 8.40, 1 MJ predicts 0.076); ln L(star)/L(K=0) = 13.2
- M_b quantiles (2.5/16/50/84/97.5 %): [102.4, 133.4, 166.3, 200.1, 233.9] MJ
- control K/sigma: {'n': 20, 'mean': -0.16442490403505325, 'sd': 0.6940110371469528}; residual periodogram best {'P': 11.632196901449028, 'dchi2': 30.119571338381114, 'dchi2_at_P_b': 27.48832571534723, 'dchi2_at_2P_b': 8.038376855903266}
- Student-t (nu = 4) fit: K 12.32 +- 2.95 km/s (1 epochs downweighted); selection: {'n_epochs_flagged': 0, 'n_used': 70, 'frac_rv_outlier_p_gt0p5': None}
- K at 200 trial periods away from the ephemeris: mean -0.10, sd 1.47, 99th pct 3.11, max 3.64 (sigma_K calibration)
- free-phase amplitude 11.87 km/s, phase offset -7.1 deg (amp_free/K 1.02)

## D. Epoch photometry
- G: 140 points, 2 in transit; oot sd 1.3 mmag; in-transit: dt -0.12 h -> +10.7 mmag (z +8.3); dt +1.65 h -> +6.0 mmag (z +4.7)
- BP: 140 points, 2 in transit; oot sd 3.0 mmag; in-transit: dt -0.12 h -> +9.5 mmag (z +3.2); dt +1.65 h -> +5.6 mmag (z +1.8)
- RP: 140 points, 2 in transit; oot sd 2.9 mmag; in-transit: dt -0.12 h -> +14.7 mmag (z +5.1); dt +1.65 h -> +11.0 mmag (z +3.8)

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
 "detection_branch": "jerk",
 "detection_branch_note": "companion detected through its acceleration, not a resolved orbit: mass and period unconstrained",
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
  "GP": 1.3836566621665518e-06,
  "BD": 0.0023171480180186905,
  "VLMS": 0.3785453646373137,
  "SEB": 6.034261822894477e-07
 },
 "rv_only": {
  "P_real": 0.7356673020028411,
  "GP": 9.610354642822497e-07,
  "BD": 0.0013373122115613986,
  "VLMS": 0.9986616572658948,
  "SEB": 6.948707942410446e-08,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.7346835245254562,
   "binary star (F + 0.11 Msun, no outer)": 0.26397813274043874,
   "giant planet + outer companion": 2.2826893478317944e-07,
   "giant planet, no outer": 7.327665294990704e-07,
   "brown dwarf + outer companion": 0.0009835030561696398,
   "brown dwarf, no outer": 0.00035380915539175883,
   "eclipses not on F (bound EB)": 6.948707942410446e-08
  }
 },
 "wobble_likelihoods": {
  "GP": 0.005557928214673568,
  "BD": 0.006459412546268104,
  "VLMS": 0.013038691290316482,
  "SEB": 0.005545373411402299
 },
 "all_with_wobble": {
  "P_real": 0.9821765072871719,
  "GP": 1.5107073542485567e-07,
  "BD": 0.0006627592575516865,
  "VLMS": 0.9993370627785464,
  "SEB": 2.689316650437136e-08,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.9815254185263987,
   "binary star (F + 0.11 Msun, no outer)": 0.017811644252147672,
   "giant planet + outer companion": 1.2999510306857467e-07,
   "giant planet, no outer": 2.1075632356280995e-08,
   "brown dwarf + outer companion": 0.0006509325421367173,
   "brown dwarf, no outer": 1.1826715414969231e-05,
   "eclipses not on F (bound EB)": 2.689316650437136e-08
  }
 },
 "all": {
  "P_real": 0.9821764680226928,
  "GP": 3.5416711522538887e-07,
  "BD": 0.001336914408496234,
  "VLMS": 0.9986626682338628,
  "SEB": 6.319052576053537e-08,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.9808630440259654,
   "binary star (F + 0.11 Msun, no outer)": 0.01779962420789744,
   "giant planet + outer companion": 3.047578375636161e-07,
   "giant planet, no outer": 4.940927766177277e-08,
   "brown dwarf + outer companion": 0.0013130576217923171,
   "brown dwarf, no outer": 2.3856786703916854e-05,
   "eclipses not on F (bound EB)": 6.319052576053537e-08
  }
 },
 "sensitivity_P_det_artefact": {
  "0.01": 0.9963837298390569,
  "0.05": 0.9821764680226928,
  "0.1": 0.9649771666357884,
  "0.2": 0.9323245203192779
 }
}
```