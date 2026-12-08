# Gaia DR4 day-one report: TIC 317801367

## A. Catalogue
- DR4 source_id 2991678303464551808; RUWE nan (DR3 1.758); AEN nan mas (DR3 0.133)
- astrometric_params nan, astrometry_origin nan; non_single_star 0
- NSS rows: nss_two_body_orbit=0, nss_acceleration_astro=0, nss_masses=0, nss_multiple_orbits=0, nss_non_linear_spectro=0, nss_resolved_pair=0, rvs_two_body_orbit=0, spurious_signal=0, vari_summary=0, vari_planetary_transit=0, vari_eclipsing_binary=0, vari_rad_vel_statistics=0, vari_classifier_result=0

## B. Epoch astrometry
- 1152 CCD obs in 128 transits; UWE(5p) 2.23; jitter(5p) 0.229 mas
- transit level (ML jitter per model): dBIC accel 1.2 (FAP 0.047619047619047616), jerk 277.2 (FAP 0.047619047619047616), Keplerian 437.1 (FAP 0.047619047619047616); Kep vs jerk 159.9; jitter 5p/kep 0.196/0.000 mas
- CCD level (diagnostic only, formal errors, no clip): dBIC accel 45.5, jerk 833.8; 5-sigma outlier fraction 0.0434
- scan-angle harmonics (3th, 5th): the Keplerian beats them by dBIC 447.1
- **verdict: {'best_model': 'kep', 'companion_detected': True, 'stat': 437.1155466233609, 'level': 'transit'}**
- replay of the DR2/DR3 windows: UWE 0.98 (DR2) / 0.64 (DR3) / 1.13 (full); |dmu(DR3-DR2)| = 0.336 mas/yr vs 0.798 in the catalogues
- FAP calibration: UNCALIBRATED (20 controls; the 0.003 target needs >= 300)
- Keplerian: P 1991 +- 164 d, e 0.45 +- 0.04, a0 0.837 +- 0.226 mas, i 97.4, plx 1.3756
- posterior (2.5/16/50/84/97.5 %): P [5.23, 5.38, 5.61, 6.06, 7.03] yr; e [0.35, 0.39, 0.43, 0.47, 0.51]; a0 [0.768, 0.811, 0.894, 1.071, 1.739] mas; i [94.7, 96.0, 97.0, 97.8, 98.6] deg; jitter [0.001, 0.002, 0.005, 0.013, 0.021] mas
- evidence: lnZ(orbit) - lnZ(no orbit) = 191.1 +- 0.3 (nested sampling, paper prior)
- companion mass (Msun, 2.5/16/50/84/97.5 %): [0.25, 0.26, 0.28, 0.33, 0.54]; P(Mc < 0.6) 0.9865, P(Mc > 0.8) 0.00325
- b wobble (11.6 d, phase-locked) on Keplerian: dchi2 0.0, amp 2.1 +- 17.0 uas (star predicts 12.0)

## C. Epoch RVs
- 70/70 good epochs, median error 12.6 km/s; control jitter 0.00 km/s (20 stars)
- **K(b) = 5.13 +- 2.18 km/s** (star predicts 8.40, 1 MJ predicts 0.076); ln L(star)/L(K=0) = 1.6
- M_b quantiles (2.5/16/50/84/97.5 %): [15.2, 40.7, 70.4, 101.3, 132.3] MJ
- control K/sigma: {'n': 20, 'mean': 0.18478388696603038, 'sd': 1.1785052342254962}; residual periodogram best {'P': 2.0917847752222145, 'dchi2': 12.5962482410933, 'dchi2_at_P_b': 7.934091897169694, 'dchi2_at_2P_b': 1.39231812574981}
- Student-t (nu = 4) fit: K 5.12 +- 2.95 km/s (1 epochs downweighted); selection: {'n_epochs_flagged': 0, 'n_used': 70, 'frac_rv_outlier_p_gt0p5': None}
- K at 200 trial periods away from the ephemeris: mean -0.10, sd 0.94, 99th pct 1.70, max 2.07 (sigma_K calibration)
- free-phase amplitude 6.13 km/s, phase offset 38.9 deg (amp_free/K 1.20)

## D. Epoch photometry
- G: 140 points, 2 in transit; oot sd 1.5 mmag; in-transit: dt -0.12 h -> +12.6 mmag (z +8.3); dt +1.65 h -> +5.5 mmag (z +3.6)
- BP: 140 points, 2 in transit; oot sd 3.0 mmag; in-transit: dt -0.12 h -> +10.5 mmag (z +3.5); dt +1.65 h -> +6.1 mmag (z +2.0)
- RP: 140 points, 2 in transit; oot sd 3.3 mmag; in-transit: dt -0.12 h -> +12.3 mmag (z +3.8); dt +1.65 h -> +3.0 mmag (z +0.9)

## F. Light-travel time in the TESS transit times
- over 400 orbit-posterior samples: predicted LTTE half-range [2.601149737058041, 3.2058856496247747, 3.9813047752879758] min; fitted scale s [-0.37569947689442695, 0.013297241945605848, 0.335101353352319] +- [0.49141253327188056, 0.6844683956264678, 0.8672640673029719] (on F: |s| = 1; on outer companion: |s| = M_F/M_c [3.9645980779045074, 4.614569143052906, 4.999790305769738]; none: 0); marginal lnL onF -8.9, on companion -48.4, zero -8.1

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
  "GP": 0.08503102668683235,
  "BD": 0.5318423121655312,
  "VLMS": 0.36499331485725905,
  "SEB": 0.06332268818696868
 },
 "rv_only": {
  "P_real": 0.7132063187618352,
  "GP": 0.044199255214780866,
  "BD": 0.22971447993276833,
  "VLMS": 0.7206291172027853,
  "SEB": 0.0054571476496654715,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.5301438538770772,
   "binary star (F + 0.11 Msun, no outer)": 0.19048526332570812,
   "giant planet + outer companion": 0.010498381465686213,
   "giant planet, no outer": 0.033700873749094654,
   "brown dwarf + outer companion": 0.1689395274395312,
   "brown dwarf, no outer": 0.06077495249323714,
   "eclipses not on F (bound EB)": 0.0054571476496654715
  }
 },
 "wobble_likelihoods": {
  "GP": 0.9900272765047787,
  "BD": 0.9557192406362229,
  "VLMS": 0.7576473516723058,
  "SEB": 0.9905380444434662
 },
 "all_with_wobble": {
  "P_real": 0.9796314127797588,
  "GP": 0.02050363607804058,
  "BD": 0.27905476858669936,
  "VLMS": 0.6941915275288894,
  "SEB": 0.006250067806370574,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.6818186325450679,
   "binary star (F + 0.11 Msun, no outer)": 0.012372894983821468,
   "giant planet + outer companion": 0.017643207188669695,
   "giant planet, no outer": 0.002860428889370883,
   "brown dwarf + outer companion": 0.27407513036111397,
   "brown dwarf, no outer": 0.004979638225585418,
   "eclipses not on F (bound EB)": 0.006250067806370574
  }
 },
 "all": {
  "P_real": 0.980095215718409,
  "GP": 0.016765973940738574,
  "BD": 0.23637643640794795,
  "VLMS": 0.7417494985931226,
  "SEB": 0.005108091058190924,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.728528956010207,
   "binary star (F + 0.11 Msun, no outer)": 0.013220542582915638,
   "giant planet + outer companion": 0.014426980211236569,
   "giant planet, no outer": 0.002338993729502006,
   "brown dwarf + outer companion": 0.23215837862550595,
   "brown dwarf, no outer": 0.004218057782441998,
   "eclipses not on F (bound EB)": 0.005108091058190924
  }
 },
 "sensitivity_P_det_artefact": {
  "0.01": 0.995954625295009,
  "0.05": 0.980095215718409,
  "0.1": 0.9609673675653718,
  "0.2": 0.9248673598572775
 }
}
```