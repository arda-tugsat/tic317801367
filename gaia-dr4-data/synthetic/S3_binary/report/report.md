# Gaia DR4 day-one report: TIC 317801367

## A. Catalogue
- DR4 source_id 2991678303464551808; RUWE nan (DR3 1.758); AEN nan mas (DR3 0.133)
- astrometric_params nan, astrometry_origin nan; non_single_star 0
- NSS rows: nss_two_body_orbit=0, nss_acceleration_astro=0, nss_masses=0, nss_multiple_orbits=0, nss_non_linear_spectro=0, nss_resolved_pair=0, rvs_two_body_orbit=0, spurious_signal=0, vari_summary=0, vari_planetary_transit=0, vari_eclipsing_binary=0, vari_rad_vel_statistics=0, vari_classifier_result=0

## B. Epoch astrometry
- 1188 CCD obs in 132 transits; UWE(5p) 1.04; jitter(5p) 0.033 mas
- transit level (ML jitter per model): dBIC accel -7.5 (FAP 0.3333333333333333), jerk -16.7 (FAP 0.7619047619047619), Keplerian -9.1 (FAP 0.3333333333333333); Kep vs jerk 7.6; jitter 5p/kep 0.008/0.008 mas
- CCD level (diagnostic only, formal errors, no clip): dBIC accel -11.9, jerk -25.6; 5-sigma outlier fraction 0.0000
- scan-angle harmonics (3th, 5th): the Keplerian beats them by dBIC -0.1
- **verdict: {'best_model': '5p', 'companion_detected': False, 'stat': 0.0, 'level': 'transit'}**
- replay of the DR2/DR3 windows: UWE 1.06 (DR2) / 1.03 (DR3) / 1.04 (full); |dmu(DR3-DR2)| = 0.023 mas/yr vs 0.798 in the catalogues
- FAP calibration: UNCALIBRATED (20 controls; the 0.003 target needs >= 300)
- best Keplerian trial (rejected): P 143 d, a0 0.092 mas, e 0.95
- b wobble (11.6 d, phase-locked) on Keplerian: dchi2 2.5, amp 13.0 +- 8.6 uas (star predicts 12.0)

## C. Epoch RVs
- 76/76 good epochs, median error 12.6 km/s; control jitter 0.00 km/s (20 stars)
- **K(b) = 6.68 +- 2.18 km/s** (star predicts 8.40, 1 MJ predicts 0.076); ln L(star)/L(K=0) = 4.4
- M_b quantiles (2.5/16/50/84/97.5 %): [32.8, 61.5, 92.3, 124.0, 155.7] MJ
- control K/sigma: {'n': 20, 'mean': -0.21932335195504588, 'sd': 0.8947507052354764}; residual periodogram best {'P': 3.465332500896487, 'dchi2': 24.681320802226395, 'dchi2_at_P_b': 13.087794866761286, 'dchi2_at_2P_b': 1.0867980280511915}
- Student-t (nu = 4) fit: K 6.17 +- 2.99 km/s (2 epochs downweighted); selection: {'n_epochs_flagged': 0, 'n_used': 76, 'frac_rv_outlier_p_gt0p5': None}
- K at 200 trial periods away from the ephemeris: mean -0.05, sd 1.55, 99th pct 3.10, max 3.30 (sigma_K calibration)
- free-phase amplitude 8.34 km/s, phase offset -33.4 deg (amp_free/K 1.25)

## D. Epoch photometry
- G: 140 points, 2 in transit; oot sd 1.3 mmag; in-transit: dt -0.12 h -> +12.6 mmag (z +9.5); dt +1.65 h -> +7.3 mmag (z +5.5)
- BP: 140 points, 2 in transit; oot sd 2.1 mmag; in-transit: dt -0.12 h -> +15.8 mmag (z +7.4); dt +1.65 h -> +7.9 mmag (z +3.7)
- RP: 140 points, 2 in transit; oot sd 3.5 mmag; in-transit: dt -0.12 h -> +9.8 mmag (z +2.8); dt +1.65 h -> +3.0 mmag (z +0.9)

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
  "GP": 0.013698141959230595,
  "BD": 0.2635401493149105,
  "VLMS": 0.6900469991952946,
  "SEB": 0.009121826638002026
 },
 "rv_only": {
  "P_real": 0.7332222777792098,
  "GP": 0.0047976090023624015,
  "BD": 0.07669692162990689,
  "VLMS": 0.917975789050704,
  "SEB": 0.0005296803170267826,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.67532550511173,
   "binary star (F + 0.11 Msun, no outer)": 0.242650283938974,
   "giant planet + outer companion": 0.0011395470169182232,
   "giant planet, no outer": 0.003658061985444178,
   "brown dwarf + outer companion": 0.05640541989349326,
   "brown dwarf, no outer": 0.020291501736413635,
   "eclipses not on F (bound EB)": 0.0005296803170267826
  }
 },
 "wobble_likelihoods": {
  "GP": 0.012254720945780177,
  "BD": 0.022248333923075132,
  "VLMS": 0.09436294608905896,
  "SEB": 0.012123911662767675
 },
 "all_with_wobble": {
  "P_real": 0.028413759454624096,
  "GP": 0.0018677675255726258,
  "BD": 0.019296724016796593,
  "VLMS": 0.9787440861834387,
  "SEB": 9.14222741921652e-05,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.027857208647924746,
   "binary star (F + 0.11 Msun, no outer)": 0.9508868775355139,
   "giant planet + outer companion": 6.104619904152613e-06,
   "giant planet, no outer": 0.0018616629056684732,
   "brown dwarf + outer companion": 0.0005485816598714303,
   "brown dwarf, no outer": 0.018748142356925162,
   "eclipses not on F (bound EB)": 9.14222741921652e-05
  }
 },
 "all": {
  "P_real": 0.028117471352348634,
  "GP": 0.013370173711817932,
  "BD": 0.07608582383785266,
  "VLMS": 0.909882506921389,
  "SEB": 0.0006614955289405005,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.025897256696839344,
   "binary star (F + 0.11 Msun, no outer)": 0.8839852502245495,
   "giant planet + outer companion": 4.369913677459324e-05,
   "giant planet, no outer": 0.013326474575043339,
   "brown dwarf + outer companion": 0.002163024537083238,
   "brown dwarf, no outer": 0.07392279930076942,
   "eclipses not on F (bound EB)": 0.0006614955289405005
  }
 },
 "sensitivity_P_det_artefact": {
  "0.01": 0.027012099254352773,
  "0.05": 0.028117471352348634,
  "0.1": 0.02963326351426029,
  "0.2": 0.03321439010673055
 }
}
```