# Gaia DR4 day-one report: TIC 317801367

## A. Catalogue
- DR4 source_id 2991678303464551808; RUWE nan (DR3 1.758); AEN nan mas (DR3 0.133)
- astrometric_params nan, astrometry_origin nan; non_single_star 0
- NSS rows: nss_two_body_orbit=0, nss_acceleration_astro=0, nss_masses=0, nss_multiple_orbits=0, nss_non_linear_spectro=0, nss_resolved_pair=0, rvs_two_body_orbit=0, spurious_signal=0, vari_summary=0, vari_planetary_transit=0, vari_eclipsing_binary=0, vari_rad_vel_statistics=0, vari_classifier_result=0

## B. Epoch astrometry
- 1152 CCD obs in 128 transits; UWE(5p) 1.33; jitter(5p) 0.101 mas
- transit level (ML jitter per model): dBIC accel -9.2 (FAP 0.6666666666666666), jerk -17.4 (FAP 0.5714285714285714), Keplerian -29.4 (FAP 0.9523809523809523); Kep vs jerk -12.0; jitter 5p/kep 0.196/0.196 mas
- CCD level (diagnostic only, formal errors, no clip): dBIC accel -5.9, jerk 2.5; 5-sigma outlier fraction 0.0000
- scan-angle harmonics (3th, 5th): the Keplerian beats them by dBIC -10.8
- **verdict: {'best_model': '5p', 'companion_detected': False, 'stat': 0.0, 'level': 'transit'}**
- replay of the DR2/DR3 windows: UWE 0.71 (DR2) / 0.70 (DR3) / 0.67 (full); |dmu(DR3-DR2)| = 0.062 mas/yr vs 0.798 in the catalogues
- FAP calibration: UNCALIBRATED (20 controls; the 0.003 target needs >= 300)
- best Keplerian trial (rejected): P 270 d, a0 0.189 mas, e 0.95
- b wobble (11.6 d, phase-locked) on Keplerian: dchi2 14.7, amp 43.5 +- 11.0 uas (star predicts 12.0)

## C. Epoch RVs
- 71/71 good epochs, median error 12.6 km/s; control jitter 0.00 km/s (20 stars)
- **K(b) = 0.94 +- 2.19 km/s** (star predicts 8.40, 1 MJ predicts 0.076); ln L(star)/L(K=0) = -5.7
- M_b quantiles (2.5/16/50/84/97.5 %): [1.2, 8.0, 25.1, 49.6, 76.8] MJ
- control K/sigma: {'n': 20, 'mean': -0.049124729940547396, 'sd': 0.7856550509211306}; residual periodogram best {'P': 6.248827156769241, 'dchi2': 8.041656461402148, 'dchi2_at_P_b': 0.4060249179866773, 'dchi2_at_2P_b': 0.6529878027513831}
- Student-t (nu = 4) fit: K 1.09 +- 2.99 km/s (0 epochs downweighted); selection: {'n_epochs_flagged': 0, 'n_used': 71, 'frac_rv_outlier_p_gt0p5': None}
- K at 200 trial periods away from the ephemeris: mean 0.14, sd 0.75, 99th pct 1.70, max 2.12 (sigma_K calibration)
- free-phase amplitude 1.27 km/s, phase offset 45.9 deg (amp_free/K 1.36)

## D. Epoch photometry
- G: 140 points, 2 in transit; oot sd 1.4 mmag; in-transit: dt -0.12 h -> +11.2 mmag (z +7.8); dt +1.65 h -> +4.5 mmag (z +3.2)
- BP: 140 points, 2 in transit; oot sd 2.5 mmag; in-transit: dt -0.12 h -> +9.0 mmag (z +3.6); dt +1.65 h -> +1.3 mmag (z +0.5)
- RP: 140 points, 2 in transit; oot sd 3.0 mmag; in-transit: dt -0.12 h -> +14.6 mmag (z +4.9); dt +1.65 h -> +8.1 mmag (z +2.7)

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
  "GP": 0.9472395911636065,
  "BD": 0.6902510899629928,
  "VLMS": 0.0082667532211564,
  "SEB": 0.9132376128166262
 },
 "rv_only": {
  "P_real": 0.452257021466228,
  "GP": 0.5560211526929248,
  "BD": 0.33667163687984497,
  "VLMS": 0.018431293411371084,
  "SEB": 0.08887591701585908,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.013559314615223654,
   "binary star (F + 0.11 Msun, no outer)": 0.004871978796147428,
   "giant planet + outer companion": 0.13206833770377202,
   "giant planet, no outer": 0.4239528149891528,
   "brown dwarf + outer companion": 0.24759931221323517,
   "brown dwarf, no outer": 0.08907232466660979,
   "eclipses not on F (bound EB)": 0.08887591701585908
  }
 },
 "wobble_likelihoods": {
  "GP": 0.619270434873372,
  "BD": 0.5798824913118173,
  "VLMS": 0.38101316909466953,
  "SEB": 0.6198807174302661
 },
 "all_with_wobble": {
  "P_real": 0.008334713152330659,
  "GP": 0.780770882335481,
  "BD": 0.15758398913466637,
  "VLMS": 0.005663561711531842,
  "SEB": 0.05598156681832085,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.00016119741872848515,
   "binary star (F + 0.11 Msun, no outer)": 0.005502364292803357,
   "giant planet + outer companion": 0.002551875114879034,
   "giant planet, no outer": 0.7782190072206019,
   "brown dwarf + outer companion": 0.00447991515313218,
   "brown dwarf, no outer": 0.1531040739815342,
   "eclipses not on F (bound EB)": 0.05598156681832085
  }
 },
 "all": {
  "P_real": 0.008616415185304246,
  "GP": 0.7698466116227327,
  "BD": 0.1659331029529696,
  "VLMS": 0.009076336545969866,
  "SEB": 0.05514394887832778,
  "outcomes": {
   "triple star (F + 0.11 Msun at 11.6 d + outer)": 0.00025833249415157025,
   "binary star (F + 0.11 Msun, no outer)": 0.008818004051818295,
   "giant planet + outer companion": 0.002516170178628497,
   "giant planet, no outer": 0.7673304414441042,
   "brown dwarf + outer companion": 0.004717269986673537,
   "brown dwarf, no outer": 0.16121583296629605,
   "eclipses not on F (bound EB)": 0.05514394887832778
  }
 },
 "sensitivity_P_det_artefact": {
  "0.01": 0.008271156701865935,
  "0.05": 0.008616415185304246,
  "0.1": 0.00909075326757112,
  "0.2": 0.010215489114636418
 }
}
```