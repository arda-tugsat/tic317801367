"""Numbers and tables of manuscript v4 (TIC 317801367 after Gaia DR4).

Every number printed in paper/tic317801367_v4.tex is a macro written here, read from a result file of the analysis
(results/*.json, the frozen pre-registered report, the Gaia DR4 tables on disk) or recomputed below from such values
with the formula stated next to it. Measured and derived numbers are not typed into the manuscript by hand; what is typed
there are settings of the analysis (thresholds, ranges, sample cuts) and rounded values in the prose.

Revised 2026-12-04 after three referee reports on the first v4 text: the numbers of the "second root" (H1), of Table 7, of the
velocity robustness paragraph, of the duration section and of the fourth-star estimate now come from the night3_* result files.

Output: paper/v4/numbers.tex, paper/v4/tab_ttimes.tex, paper/v4/tab_pred.tex, paper/v4/numbers_listing.txt
Run:    env -u PYTHONPATH <venv312>/python.exe -I -W ignore paper/make_tables_v4.py
"""
import csv, hashlib, json, os, re, sys, warnings

import numpy as np

warnings.filterwarnings("ignore")
PROJ = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
LIVE = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live"
OUT = f"{PROJ}/paper/v4"
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, f"{PROJ}/src/dr4")
import night2_system as S                      # mass_from_K, bhac15, constants (the analysis' own functions)
import night3_alternatives as A3               # flux(m, band): BHAC15 3-Gyr fluxes used for the light shares

TODAY = "2026-12-04"                           # date of this build; the table of coming transits starts here
RJ = 0.10276                                   # Rsun; IAU nominal equatorial radius of Jupiter (71,492 km)
MJ = S.MJ
R = lambda f: json.load(open(f"{PROJ}/results/{f}"))
rep = json.load(open(f"{LIVE}/report_run2_controls/report.json"))
sysj, syn, chk, spec, rv, rvn, rvc = (R("dr4_night2_system.json"), R("dr4_night2_synthesis.json"), R("dr4_night2_advisor_checks.json"),
                                      R("dr4_night2_rvs_spectra.json"), R("dr4_night2_rv.json"), R("dr4_night2_rv_nulls.json"), R("dr4_night2_rv_controls.json"))
mi, pt, cys, uni, dp, gt = (R("dr4_night2_mutual_inclination.json"), R("dr4_night2_precession_theory.json"), R("dr4_night2_cycle_summary.json"),
                            R("dr4_night2_tdv_uniform.json"), R("dr4_night2_drift_probability.json"), R("dr4_night2_gaia_transit.json"))
acc, img, wid, rot, f4, pl = (R("dr4_night2_accel.json"), R("dr4_night2_gaia_image.json"), R("dr4_night2_gaia_width.json"), R("dr4_night2_gaia_rotation.json"),
                              R("dr4_night2_fourth_prior.json"), R("dr4_night2_planets.json"))
ecc, mim, alt, tdv, ofp = R("dr4_night2_ecc_mimic.json"), R("dr4_night2_mimics.json"), R("dr4_night3_alternatives.json"), R("dr4_night2_tdv.json"), R("dr4_night2_rv_outer_freephase.json")
rva, f4b, cmdcal, dur, cy3, gat = (R("dr4_night3_rv_adopted.json"), R("dr4_night3_fourth.json"), R("dr4_night3_cmd_calibration.json"), R("dr4_night3_duration.json"),
                                   R("dr4_night3_cycle_summary.json"), R("dr4_night3_control_gates.json"))
alt_v2 = R("dr4_night3_alternatives_v2_separate_K_R_factors.json")
fit = json.load(open(f"{PROJ}/paper/data/fitF_317801367.json"))
host = json.load(open(f"{PROJ}/paper/data/host_317801367.json"))
ex = R("extra_317801367.json"); EPH = ex["ephemeris"]

from astropy.table import Table


def gaia_rows(name):
    t = Table.read(f"{LIVE}/tab_{name}.ecsv")
    out = []
    for r in t:
        o = {}
        for c in t.colnames:
            v = r[c]
            try:
                if np.ma.is_masked(v):
                    continue
            except Exception:
                pass
            if isinstance(v, (float, np.floating)):
                o[c] = float(v)
            elif isinstance(v, (int, np.integer)):
                o[c] = int(v)
            elif isinstance(v, (str, bytes, np.str_)):
                o[c] = str(v)
        out.append(o)
    return out


GS = gaia_rows("gaia_source")[0]; ASA = gaia_rows("all_source_astrometry")[0]; ASR = gaia_rows("all_source_rvs")[0]
APX = gaia_rows("ap_xp")[0]; APR = gaia_rows("ap_rvs")[0]; FLG = gaia_rows("all_source_flags")[0]
NSS = {r["solution_type"]: r for r in gaia_rows("nss_two_body_orbit")}
NSM = {r["combination_method"]: r for r in gaia_rows("nss_masses")}
RTB = gaia_rows("rvs_two_body_orbit")[0]; SPU = gaia_rows("spurious_signal")[0]; ROTT = gaia_rows("vari_rotation_modulation")[0]
NB3 = gaia_rows("dr3_neighbourhood")[0]

MAC = {}


def M(name, val):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    assert name not in MAC, f"duplicate macro {name}"
    MAC[name] = str(val)

_WORDS = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
def MW(name, n):
    """the count n as a word, in lower case (name + 'w') and capitalised (name + 'W')"""
    assert 0 <= int(n) < len(_WORDS), (name, n); M(name + "w", _WORDS[int(n)]); M(name + "W", _WORDS[int(n)].capitalize())


def f(x, n=2):
    return f"{x:.{n}f}"


def sg(x, n=2):
    """signed, with a proper minus sign for text and math"""
    return (r"\ensuremath{-}" if x < 0 else r"\ensuremath{+}") + f"{abs(x):.{n}f}"


def pc(x, n=1):
    return f"{100 * x:.{n}f}\\%"


def sci(x, n=0):
    e = int(np.floor(np.log10(abs(x)))); m = x / 10 ** e
    if round(m, n) >= 10:
        m /= 10; e += 1
    return rf"\ensuremath{{{m:.{n}f}\times10^{{{e}}}}}" if n else rf"\ensuremath{{{m:.0f}\times10^{{{e}}}}}"


def sci0(x, floor=1e-6):
    """sci(), with a floor for values that the result file stores as zero after rounding"""
    return sci(x, 0) if x >= floor else rf"\ensuremath{{<10^{{{int(np.log10(floor))}}}}}"


def th(n):
    """integer with a thin-space thousands separator"""
    s = f"{int(round(n)):,}"
    return s.replace(",", r"\,")


def pm3(q, n):
    """median with asymmetric errors from a [16, 50, 84] triple (math mode)"""
    return f"{q[1]:.{n}f}^{{+{q[2] - q[1]:.{n}f}}}_{{-{q[1] - q[0]:.{n}f}}}"


# ------------------------------------------------------------------------------------------- 0. carried from v3.2
v3 = dict(re.findall(r"\\newcommand\{\\(n[A-Za-z]+)\}\{(.*)\}\s*$", open(f"{PROJ}/paper/v3/numbers.tex", encoding="utf-8").read(), flags=re.M))
CARRY = ["Pval", "Perr", "Tzero", "Tzeroerr", "inflation", "rmsoc", "chisqeph", "Pfourteen", "Pfourteenerr", "blindres", "blindzmax", "ttvdchi", "ttvper",
         "ttvamp", "ttvfap", "ttvul", "ttvulmax", "nctl", "injbig", "injmid", "injsmall", "injocc", "recnom", "occvlms", "ntric", "Mvlms",
         # used by the TESS sections carried from v3.2 (search, localisation, transit fit, ephemeris, secondary eclipse, other signals)
         "cloneTr", "injshort", "injshortlo", "ninjphase", "occbase", "reclong", "recnomhi", "recnomlo", "recshort", "nclean", "cleanmax",
         # the bound pairs that matched the light curve in the first analysis (used by night3_alternatives.py for H2 and H3)
         "Monelcs", "Monelcslo", "Monelcshi", "Mtwolc"]
for k in CARRY:
    assert "n" + k in v3, f"v3 macro n{k} missing"
    if k == "injshortlo":       # second reader referee: v3.2 printed the one-sided 95 % Clopper-Pearson bound for 133 of 134 rounded UP (0.9651 -> 0.97); a lower bound is rounded down
        from scipy.stats import beta as _beta
        _x, _n = (int(z_) for z_ in v3["ninjshort"].split("/")); _lb = float(_beta.ppf(0.05, _x, _n - _x + 1)); assert abs(_lb - 0.9651) < 2e-4 and v3["ninjshortlo"] == "0.97", _lb
        assert f(_lb, 3) == "0.965", _lb       # typed in Appendix D
        M("ninjshortlo", f(np.floor(_lb * 100) / 100, 2)); M("ninjshortloOld", v3["ninjshortlo"]); continue
    M("n" + k, v3["n" + k])
_a3 = open(f"{PROJ}/src/dr4/night3_alternatives.py", encoding="utf-8").read()
assert f"rng.normal({v3['nMonelcs']}, 0.11, n)" in _a3 and "rng.normal(0.20, 0.025, n)" in _a3 and v3["nMtwolc"] == "0.20", "night3_alternatives.py no longer uses the v3 pair masses that the text quotes"
# the v3.2 forecast (what the paper said before DR4), kept under new names so that old and new cannot be confused
for new, old in (("nOldPreal", "Preal"), ("nOldPrealLo", "Prealaltlo"), ("nOldPrealHi", "Prealalthi"), ("nOldMc", "Mc"), ("nOldMcUp", "Mcup"), ("nOldMcLo", "Mclo"),
                 ("nOldPc", "Pc"), ("nOldPcUp", "Pcup"), ("nOldPcLo", "Pclo"), ("nOldPcLowNF", "Pclow"), ("nOldPcHighNF", "Pchigh"), ("nOldAc", "ac"), ("nOldPonF", "PonF"),
                 ("nOldPGP", "PGP"), ("nOldPBD", "PBD"), ("nOldPVLMS", "PVLMS"), ("nOldPSEB", "PSEB"), ("nOldFPP", "FPP"), ("nOldPGPlo", "PGPaltlo"), ("nOldPGPhi", "PGPalthi")):
    assert "n" + old in v3, old
    M(new, v3["n" + old])
for new, old, nd in (("nOldPrealPct", "Preal", 0), ("nOldPrealLoPct", "Prealaltlo", 0), ("nOldPGPloPct", "PGPaltlo", 0), ("nOldPGPhiPct", "PGPalthi", 0)):
    M(new, pc(float(v3["n" + old]), nd))
M("nOldMcLoAbs", f(float(v3["nMc"]) - float(v3["nMclo"]), 2)); M("nOldMcHiAbs", f(float(v3["nMc"]) + float(v3["nMcup"]), 2))
M("nOldPcLoAbs", f(float(v3["nPc"]) - float(v3["nPclo"]), 1)); M("nOldPcHiAbs", f(float(v3["nPc"]) + float(v3["nPcup"]), 1))

# ------------------------------------------------------------------------------------------- 1. TESS transit (v3.2 fit, unchanged)
M("nKrr", pm3(fit["k"], 4)); M("nKrrMed", f(fit["k"][1], 4)); M("nBimp", pm3(fit["b"], 3)); M("nRhoTr", pm3(fit["rho_star_fit"], 2))
M("nDepth", r"11\,530^{+620}_{-650}"); assert abs(fit["depth_ppm"][1] - 11527) < 1 and round(fit["depth_ppm"][2] - fit["depth_ppm"][1], -1) == 620 and round(fit["depth_ppm"][1] - fit["depth_ppm"][0], -1) == 650
M("nDepthPct", f(fit["depth_ppm"][1] / 1e4, 2)); M("nTdur", pm3(fit["T14_h"], 2)); M("nTdurMed", f(fit["T14_h"][1], 2)); M("nAR", pm3(fit["aR"], 1)); M("nInc", pm3(fit["inc_deg"], 2))
M("nIncMed", f(fit["inc_deg"][1], 2)); M("nIncAlt", f(180 - fit["inc_deg"][1], 2))
M("nNtransits", EPH["n_transits"]); M("nSpanYr", f(EPH["span_days"] / 365.25, 1))

# ------------------------------------------------------------------------------------------- 2. host star and distance (Gaia DR4)
kep = rep["B"]["kep"]; hc, hr = sysj["host"]["corr"], sysj["host"]["raw"]
M("nGmag", f(GS["phot_g_mean_mag"], 2)); M("nBPRP", f(GS["bp_rp"], 2)); M("nGrvs", f(ASR["grvs_mag"], 2))
M("nPlxCat", f(GS["parallax"], 4)); M("nPlxCatErr", f(GS["parallax_error"], 4)); M("nPlxOrb", f(kep["plx"], 4)); M("nPlxOrbErr", f(kep["plx_err"], 4))
M("nPlxBias", sg(GS["tentative_parallax_bias"], 4)); M("nPlxCorr", f(kep["plx"] - GS["tentative_parallax_bias"], 4)); M("nPlxSingle", f(ASA["parallax"], 4)); M("nPlxSingleErr", f(ASA["parallax_error"], 4))
M("nPlxDRthree", f(host["gaia"]["parallax"], 4)); M("nPlxDRthreeErr", f(host["gaia"]["parallax_error"], 4))
assert abs(hc["parallax_mas"][2] - (kep["plx"] - GS["tentative_parallax_bias"])) < 2e-4
M("nDist", f(hc["distance_pc"][2], 0)); M("nDistErr", f((hc["distance_pc"][3] - hc["distance_pc"][1]) / 2, 0)); M("nDistRaw", f(hr["distance_pc"][2], 0)); M("nDistRawErr", f((hr["distance_pc"][3] - hr["distance_pc"][1]) / 2, 0))
M("nDistLy", th(round(hc["distance_pc"][2] * 3.2616, -1)))
M("nRstar", f(hc["R_star"][2], 2)); M("nRstarErr", f((hc["R_star"][3] - hc["R_star"][1]) / 2, 2)); M("nRstarRaw", f(hr["R_star"][2], 2))
M("nMstar", f(hc["M_star"][2], 2)); M("nMstarErr", f((hc["M_star"][3] - hc["M_star"][1]) / 2, 2))
M("nRhoStar", f(hc["rho_star_gcc"][2], 2)); M("nRhoStarLo", f(hc["rho_star_gcc"][1], 2)); M("nRhoStarHi", f(hc["rho_star_gcc"][3], 2)); M("nRhoStarRaw", f(hr["rho_star_gcc"][2], 2))
M("nLstar", f(hc["L_star"][2], 1)); M("nLstarErr", f((hc["L_star"][3] - hc["L_star"][1]) / 2, 1)); M("nLoggStar", f(hc["logg"][2], 2))
# the radius and the luminosity are GSP-Phot's and belong to its temperature; the same luminosity at the adopted (spectroscopic) temperature needs a larger radius
_Tad = round(APR["teff_gspspec_calib"], -2); M("nRshiftTeff", pc((APX["teff_gspphot"] / _Tad) ** 2 - 1, 0)); M("nLstarAtTad", f(hc["R_star"][2] ** 2 * (_Tad / 5772.0) ** 4, 1))
assert (APX["teff_gspphot"] / _Tad) ** 2 - 1 < (hc["R_star"][3] - hc["R_star"][1]) / 2 / hc["R_star"][2], "the temperature choice moves the radius by more than its adopted error"
# ... and with the extinction of the neighbouring stars as well: R ~ sqrt(L) / T^2, L ~ 10^(0.4 A_G) (the change of the bolometric correction between the two temperatures is neglected)
_ext = R("dr4_night3_extinction.json"); _AGnb = _ext["at_the_star/corr"]["A_G_median"]
_rs = 10 ** (-0.2 * (APX["ag_gspphot"] - _AGnb)) * (APX["teff_gspphot"] / _Tad) ** 2 - 1; assert -0.05 < _rs < 0, _rs; M("nRshiftExt", pc(abs(_rs), 0))
# the extinction that makes the observed colour that of a single star with the GSP-Spec temperature (BHAC15, 1 Gyr: the main sequence up to 1.4 Msun)
_i1 = S.bhac15("BHAC15_iso.GAIA", 1.0); _i1 = _i1[np.argsort(_i1[:, 1])]; _col = lambda T_: float(np.interp(T_, _i1[:, 1], _i1[:, -2] - _i1[:, -1]))
_e2a = APX["ebpminrp_gspphot"] / APX["ag_gspphot"]; _agT = lambda T_: (GS["bp_rp"] - _col(T_)) / _e2a
M("nColAtTspec", f(_col(APR["teff_gspspec_calib"]), 2)); M("nExtFromTeff", f(_agT(APR["teff_gspspec_calib"]), 2)); M("nExtFromTeffLo", f(max(_agT(APR["teff_gspspec_lower_calib"]), 0.0), 2)); M("nExtFromTeffHi", f(_agT(APR["teff_gspspec_upper_calib"]), 2))
assert abs(_agT(APR["teff_gspspec_calib"]) - _AGnb) < 0.08, "the text says: the spectroscopic temperature agrees with the extinction of the neighbours"
M("nTeffPhot", f(APX["teff_gspphot"], 0)); M("nTeffSpec", f(APR["teff_gspspec_calib"], 0)); M("nTeffSpecLo", f(APR["teff_gspspec_lower_calib"], 0)); M("nTeffSpecHi", f(APR["teff_gspspec_upper_calib"], 0))
M("nTeffAnn", f(APR["teff_gspspec_ann"], 0)); M("nTeffFlame", f(APX["teff_flame_model"], 0)); M("nTeffFlameLo", f(APX["teff_flame_model_lower"], 0)); M("nTeffFlameHi", f(APX["teff_flame_model_upper"], 0))
M("nTeffFlameSpec", f(APR["teff_flame_model_spec"], 0)); M("nTeffAdopt", th(round(APR["teff_gspspec_calib"], -2)))
M("nLoggPhot", f(APX["logg_gspphot"], 2)); M("nLoggSpec", f(APR["logg_gspspec_calib"], 2))
M("nMHphot", sg(APX["mh_gspphot"], 2)); M("nMHspec", sg(APR["mh_gspspec_calib"], 2)); M("nMHspecLo", sg(APR["mh_gspspec_lower_calib"], 2)); M("nMHspecHi", sg(APR["mh_gspspec_upper_calib"], 2)); M("nMHann", sg(APR["mh_gspspec_ann"], 2))
M("nAG", f(APX["ag_gspphot"], 2)); M("nEBPRP", f(APX["ebpminrp_gspphot"], 2)); M("nDistPhot", f(APX["distance_gspphot"], 0)); M("nRphot", f(APX["radius_gspphot"], 2)); M("nMphot", f(APX["mass_gspphot"], 2))
M("nRflame", f(APX["radius_flame"], 2)); M("nRflameLo", f(APX["radius_flame_lower"], 2)); M("nRflameHi", f(APX["radius_flame_upper"], 2))
M("nMflame", f(APX["mass_flame"], 2)); M("nMflameLo", f(APX["mass_flame_lower"], 2)); M("nMflameHi", f(APX["mass_flame_upper"], 2))
M("nMflameSpec", f(APR["mass_flame_spec"], 2)); M("nAgeFlameSpec", f(APR["age_flame_spec"], 1))
M("nAgeFlame", f(APX["age_flame"], 1)); M("nAgeFlameLo", f(APX["age_flame_lower"], 1)); M("nAgeFlameHi", f(APX["age_flame_upper"], 1)); M("nAgePhot", f(APX["age_gspphot"], 1))
M("nLflame", f(APX["lum_flame"], 1)); M("nLflameLo", f(APX["lum_flame_lower"], 1)); M("nLflameHi", f(APX["lum_flame_upper"], 1))
M("nRVcat", f(GS["radial_velocity"], 1)); M("nRVcatErr", f(GS["radial_velocity_error"], 1)); M("nRVdrthree", f(host["gaia"]["radial_velocity"], 1)); M("nRVdrthreeErr", f(host["gaia"]["radial_velocity_error"], 1))
M("nRuwe", f(ASA["ruwe"], 2)); M("nAen", f(ASA["astrometric_excess_noise"], 2)); M("nRuweDRthree", f(host["gaia"]["ruwe"], 2))
M("nPmra", sg(GS["pmra"], 3)); M("nPmdec", sg(GS["pmdec"], 3))
kc = sysj["kinematics"]["corr"]
M("nUlsr", sg(kc["U_lsr"], 0)); M("nVlsr", sg(kc["V_lsr"], 0)); M("nWlsr", sg(kc["W_lsr"], 0)); M("nVtot", f(kc["v_tot_lsr"], 0)); M("nZpc", f(abs(kc["z_pc"]), 0)); M("nVtan", f(kc["v_tan_kms"], 0))
M("nTemplVsini", f(ASR["rv_template_vsini"], 0)); M("nVarClass", FLG["phot_variable_best_class"].lower()); M("nVarScore", f(FLG["phot_variable_score"], 2))
M("nNbDist", f(NB3["angular_distance"], 2)); M("nNbDG", f(NB3["magnitude_difference"], 3))

# ------------------------------------------------------------------------------------------- 3. Gaia DR4 data volumes
B, C, D, E, F = rep["B"], rep["C"], rep["D"], rep["E"], rep["F"]
M("nNccd", th(B["n_ccd"])); M("nNastTr", B["n_transits"]); M("nNrv", C["n_epochs"]); M("nNrvGood", C["n_good"]); M("nRVmedErr", f(C["median_err"], 1)); M("nRVspanYr", f(C["span_d"] / 365.25, 1))
M("nNphotG", D["G"]["n"]); M("nNctlAst", B["controls"]["n"]); M("nNctlRV", C["n_control_rv_stars"]); M("nNspec", spec["n_spectra"]); M("nSpecSNR", f(spec["median_snr"], 1)); M("nSpecStackSNR", f(spec["template_B"]["stack_snr"], 0))
M("nAstSpanYr", f(acc["t_span_yr"][1] - acc["t_span_yr"][0], 1))

# ------------------------------------------------------------------------------------------- 4. pre-registration: priors and frozen files
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
h_pre = sha(f"{PROJ}/research/05_DR4_PREREGISTRATION.md"); h_man = sha(f"{PROJ}/research/ADDENDUM1_SHA256.txt"); h_run = sha(f"{PROJ}/src/dr4/run_day_one.py")
assert h_pre.startswith("e6874813") and h_man.startswith("de747bd8") and h_run.startswith("31e3d745"), "a frozen file changed"
M("nHashPre", h_pre[:16]); M("nHashMan", h_man[:16]); M("nHashRun", h_run[:16])
for _t, _h in (("Pre", h_pre), ("Man", h_man), ("Run", h_run)):                       # second referee round: all 64 characters, in two halves for the table
    M(f"nHash{_t}A", _h[:32]); M(f"nHash{_t}B", _h[32:])
_DL = ("live_tools.py", "fetch_live_datalink.py", "fetch_live_controls.py", "fetch_live_controls_tiled.py")   # the download code that replaced the frozen routine (Section 6.4)
for _t, _fn in zip(("DlA", "DlB", "DlC", "DlD"), _DL):
    _p = f"{PROJ}/src/dr4/{_fn}"; _h = sha(_p); M(f"nHash{_t}A", _h[:32]); M(f"nHash{_t}B", _h[32:])
    assert os.path.getmtime(_p) < 1796342400.0, f"{_fn} was modified after 2026-12-04 00:00 UTC; the text says the download code has not changed since the downloads"
pr = E["prior"]
M("nPriReal", pc(pr["P_real"], 0)); M("nPriGP", pc(pr["GP"], 1)); M("nPriBD", pc(pr["BD"], 1)); M("nPriStar", pc(pr["VLMS"], 1)); M("nPriSEB", pc(pr["SEB"], 1)); M("nPriOddsPair", f(pr["SEB"] / pr["VLMS"], 3))
M("nPriTriple", pc(pr["outcomes"]["triple star (F + 0.11 Msun at 11.6 d + outer)"], 0)); M("nPriOnF", pc(1 - pr["SEB"], 1))
M("nPdetArt", pc(E["assumptions"]["P_det_artefact"], 0)); M("nPdetReal", pc(E["assumptions"]["P_det_real"], 1))
# the pre-registered predictions are quoted from the frozen documents; each quoted string must be present in them, or this script stops
PRE = open(f"{PROJ}/research/05_DR4_PREREGISTRATION.md", encoding="utf-8").read(); ADD = open(f"{PROJ}/research/05b_ADDENDUM1.md", encoding="utf-8").read()
for doc, quote, macs in (
        (PRE, "= **0.66**", {"nPreDetect": "0.66"}), (PRE, "74 ± 10 valid epochs", {"nPreNrv": "74", "nPreNrvErr": "10"}), (PRE, "The per-epoch error is 12.6 km/s", {"nPreRVerr": "12.6"}),
        (PRE, "Star: 8.4 ± 2.2 km/s", {"nPreK": "8.4", "nPreKerr": "2.2"}), (PRE, "ln L(star)/L(0) > +3) = **0.60**", {"nPreLnLR": "3", "nPreRVstar": "0.60"}),
        (PRE, "**+12.6 mmag**; up to ≈ +14", {"nPreFlat": "12.6", "nPreFlatMax": "14"}), (PRE, "+4 to +9 mmag", {"nPreEgLo": "4", "nPreEgHi": "9"}),
        (PRE, "Star case 12.0 µas", {"nPreWobble": "12.0"}), (PRE, "M_F/M_c ≈ 3.4", {"nPreMratio": "3.4"}),
        (PRE, "| orbit + K̂ = 8.4 | 0.98 | 0.98 | 0.02 | 0.00 | triple star 0.96 |", {"nPrePreal": "0.98", "nPrePstar": "0.98", "nPrePtriple": "0.96"}),
        (PRE, "median 3.4; 95 % 1.6–6.8", {"nPreUWE": "3.4", "nPreUWElo": "1.6", "nPreUWEhi": "6.8"}), (PRE, "2.5 % quantile ≈ 1,700", {"nPreDBIC": r"1\,700"}),
        (PRE, "exceeds 20 in > 5 % of them", {"nPreCtlFrac": r"5\%"}), (PRE, "standard deviation ≠ 1 ± 0.2", {"nPreKsdTol": "0.2"}),
        (ADD, "| 655 (304–763) | 365 (48–494) |", {"nAddDBIC": "655", "nAddDBIClo": "304", "nAddDBIChi": "763", "nAddDBICpess": "365", "nAddDBICpessLo": "48", "nAddDBICpessHi": "494"})):
    assert quote in doc, f"pre-registered quote not found in the frozen document: {quote}"
    for k_, v_ in macs.items():
        M(k_, v_)

# ------------------------------------------------------------------------------------------- 5. pre-registered results (run 2, frozen code)
tl = B["transit_level"]; ctl = np.array([r_["dbic_kep"] for r_ in B["controls"]["rows"]])
M("nDBICkep", f(tl["dbic_kep"], 1)); M("nDBICjerk", f(tl["dbic_kep_vs_jerk"], 0)); M("nDBICscan", f(B["scan_angle"]["dbic_kep_vs_scan"], 0)); M("nUWE", f(B["uwe_5p"], 2))
M("nCtlMax", f(ctl.max(), 1)); M("nCtlPnn", f(np.percentile(ctl, 99.7), 1)); M("nCtlNgt", int((ctl > 20).sum())); M("nCtlFracGt", pc((ctl > 20).mean(), 1)); M("nCtlMedian", sg(np.median(ctl), 1))
assert (ctl >= tl["dbic_kep"]).sum() == 0
M("nFapKep", f(B["fap_kep"], 4)); M("nFapKepPct", pc(B["fap_kep"], 2))
# the three pre-registered conditions applied to the controls (night3_control_gates.py). That script optimises each orbit once more than the frozen run did,
# so its Delta BIC can only be equal or larger; the verdicts must not depend on that extra step.
gs_ = gat["summary"]; _gd = np.array([c_["dbic_kep"] - c_["frozen_dbic"] for c_ in gat["controls"]])
assert gs_["n_above_20"] == int((ctl > 20).sum()) and _gd.min() > -0.01, "the re-run of the controls does not reproduce the frozen report"
assert sum(bool(c_["frozen_dbic"] > 20 and c_["kep_vs_cubic"] - d_ > 20 and c_["kep_vs_scan"] - d_ > 20) for c_, d_ in zip(gat["controls"], _gd)) == gs_["n_pass_all"], "a verdict depends on the extra optimisation"
assert abs(gat["target"]["dbic_kep"] - tl["dbic_kep"]) < 1.0
M("nCtlPolishN", int((_gd > 1.0).sum())); M("nCtlPolishMax", f(_gd.max(), 0)); _pp = sorted(gs_["periods_pass_all"]); M("nCtlPassPlo", f(_pp[0], 0)); M("nCtlPassPhi", th(round(_pp[-1], -1))); M("nCtlPassNshort", int(sum(x < 100 for x in _pp))); MW("nCtlPassNshort", int(sum(x < 100 for x in _pp))); assert sum(abs(x - 63.0) < 3 for x in _pp) == 2, "the text says: two of the passing controls have periods near 63 d"
M("nCtlPassCubic", gs_["n_pass_cubic"]); M("nCtlFailScan", gs_["n_fail_scan"]); M("nCtlPassAll", gs_["n_pass_all"]); M("nCtlPassAllFrac", pc(gs_["n_pass_all"] / gs_["n_controls"], 1)); M("nCtlPassAllMax", f(gs_["max_dbic_pass_all"], 0))
assert gs_["max_dbic_pass_all"] < tl["dbic_kep"]
M("nCtlUWEmax", f(max(r_["uwe_5p"] for r_ in B["controls"]["rows"]), 2))
M("nPoutInt", f(kep["P_d"], 0)); M("nPout", f(kep["P_d"], 1)); M("nPoutErr", f(B["kep_boot_sd"]["P_d"], 1)); M("nPoutYr", f(kep["P_d"] / 365.25, 2)); M("nAphot", f(kep["a0_mas"], 3)); M("nAphotErr", f(B["kep_boot_sd"]["a0_mas"], 3))
M("nEout", f(kep["e"], 3)); M("nEoutErr", f(B["kep_boot_sd"]["e"], 3)); M("nOmOut", f(kep["Omega_deg"], 1)); M("nWout", f(kep["omega_deg"], 0))
iq = B["kep_posterior"]["i_deg"]; M("nIout", f(iq[2], 1)); M("nIoutErr", f((iq[3] - iq[1]) / 2, 1)); M("nIoutLo", f(iq[0], 1)); M("nIoutHi", f(iq[4], 1))
M("nDlnZ", f(B["kep_posterior"]["dlnZ"], 0))
rp = B["replay_dr2_dr3"]
M("nReplayUWEtwo", f(rp["DR2"]["uwe"], 2)); M("nReplayUWEthree", f(rp["DR3"]["uwe"], 2)); M("nReplayNtwo", rp["DR2"]["n_transits"]); M("nReplayNthree", rp["DR3"]["n_transits"])
M("nReplayDmu", f(rp["dmu_DR3_minus_DR2"]["mag"], 2)); M("nCatDmu", f(rp["dmu_DR3_minus_DR2"]["catalogue_mag"], 2))
d34 = rep["A"]["dr3_vs_dr4"]                                                                      # [DR3, DR4] catalogue values
dcat = np.array([d34["pmra"][0] - host["tic"]["pmRA"], d34["pmdec"][0] - host["tic"]["pmDEC"]])     # DR3 - DR2 catalogue (the TIC carries the DR2 proper motion)
drep = np.array([rp["dmu_DR3_minus_DR2"]["dpmra"], rp["dmu_DR3_minus_DR2"]["dpmdec"]])
ang = float(np.degrees(np.arccos(dcat @ drep / np.linalg.norm(dcat) / np.linalg.norm(drep))))
assert abs(np.linalg.norm(dcat) - 0.798) < 0.003, np.linalg.norm(dcat)
M("nReplayAngle", f(ang, 0)); M("nReplayCtlUWE", f(B["replay_rank"]["replay_uwe_dr3"]["controls_median"], 2)); M("nReplayCtlDmu", f(B["replay_rank"]["replay_dmu"]["controls_median"], 3))
cj = C["control_jitter"]
M("nKpre", f(cj["K"], 2)); M("nKpreErr", f(cj["sigma_K"], 2)); M("nKpreDchi", f(cj["dchi2"], 1)); M("nKpreDof", cj["dof"]); M("nLnLR", f(cj["lnLR_star_vs_zero"], 1)); M("nKprePhase", sg(cj["phase_offset_deg"], 1))
M("nCtlJit", f(C["control_jitter_kms"], 2)); M("nTgtJit", f(C["target_ml_jitter_kms"], 2)); M("nKpreZ", f(cj["K"] / cj["sigma_K"], 1))
M("nKtj", f(C["target_jitter"]["K"], 2)); M("nKtjErr", f(C["target_jitter"]["sigma_K"], 2)); M("nKrob", f(C["robust_t"]["K"], 2)); M("nKrobErr", f(C["robust_t"]["sigma_K"], 2))
pg = C["periodogram_best"]; M("nPgBest", f(pg["P"], 3)); M("nPgDchi", f(pg["dchi2"], 1)); M("nPgAtP", f(pg["dchi2_at_P_b"], 1)); M("nPgAtTwoP", f(pg["dchi2_at_2P_b"], 1))
M("nCtlKsd", f(C["control_K_over_sigma"]["sd"], 2)); M("nMbPre", f(cj["mass_b_Msun"], 3))
M("nNflagRV", C["selection"]["n_epochs_flagged"])
for band in ("G", "BP", "RP"):
    p0, p1 = D[band]["in_transit"]
    M(f"nGT{band}", sg(p0["dmag_mmag"], 1)); M(f"nGT{band}z", f(p0["z"], 1)); M(f"nGT{band}late", sg(p1["dmag_mmag"], 1))
_tt = R("dr4_night3_gaia_transit_tables.json")["checks"]      # the text says: not in the DR4 transit-candidate tables, with a positive control
for _n in ("gaiadr4.vari_planetary_transit", "gaiadr4.gaia_exoplanet_candidates"):
    assert _tt[_n]["target_rows"] == 0 and _tt[_n]["positive_control_rows"] >= 1, _n
M("nGTGdmag", f(D["G"]["in_transit"][0]["dmag_mmag"], 1)); assert D["G"]["in_transit"][0]["dmag_mmag"] > 0
M("nGTsd", f(D["G"]["oot_robust_sd_mmag"], 1)); M("nGTdt", f(abs(D["G"]["in_transit"][0]["dt_h"]), 2)); M("nGTdtLate", f(D["G"]["in_transit"][1]["dt_h"], 2)); M("nGTexp", f(D["G"]["expected_flat_mmag"], 1))
# version 3 of the Gaia-transit comparison (second referee round): the null is the constant-geometry fit, the light time is taken relative to the
# fitted ephemeris, and both hypotheses are averaged over the covariance of their fit. Version 2 is read for the errors appendix only.
gt3 = R("dr4_night3_gaia_transit.json"); gH, gP = gt3["modes"]["harm"], gt3["modes"]["pre"]; assert gt3["version"] == 4      # version 4 (third referee round): every Gaia point with its own error
gtV3 = R("dr4_night3_gaia_transit_v3_typical_error_for_all_epochs.json"); egp = R("dr4_night3_gaia_egress_point.json")
gt2 = R("dr4_night3_gaia_transit_v2_null_at_drift_geometry.json"); jcov = R("dr4_night3_joint_cov.json")
for _m in ("harm", "pre"):
    assert abs(jcov["modes"][_m]["bdot_calibrated"][0] - uni["modes"][_m]["bdot_calibrated"][0]) < 1e-12 and abs(jcov["modes"][_m]["drift"]["b0"] - uni["modes"][_m]["real"]["b0"]) < 0.002
_egT = sorted([gH["egress_drift_central"], gP["egress_drift_central"]]); _egN = sorted([gH["egress_const_central"], gP["egress_const_central"]])
M("nGTegressNoChange", sg(gH["egress_const_central"], 1)); M("nGTegressTrend", sg(gH["egress_drift_central"], 1)); M("nGTltRel", f(gt3["ltte_rel_line_min"], 1)); M("nGTltRelMean", f(gt3["ltte_rel_mean_min"], 1))
M("nGTegressZ", f(min(abs(gH["z_egress_const"]), abs(gP["z_egress_const"])), 1)); M("nGTegressZtyp", f(min(abs(gH["z_egress_const_typical_error"]), abs(gP["z_egress_const_typical_error"])), 1))
_e2t = sorted([gt2["modes"][m_]["pred_egress_mmag_at_trend"] for m_ in ("harm", "pre")]); M("nGTegressTrendVtwoLo", sg(_e2t[0], 1)); M("nGTegressTrendVtwoHi", sg(_e2t[1], 1))      # frozen history: version 2
_eg = egp["bands"]["G"]["in_transit"][1]; _cc = egp["ccd"]["egress"]; assert _eg["dt_h"] > 1.0 and abs(_eg["dmag_mmag"] - D["G"]["in_transit"][1]["dmag_mmag"]) < 1e-6
M("nGTlateErrCat", f(_eg["catalogue_error_mmag"], 1)); M("nGTlateErrOwn", f(_eg["error_with_floor_mmag"], 1)); M("nGTlateErrRank", pc(_eg["frac_epochs_with_smaller_error"], 0)); M("nGTmedErr", f(egp["bands"]["G"]["median_catalogue_error_mmag"], 1))
M("nGTfloor", f(egp["bands"]["G"]["floor_mmag"], 1)); M("nGTccdN", _cc["n_ccd"]); MW("nGTccdN", _cc["n_ccd"]); MW("nGTccdRest", _cc["n_ccd"] - 1)
M("nGTccdDev", f(abs(_cc["most_deviant_mmag"] - _cc["mean_without_most_deviant_mmag"]), 0)); M("nGTccdSeven", sg(_cc["mean_without_most_deviant_mmag"], 1)); M("nGTccdSevenErr", f(_cc["sem_without_most_deviant_mmag"], 1))
M("nGTccdScat", f(_cc["scatter_mmag"], 1)); M("nGTccdScatMed", f(egp["ccd_scatter_median_mmag"], 1)); M("nGTccdScatRank", pc(_cc["frac_visits_with_smaller_scatter"], 0)); assert _cc["most_deviant_mmag"] < 0, "the text says: one CCD is brighter than the others"
M("nGTmidErrCat", f(egp["bands"]["G"]["in_transit"][0]["catalogue_error_mmag"], 1)); M("nGTmidCcdScat", f(egp["ccd"]["flat_bottom"]["scatter_mmag"], 1))
_e2 = sorted([gt2["modes"][m_]["pred_egress_mmag_if_no_change"] for m_ in ("harm", "pre")]); M("nGTegressNoChangeVtwoLo", sg(_e2[0], 1)); M("nGTegressNoChangeVtwoHi", sg(_e2[1], 1))
M("nGTegressTrendLo", sg(_egT[0], 1)); M("nGTegressTrendHi", sg(_egT[1], 1)); M("nGTegressNoChangeLo", sg(_egN[0], 1)); M("nGTegressNoChangeHi", sg(_egN[1], 1))
al = E["all"]
M("nPostReal", pc(al["P_real"], 1)); M("nPostRealLo", pc(E["sensitivity_P_det_artefact"]["0.2"], 1)); M("nPostRealHi", pc(E["sensitivity_P_det_artefact"]["0.01"], 1))
M("nPostStar", pc(al["VLMS"], 2)); M("nPostBD", pc(al["BD"], 2)); M("nPostGP", sci(al["GP"], 0) if al["GP"] > 0 else "0"); M("nPostTriple", pc(al["outcomes"]["triple star (F + 0.11 Msun at 11.6 d + outer)"], 1))
M("nPostAstOnlyReal", pc(E["astrometry_only"]["P_real"], 1)); M("nPostRVonlyStar", pc(E["rv_only"]["VLMS"], 2))
M("nWobble", f(B["bwobble_on_kep"]["amp_uas"], 0)); M("nWobbleErr", f(B["bwobble_on_kep"]["sig_amp_uas"], 0)); M("nWobbleExp", f(B["bwobble_on_kep"]["expected_star_uas"], 0))
M("nShat", sg(F["s_hat_q"][1], 2)); M("nShatErr", f(F["s_err_q"][1], 2)); M("nMratio", f(F["mass_ratio_q"][1], 1))

# ------------------------------------------------------------------------------------------- 6. Gaia's own solutions (catalogue tables)
sb, orb = NSS["SB1"], NSS["Orbital"]
M("nGsbP", f(sb["period"], 4)); M("nGsbPerr", f(sb["period_error"], 4)); M("nGsbK", f(sb["semi_amplitude_primary"], 1)); M("nGsbKerr", f(sb["semi_amplitude_primary_error"], 1))
M("nGsbE", f(sb["eccentricity"], 2)); M("nGsbEerr", f(sb["eccentricity_error"], 2)); M("nGsbSig", f(sb["significance"], 1)); M("nGsbN", sb["rv_n_good_obs_primary"]); M("nGsbGamma", f(sb["center_of_mass_velocity"], 1)); M("nGsbGammaErr", f(sb["center_of_mass_velocity_error"], 1))
M("nGsbDP", f(abs(sb["period"] - float(EPH["P"])) / sb["period_error"], 1))
M("nGorbP", f(orb["period"], 1)); M("nGorbPerr", f(orb["period_error"], 1)); M("nGorbA", f(orb["semi_major_axis"], 3)); M("nGorbAerr", f(orb["semi_major_axis_error"], 3)); M("nGorbE", f(orb["eccentricity"], 3)); M("nGorbEerr", f(orb["eccentricity_error"], 3))
assert abs(orb["significance"] / (orb["semi_major_axis"] / orb["semi_major_axis_error"]) - 1) < 0.02 and abs(sb["significance"] / (sb["semi_amplitude_primary"] / sb["semi_amplitude_primary_error"]) - 1) < 0.02, "the text says: the catalogue significance is the semi-major axis, or the amplitude, over its error"
M("nGorbI", f(orb["inclination"], 1)); M("nGorbIerr", f(orb["inclination_error"], 1)); M("nGorbSig", f(orb["significance"], 0)); M("nGorbOm", f(orb["pos_ascending_node"], 1)); M("nGorbOmErr", f(orb["pos_ascending_node_error"], 1))
M("nGorbGof", f(orb["gof"], 1)); M("nGorbNal", th(orb["astrometric_n_good_obs_al"]))
mo, ms = NSM["ORBITAL_M1"], NSM["SB1_M1"]
M("nGmOne", f(mo["m1"], 2)); M("nGmOneLo", f(mo["m1_lower"], 2)); M("nGmOneHi", f(mo["m1_upper"], 2)); M("nGmTwoLo", f(mo["m2_lower"], 3)); M("nGmTwoHi", f(mo["m2_upper"], 3)); M("nGmSBone", f(ms["m1"], 2)); M("nGmSBtwoLo", f(ms["m2_lower"], 3))
M("nGrtbP", f(RTB["period"], 1)); M("nGrtbPerr", f(RTB["period_error"], 1)); M("nGrtbK", f(RTB["semi_amplitude_primary"], 1)); M("nGrtbKerr", f(RTB["semi_amplitude_primary_error"], 1))
M("nGrtbE", f(RTB["eccentricity"], 2)); M("nGrtbEerr", f(RTB["eccentricity_error"], 2)); M("nGrtbI", f(RTB["inclination"], 1)); M("nGrtbIerr", f(RTB["inclination_error"], 1)); M("nGrtbGamma", f(RTB["center_of_mass_velocity"], 1)); M("nGrtbGammaErr", f(RTB["center_of_mass_velocity_error"], 1))
M("nGrtbNdebl", RTB["rv_nb_deblended_transits"])

# ------------------------------------------------------------------------------------------- 7. the 11.62-d velocity orbit (exploratory)
hd = rv["headline"]
M("nKouterShift", f(abs(hd["K_b"] - rva["K"]), 1)); M("nSpecInjK", f(8.2, 1))          # the injected amplitude is a setting of night2_spec_rv.py
M("nKjoint", f(hd["K_b"], 2)); M("nKjointErr", f(hd["sigma_K_b"], 2)); M("nSfree", sg(hd["S"], 2)); M("nSfreeErr", f(hd["sigma_S"], 2))
# gamma, the outer amplitude and all robustness numbers belong to the ADOPTED fit (outer orbit fixed), night3_rv_adopted.py
assert abs(rva["K"] - chk["A_K_outer_fixed"]["gaia_pipeline"]["corr_1.349"]["K_fixed"][0]) < 1e-3, "night3_rv_adopted.py does not reproduce the adopted K"
M("nGamma", f(rva["gamma"], 1)); M("nGammaErr", f(rva["sigma_gamma"], 1))
M("nJitJoint", f(hd["jitter"], 1)); M("nKoutMeas", f(rva["outer_semi_amplitude_measured_kms"][0], 1)); M("nKoutMeasErr", f(rva["outer_semi_amplitude_measured_kms"][1], 1)); M("nDBICb", f(hd["dbic_b"], 1))
M("nSfreeAbs", f(abs(rva["S_free"][0]), 2)); M("nSfreeAbsErr", f(rva["S_free"][1], 2)); M("nKownOrbit", f(rva["K_with_own_frozen_orbit"][0], 2))
M("nPhaseOff", sg(rv["phase"]["offset_deg"], 0)); M("nPhaseOffErr", f(rv["phase"]["offset_err_deg"], 0)); M("nHtwo", f(rv["ecc"]["h2_amp"], 1)); M("nHtwoErr", f(rv["ecc"]["h2_err"], 1))
M("nPgExp", f(rv["periodogram"]["near_Pb"]["P"], 3)); M("nPgExpLo", f(rv["periodogram"]["near_Pb"]["P_lo"], 3)); M("nPgExpHi", f(rv["periodogram"]["near_Pb"]["P_hi"], 3))
M("nMassFn", f(rv["mass_function_Msun"] * 1e4, 1))
# reference amplitudes from Equation (eq:K) for the adopted stellar mass; the frozen rule used the stellar mass of the first analysis (1.29 Msun)
KofM = lambda m_, Ms_=1.25: float(28.4329e-3 * (m_ / MJ) * np.sin(np.radians(fit["inc_deg"][1])) * (Ms_ + m_) ** (-2.0 / 3.0) * (float(v3["nPval"]) / 365.25) ** (-1.0 / 3.0))
assert abs(KofM(0.112, 1.29) - rv["K_reference"]["K_0p112Msun"]) < 0.03 and abs(KofM(13 * MJ, 1.29) - rv["K_reference"]["K_13MJ"]) < 0.01, (KofM(0.112, 1.29), rv["K_reference"])
# reviews of complete drafts by models that took no part in the analysis (research/08_DR4_NIGHT2_LOG.md): round 1, draft of 2026-12-04 11:03: science, numbers, editing;
# round 2, draft of 14:11: science, reader; round 3, draft of 16:50: science, reader; round 4 (changes only), draft of 19:50: science, reader
DRAFT_ROUNDS = (3, 2, 2, 2, 2); N_DRAFT_REVIEWS = sum(DRAFT_ROUNDS)      # reports per round on complete drafts; updated AFTER each round is integrated
M("nNdraftRev", _WORDS[N_DRAFT_REVIEWS]); M("nNdraftRounds", _WORDS[len(DRAFT_ROUNDS)])
M("nKadoptZ", f(rva["K"] / rva["sigma_K"], 1))
M("nKplanetSig", f((rva["K"] - KofM(13 * MJ)) / rva["sigma_K"], 1))
M("nKref", f(KofM(0.112), 1)); M("nKrefHBL", f(KofM(0.075), 1)); M("nKrefThirteen", f(KofM(13 * MJ), 2)); M("nKrefFrozen", f(rv["K_reference"]["K_0p112Msun"], 1)); M("nMstarFrozen", "1.29")
assert "M_STAR=1.29" in open(f"{PROJ}/src/dr4/rvfit.py", encoding="utf-8").read().replace(" ", ""), "the frozen rvfit.py no longer has the 1.29-Msun stellar mass the text quotes"
M("nKjackLo", f(rva["jackknife"]["min"], 1)); M("nKjackHi", f(rva["jackknife"]["max"], 1)); M("nKhalfA", f(rva["halves"]["first_half"][0], 1)); M("nKhalfAerr", f(rva["halves"]["first_half"][1], 1)); M("nKhalfB", f(rva["halves"]["second_half"][0], 1)); M("nKhalfBerr", f(rva["halves"]["second_half"][1], 1))
M("nKtee", f(rva["student_t4"]["K"], 1)); M("nKteeErr", f(rva["student_t4"]["sigma_K"], 1))
wp_ = rva["wrong_periods"]; M("nKwrongN", th(wp_["data"]["n"])); M("nKwrongSD", f(wp_["data"]["sd_kms"], 1)); M("nKwrongSDz", f(wp_["data"]["sd_z"], 1)); M("nKwrongMax", f(wp_["data"]["max_abs_kms"], 1)); M("nKwrongMaxP", f(wp_["data"]["P_of_max_d"], 1))
M("nKwrongSDres", f(wp_["signal_removed"]["sd_kms"], 1)); M("nKwrongSDresZ", f(wp_["signal_removed"]["sd_z"], 1)); M("nKwrongMaxRes", f(wp_["signal_removed"]["max_abs_kms"], 1))
pm_ = rva["permutations"]; M("nPermN", th(pm_["n"])); M("nPermGE", max(pm_["velocities_with_their_errors"]["n_ge_observed"], pm_["standardised_residuals"]["n_ge_observed"])); M("nPermP", sci(max(pm_["velocities_with_their_errors"]["p_upper"], pm_["standardised_residuals"]["p_upper"]), 0))
M("nPermMax", f(max(pm_["velocities_with_their_errors"]["largest_kms"], pm_["standardised_residuals"]["largest_kms"]), 1)); assert float(MAC["nPermGE"]) == 0
fb_ = rva["frozen_model_bias"]; M("nKbiasInj", f(fb_["bias_parabola"], 1)); M("nKnoOuter", f(fb_["K_recovered_no_outer_term"], 1)); _bf = rv["models"]["b_fixed"]; M("nKnoOuterData", f(_bf["beta"][_bf["names"].index("K_b")], 2))
te_ = rva["frozen_trial_ephemerides"]; assert abs(te_["stored"]["sd"] - te_["recomputed"]["sd"]) < 0.02
_ts = R("dr4_night3_trial_sign.json"); assert abs(_ts["zmax"] - te_["stored"]["zmax"]) < 1e-6 and _ts["n_abs_ge_target"] == 0
M("nTrialMin", sg(_ts["zmin"], 1)); M("nTrialMinP", f(_ts["P_of_zmin_d"], 0)); M("nTrialMaxSigned", sg(_ts["zmax"], 1)); M("nTrialAbsRes", f(_ts["signal_removed"]["max_abs"], 1))
M("nTrialN", te_["stored"]["n"]); M("nTrialSD", f(te_["stored"]["sd"], 1)); M("nTrialMax", f(te_["stored"]["zmax"], 1)); M("nTrialSDres", f(te_["signal_removed"]["sd"], 1)); M("nTrialMaxRes", f(te_["signal_removed"]["zmax"], 1))
ct_ = rva["controls"]; assert ct_["n_abs_ge_target"] == rvc["frozen"]["n_ge_target"] and ct_["n_lnLR_ge_target"] == 0
# fifth referee round, audit of every "at most": nRVCfapSigned (1/121 = 0.826 % was printed as 0.8 %), nEccMimicMax (0.43 % as 0.4 %) and nEccMimicMaxBig (0.034 % as 0.03 %) are rounded up now
M("nRVCnSigned", ct_["n_signed_ge_target"]); M("nRVCfapSigned", pc(np.ceil(1e4 * (ct_["n_signed_ge_target"] + 1) / (ct_["n"] + 1)) / 1e4, 2)); M("nRVCnRule", ct_["n_pass_frozen_rule"]); MW("nRVCnRule", ct_["n_pass_frozen_rule"]); M("nRVCruleFrac", pc(ct_["n_pass_frozen_rule"] / ct_["n"], 1))
M("nRVClnLRmax", f(max(ct_["lnLR_passing"]), 1)); M("nRVCbigK", sg(ct_["stars_abs_ge_target"][0]["K"], 1)); M("nRVCbigZ", sg(ct_["stars_abs_ge_target"][0]["z"], 1)); M("nRVCbigJit", f(ct_["stars_abs_ge_target"][0]["jitter"], 0))
M("nGaussTail", sci(rva["gaussian_tail_one_sided"], 0))
G1 = chk["A_K_outer_fixed"]
rng = np.random.default_rng(20261204); NMC = 400000
import night3_masses as NMASS
MAS = R("dr4_night3_masses.json"); mbC, mbR = MAS["branches"]["corr"], MAS["branches"]["raw"]
# M*: system file; inclination: transit posterior (no typed values). The seed must differ from that of rng above: with the same seed the draws of K below
# would be the same standard normals as the draws of M* here, and the mass error would come out too large (0.022 instead of 0.019; caught by comparing listings).
_m0, M1d, _inc = NMASS.mass_ab(rva["K"], rva["sigma_K"], seed=77, n=NMC, full=True); incd = np.degrees(_inc)
assert abs(np.median(_m0) - MAS["M_Ab"][2]) < 4e-4, "the mass of Ab here and in dr4_night3_masses.json differ"
assert abs(MAS["inputs"]["M_star"][0] - hc["M_star"][2]) < 1e-9 and MAS["inputs"]["inc_deg"] == fit["inc_deg"] and abs(MAS["inputs"]["K"][0] - rva["K"]) < 1e-9
KT = {}
for lab, key in (("Pipe", "gaia_pipeline"), ("CaT", "spectra_CaT_template"), ("Loo", "spectra_leave_one_out")):
    g_ = G1[key]["corr_1.349"]; K0, sK = g_["K_fixed"]
    _Kd = np.clip(rng.normal(K0, sK, NMC), 0.05, None); assert abs(np.corrcoef(_Kd, M1d)[0, 1]) < 0.01 and abs(np.corrcoef(_Kd, incd)[0, 1]) < 0.01, "the draws of K are correlated with those of M* or of the inclination"
    m = S.mass_from_K(_Kd, M1d, incd)
    KT[lab] = (K0, sK, m)
    M(f"nKfix{lab}", f(K0, 2)); M(f"nKfix{lab}Err", f(sK, 2))
    if lab == "Pipe":        # adopted mass: quantiles of night3_masses.py; the two one-sided 68 % errors are +0.0188 and -0.0182, and the larger one is printed
        _qa = MAS["M_Ab"]; assert abs(np.median(m) - _qa[2]) < 4e-4 and abs((np.percentile(m, 84) - np.percentile(m, 16)) / 2 - (_qa[3] - _qa[1]) / 2) < 3e-4
        M("nMbPipe", f(_qa[2], 3)); M("nMbPipeErr", f(max(_qa[3] - _qa[2], _qa[2] - _qa[1]), 3)); M("nMbPipeUp", f(_qa[3] - _qa[2], 3)); M("nMbPipeDn", f(_qa[2] - _qa[1], 3))
    else:
        M(f"nMb{lab}", f(np.median(m), 3)); M(f"nMb{lab}Err", f((np.percentile(m, 84) - np.percentile(m, 16)) / 2, 3))
    M(f"nMb{lab}MJ", f(np.median(m) / MJ, 0)); M(f"nPhbl{lab}", pc(np.mean(m < 0.075), 1)); M(f"nBICfix{lab}", f(g_["bic_fixed"], 1)); M(f"nBICfree{lab}", f(g_["bic_free"], 1)); M(f"nBICquad{lab}", f(g_["bic_quadratic"], 1))
    M(f"nNode{lab}", f(g_["chi2_node_wrong_minus_right"], 1)); M(f"nN{lab}", g_["n"])
mpre = S.mass_from_K(np.clip(rng.normal(cj["K"], cj["sigma_K"], NMC), 0.05, None), M1d, incd)
M("nMbPreMC", f(np.median(mpre), 3)); M("nMbPreMCErr", f((np.percentile(mpre, 84) - np.percentile(mpre, 16)) / 2, 3)); M("nPhblPre", pc(np.mean(mpre < 0.075), 1))
M("nKoutPred", f(rva["outer_semi_amplitude_pred_kms"], 1)); M("nKoutPredRaw", f(G1["gaia_pipeline"]["raw_1.284"]["K_out_amplitude"], 1)); M("nKfixPipeRaw", f(G1["gaia_pipeline"]["raw_1.284"]["K_fixed"][0], 2))
M("nKA", f(spec["real"]["A_leave_one_out"]["K_joint"][0], 1)); M("nKAerr", f(spec["real"]["A_leave_one_out"]["K_joint"][1], 1)); M("nKB", f(spec["real"]["B_parametric_CaT"]["K_joint"][0], 1)); M("nKBerr", f(spec["real"]["B_parametric_CaT"]["K_joint"][1], 1))
sd_ = spec["stack_difference"]; M("nStackDv", f(sd_["dv_kms"], 1)); M("nStackDvErr", f(sd_["null_sd"], 1)); M("nStackExp", f(sd_["expected_for_K_8p2"], 1)); M("nStackZ", f(sd_["z_empirical"], 1)); M("nStackNull", sd_["null_n"])
M("nSpecPermN", th(spec["real"]["B_parametric_CaT"]["perm"]["n"])); M("nSpecCorr", f(spec["real"]["B_parametric_CaT"]["corr_with_gaia"], 2))
M("nSpecInjN", spec["injection"]["K_inj=8.2"]["n_trials"]); M("nSpecInjRecA", f(spec["injection"]["K_inj=8.2"]["A_K_mean"], 1)); M("nSpecInjSDA", f(spec["injection"]["K_inj=8.2"]["A_K_sd"], 1))
M("nSpecInjNullA", sg(spec["injection"]["K_inj=0.0"]["A_K_mean"], 1)); M("nSpecInjNullSDA", f(spec["injection"]["K_inj=0.0"]["A_K_sd"], 1))
M("nSpecInjRec", f(spec["injection"]["K_inj=8.2"]["B_K_mean"], 1)); M("nSpecInjSD", f(spec["injection"]["K_inj=8.2"]["B_K_sd"], 1)); M("nSpecInjNull", f(spec["injection"]["K_inj=0.0"]["B_K_mean"], 1)); M("nSpecInjNullSD", f(spec["injection"]["K_inj=0.0"]["B_K_sd"], 1))
# controls of the RV test
M("nRVCsdFrozen", f(rvc["frozen"]["sd"], 2)); M("nRVCsdOwn", f(rvc["own_jitter"]["sd"], 2)); M("nRVCmaxOwn", f(rvc["own_jitter"]["max_abs"], 1)); M("nRVCnHigh", rvc["without_high_jitter"]["n_removed"]); M("nRVCsdQuiet", f(rvc["without_high_jitter"]["sd"], 2))
M("nRVCsdSim", f(rvc["similar_jitter"]["sd"], 2)); M("nRVCnSim", rvc["similar_jitter"]["n"]); M("nRVCnGE", rvc["frozen"]["n_ge_target"]); MW("nRVCnGE", rvc["frozen"]["n_ge_target"]); assert rvc["frozen"]["n_ge_target"] == 1, "the text says: one control has ..."; M("nRVCnGEplus", rvc["frozen"]["n_ge_target"] + 1); M("nNctlRVplus", C["n_control_rv_stars"] + 1); M("nRVCfap", pc((rvc["frozen"]["n_ge_target"] + 1) / (C["n_control_rv_stars"] + 1), 1)); M("nRVCtargetZ", f(rvc["target_z"], 1)); M("nRVCjitMax", f(rvc["jitter_max"], 0)); M("nRVCnKge", rvc["K_abs"]["n_ge_target"])

# ------------------------------------------------------------------------------------------- 8. radius, mass and class of Ab (exploratory)
ij = sysj["inner"]["joint"]; Rc, Rr = ij["R_b_Rsun[corr]"], ij["R_b_Rsun[raw]"]
M("nRb", f(Rc[2], 3)); M("nRbErr", f((Rc[3] - Rc[1]) / 2, 3)); M("nRbJ", f(Rc[2] / RJ, 2)); M("nRbJErr", f((Rc[3] - Rc[1]) / 2 / RJ, 2)); M("nRbRaw", f(Rr[2], 3)); M("nRbJRaw", f(Rr[2] / RJ, 2))
assert abs(Rc[2] / RJ - ij["R_b_RJ[corr]"][2]) < 0.005
assert abs(MAS["a_in_au"][2] - ij["a_in_au"][2]) < 5e-4
M("nAin", f(MAS["a_in_au"][2], 3)); M("nAinErr", f((MAS["a_in_au"][3] - MAS["a_in_au"][1]) / 2, 3))
AU_RSUN = 215.032                                   # 1 au in solar radii
arq = AU_RSUN * rng.normal(ij["a_in_au"][2], (ij["a_in_au"][3] - ij["a_in_au"][1]) / 2, NMC) / rng.normal(hc["R_star"][2], (hc["R_star"][3] - hc["R_star"][1]) / 2, NMC)
M("nARkep", f(np.median(arq), 1)); M("nARkepErr", f(np.std(arq), 1))
_t2 = S.bhac15("BHAC15_iso.2mass", 3.0); _o2 = np.argsort(_t2[:, 4]); M("nMbRadNoInfl", f(float(np.interp(Rc[2], _t2[_o2, 4], _t2[_o2, 0])), 3))   # mass at which the 3-Gyr model has the measured radius
mra = syn["mass_from_radius_alone"]["corr (741 pc)"]; M("nMbRad", f(mra[2], 3)); M("nMbRadLo", f(mra[1], 3)); M("nMbRadHi", f(mra[3], 3))
key0 = "K=outer_fixed/gaia_pipeline | R=corr (741 pc) | gauss"
mq = syn["mass"][key0]; M("nMbComb", f(mq[2], 3)); M("nMbCombLo", f(mq[1], 3)); M("nMbCombHi", f(mq[3], 3)); M("nMbCombErr", f((mq[3] - mq[1]) / 2, 3)); M("nMbCombMJ", f(mq[2] / MJ, 0))
M("nPriStarR", pc(syn["prior_radius_divided_out"]["star"], 0)); M("nPriGPR", pc(syn["prior_radius_divided_out"]["planet"], 0)); M("nPriBDR", pc(syn["prior_radius_divided_out"]["brown dwarf"], 0))
# a further uncertainty of the radius (third referee round: the largest departure of k among the refits with the modulation in the model and the depth check,
# and the precision of the dilution test, in quadrature) and what it does to the lower limits for a star
_sv2 = R("dr4_night2_synthesis_radius_sys.json"); assert abs(_sv2["radius_systematic_fraction"] - R("dr4_night3_refit_modulation.json")["summary"]["k_uncertainty_total"]) < 1e-9
_lim = {}
for _kind in ("gaia_flame", "uniform", "log_uniform"):
    _a = min(v_["star"] for v_ in syn["age_sensitivity"][_kind]["rows"].values()); _b = min(v_["star"] for v_ in _sv2["age_sensitivity"][_kind]["rows"].values()); _lim[_kind] = (_a, _b); assert 0 < _a - _b < 0.006, _kind
M("nAgeStarUnifSys", pc(np.floor(1000 * _lim["uniform"][1]) / 1000, 1)); M("nAgeStarLogSys", pc(np.floor(1000 * _lim["log_uniform"][1]) / 1000, 1)); M("nAgeStarFlameSys", pc(np.floor(1000 * _lim["gaia_flame"][1]) / 1000, 1))
M("nAgeSysDelta", f(np.ceil(1000 * max(a_ - b_ for a_, b_ in _lim.values())) / 10, 1))              # largest change of a lower limit, in percentage points, rounded up
_sv1 = R("dr4_night2_synthesis_v1_radius_counted_twice.json")["age_sensitivity"]
M("nAgeStarUnifOld", pc(min(v_["star"] for v_ in _sv1["uniform"]["rows"].values()), 1)); M("nAgeStarLogOld", pc(min(v_["star"] for v_ in _sv1["log_uniform"]["rows"].values()), 1))
M("nMbMedLo", f(syn["summary"]["mass_median_range"][0], 3)); M("nMbMedHi", f(syn["summary"]["mass_median_range"][1], 3)); M("nNcomb", len(syn["classes"]))
c0 = syn["classes"][key0]
# velocity only: prior with the old radius likelihood divided out (second referee round; the first value used the prior that contains the radius)
ck0 = c0["K_only_radius_free_prior"]; M("nClsKonlyBD", pc(ck0["brown dwarf"], 1)); M("nClsKonlyStar", pc(ck0["star"], 1)); M("nClsKonlyGP", sci(ck0["planet"], 0))
sm = syn["summary"]; s0_ = syn["summary_radius_free_prior_K_only"]; M("nClsKonlyBDlo", pc(s0_["P_brown_dwarf"][0], 1)); M("nClsKonlyBDhi", pc(s0_["P_brown_dwarf"][2], 1)); M("nClsKonlyBDOld", pc(c0["K_only"]["brown dwarf"], 1))
AGE = {}
for kind, tag in (("gaia_flame", "Flame"), ("uniform", "Unif"), ("log_uniform", "Log")):
    rows = syn["age_sensitivity"][kind]["rows"]
    st = min(v["star"] for v in rows.values()); gp = max(v["planet"] for v in rows.values()); bd = max(v["brown dwarf"] for v in rows.values())
    r0 = rows[key0]; AGE[kind] = (st, gp, bd, r0)
    M(f"nAgeStar{tag}", pc(st, 1)); M(f"nAgeGP{tag}", pc(gp, 2)); M(f"nAgeBD{tag}", pc(bd, 2) if bd >= 5e-5 else r"$<$0.01\%")
    M(f"nAgeStarAd{tag}", pc(r0["star"], 2) if r0["star"] < 0.99995 else r"$>$99.99\%"); M(f"nAgeGPAd{tag}", sci0(r0["planet"])); M(f"nAgeBDAd{tag}", sci0(r0["brown dwarf"]) if r0["brown dwarf"] < 5e-4 else pc(r0["brown dwarf"], 2))
    M(f"nAgeYoungPri{tag}", pc(syn["age_sensitivity"][kind]["prior_P_age_lt_0p3"], 1 if kind != "gaia_flame" else 2))
assert AGE["uniform"][0] <= AGE["gaia_flame"][0] and AGE["log_uniform"][0] <= AGE["uniform"][0]
bh = sysj["bhac15_radius_Rsun"]["3.0 Gyr"]; M("nBHRbd", f(bh["0.072"], 3)); M("nBHRhbl", f(bh["0.075"], 3)); M("nBHRten", f(bh["0.100"], 3)); M("nBHReleven", f(bh["0.110"], 3)); M("nBHRtwelve", f(bh["0.120"], 3))
M("nBHTeleven", th(round(sysj["bhac15_teff_K"]["3.0 Gyr"]["0.110"], -2))); M("nBHTB", th(round(sysj["bhac15_teff_K"]["3.0 Gyr"]["0.270"], -2)))
_mab, _mbb, _mst = float(MAS["M_Ab"][2]), float(mbC["M_B_dark"][2]), float(hc["M_star"][2])
bG = lambda m: float(A3.flux(m, "G") / (A3.flux(_mst, "G") + A3.flux(m, "G")))
M("nLightAb", pc(bG(_mab), 2)); M("nLightB", pc(bG(_mbb), 2)); M("nLightBoth", pc(float((A3.flux(_mab, "G") + A3.flux(_mbb, "G")) / (A3.flux(_mst, "G") + A3.flux(_mab, "G") + A3.flux(_mbb, "G"))), 1)); M("nLightAbRP", pc(float(A3.flux(_mab, "RP") / (A3.flux(_mst, "RP") + A3.flux(_mab, "RP"))), 2))
M("nRhoB", f(1.4098 * float(MAC["nMbPipe"]) / Rc[2] ** 3, 0))                # g/cc; mean solar density 1.4098
# EBLM comparison stars
eb = [r_ for r_ in csv.DictReader(l for l in open(f"{PROJ}/paper/data/eblm19_table4.csv") if not l.startswith("#"))]
ebm = np.array([float(r_["M2"]) for r_ in eb]); ebr = np.array([float(r_["R2"]) for r_ in eb]); near = (ebm > 0.095) & (ebm < 0.115)
M("nEBLMn", len(eb)); M("nEBLMnear", int(near.sum())); MW("nEBLMnear", int(near.sum())); M("nEBLMmLo", f(ebm[near].min(), 3)); M("nEBLMmHi", f(ebm[near].max(), 3)); M("nEBLMrLo", f(ebr[near].min(), 3)); M("nEBLMrHi", f(ebr[near].max(), 3))
# eccentricity of the inner orbit
eb1o = ecc["branches"]["R* = 1.352 (741 pc)"]; eb2o = ecc["branches"]["R* = 1.420 (779 pc)"]       # first version: g and its error typed into the script (kept for the errors appendix)
ecc3 = R("dr4_night3_ecc.json"); eb1 = ecc3["branches"]["R* = 1.352 (741 pc)"]; eb2 = ecc3["branches"]["R* = 1.420 (779 pc)"]      # version 3: g from the posterior of the transit fit; integrals on a fine grid
_e2b = R("dr4_night3_ecc_v2_coarse_grid.json")["branches"]; assert ecc3["g_check_max_abs_diff"] < 1e-6
_EP = ("flat in e, 0-0.4", "half-normal, sigma 0.2", "Gaia SB1: N(0.14, 0.16)")
assert abs(eb1["aR_kepler"][0] - np.median(arq)) < 0.05 and abs(eb1["aR_kepler"][1] - np.std(arq)) < 0.05, "night3_ecc.py and this script disagree on a/R* from Kepler's law"
assert ecc3["inputs"]["aR_transit_q"] == fit["aR"], "night3_ecc.py did not use the transit posterior of the paper"
pe = [b_[k_]["P_e_gt_0p2"] for b_ in (eb1, eb2) for k_ in _EP]; pe0 = [b_[k_]["P_e_gt_0p2_prior_only"] for b_ in (eb1, eb2) for k_ in _EP]; peo = [b_[k_]["P_e_gt_0p2"] for b_ in (eb1o, eb2o) for k_ in _EP]
M("nPeccLo", pc(min(pe), 0)); M("nPeccHi", pc(max(pe), 0)); M("nPeccPriLo", pc(min(pe0), 0)); M("nPeccPriHi", pc(max(pe0), 0)); M("nPeccLoOld", pc(min(peo), 0)); M("nPeccHiOld", pc(max(peo), 0))
pet = [b_[k_]["P_e_gt_0p2_transit_weighted"] for b_ in (eb1, eb2) for k_ in _EP]; M("nPeccTwLo", pc(min(pet), 0)); M("nPeccTwHi", pc(max(pet), 0))
pe2 = [b_[k_]["P_e_gt_0p2"] for b_ in _e2b.values() for k_ in _EP]; M("nPeccLoCoarse", pc(min(pe2), 0)); M("nPeccHiCoarse", pc(max(pe2), 0)); M("nEccMimicMaxCoarse", pc(max(b_[k_]["P_gt_1p5"] for b_ in _e2b.values() for k_ in _EP), 1))
M("nGobs", f(eb1["g_obs"], 2)); M("nGobsUp", f(eb1["g_plus"], 2)); M("nGobsDn", f(eb1["g_minus"], 2)); M("nGobsRaw", f(eb2["g_obs"], 2)); M("nGobsRawUp", f(eb2["g_plus"], 2)); M("nGobsRawDn", f(eb2["g_minus"], 2)); M("nGobsErrOld", f(eb1o["sigma"], 2))
M("nEccMimicMax", pc(np.ceil(1e3 * max(b_[k_]["P_gt_1p5"] for b_ in (eb1, eb2) for k_ in _EP)) / 1e3, 1)); M("nEccMimicMaxOld", pc(max(b_[k_]["P_gt_1p5"] for b_ in (eb1o, eb2o) for k_ in _EP), 2))
M("nEccMimicMaxBig", pc(np.ceil(1e4 * max(b_[k_]["P_gt_2p5"] for b_ in (eb1, eb2) for k_ in _EP)) / 1e4, 2))
_tau = fit["autocorr"]; _kept = 8000 - 3000; M("nAcorrLo", int(_kept // max(_tau))); M("nAcorrHi", int(_kept // min(_tau)))        # length of the kept chain in integrated autocorrelation times
M("nApsRate", f(mim["A_eccentric_mimic"]["e=0.14"]["apsidal_rate_deg_per_yr"], 2)); M("nTGR", th(round(mi["t_GR_apsidal_yr"], -3)))

# ------------------------------------------------------------------------------------------- 9. the outer companion B (exploratory)
oj = sysj["outer"]["corr/joint"]; orw = sysj["outer"]["raw/joint"]
# masses and orbit sizes with the ADOPTED mass of Ab (night3_masses.py). The block oj of the system file was computed with K = 8.16 km/s (M_Ab = 0.106);
# it is used below only for quantities that do not change at the printed precision, and must agree with the new values to that precision.
_q = lambda v: (v[3] - v[1]) / 2
assert abs(mbC["M_B_dark"][2] - oj["M3_dark"][2]) < 0.002 and abs(mbC["a_out_au"][2] - oj["a_out_au"][2]) < 0.006 and abs(mbC["ratio_a"][2] - oj["a_ratio"][2]) < 0.08 and abs(mbC["M_total"][2] - oj["M_total"][2]) < 0.008
M("nMB", f(mbC["M_B_dark"][2], 3)); M("nMBerr", f(_q(mbC["M_B_dark"]), 3)); M("nMBlo", f(mbC["M_B_dark"][0], 2)); M("nMBhi", f(mbC["M_B_dark"][4], 2)); M("nMBraw", f(mbR["M_B_dark"][2], 2)); M("nMBlum", f(alt["v3"]["corr"]["faint_root"]["M_B"], 3))
M("nMBOld", f(oj["M3_dark"][2], 3)); M("nMBerrOld", f(_q(oj["M3_dark"]), 3)); M("nAoutOld", f(oj["a_out_au"][2], 2)); M("nMbOldBlock", f(ij["M_b_Msun"][2], 3)); M("nKOldBlock", f(ij["K"][2], 2))
M("nAout", f(mbC["a_out_au"][2], 2)); M("nAoutErr", f(_q(mbC["a_out_au"]), 2)); M("nAoutMas", f(mbC["a_out_mas"][2], 2)); M("nAratio", f(mbC["ratio_a"][2], 1)); M("nPratio", f(oj["P_ratio"][2], 0))
M("nMtot", f(mbC["M_total"][2], 2)); M("nQout", f(oj["q_out"][2], 2)); M("nStabMargin", f(oj["stability_margin"][2], 1)); M("nTKL", f(oj["t_KL_yr"][2], 0)); M("nPeriB", f(oj["periastron_au"][2], 2))
M("nMBprereg", f(B["companion_mass_branches"]["dark_companion_Mc"], 2)); M("nMBheavyPrereg", f(B["companion_mass_branches"]["Mc_solutions"][1], 2))
# the forecast of the first analysis in the (period, mass) plane: share of its probability in cells more probable than the measured point
# (same grid and smoothing as make_figs_v4.fig_forecast)
import glob
from scipy.ndimage import gaussian_filter
pss = [json.load(open(f_))["on_F"]["nbody"]["posterior_sample"] for f_ in sorted(glob.glob(f"{PROJ}/results/scenario_v31_317801367_s*.json"))]
Mf = np.concatenate([np.array(ps["M"]) for ps in pss]); Pf = np.concatenate([np.array(ps["P_yr"]) for ps in pss]); dcf = np.concatenate([np.array(ps["dchi2_nb"]) for ps in pss])
wf = np.where(dcf >= 998, 0.0, np.exp(-0.5 * np.clip(dcf, -50, 700)))
xb_ = np.linspace(np.log10(0.3), np.log10(300), 90); yb_ = np.linspace(np.log10(0.01), np.log10(1.5), 90)
Hf, _, _ = np.histogram2d(np.log10(Pf), np.log10(Mf), bins=[xb_, yb_], weights=wf); Hf = gaussian_filter(Hf, 2.0)
ixf = np.searchsorted(xb_, np.log10(kep["P_d"] / 365.25)) - 1; iyf = np.searchsorted(yb_, np.log10(oj["M3_dark"][2])) - 1
qf = float(Hf[Hf > Hf[ixf, iyf]].sum() / Hf.sum()); assert 0.68 < qf < 0.95, qf      # the text says: outside the 68% region, inside the 95% region
M("nForecastQuant", pc(qf, 0))
M("nOutAmp", f(ofp["amp"], 1)); M("nOutAmpErr", f(ofp["amp_err"], 1)); M("nOutPhase", f(abs(abs(ofp["phase_offset_deg"]) - 180), 0))
# alternatives (night3_alternatives.py v3: one likelihood for K, depth and density; three-body transit times; colour test; light-conserving root)
V3c, V3r = alt["v3"]["corr"], alt["v3"]["raw"]; rb_ = V3c["bright_root_light_conserving"]; T = alt["timing"]; hy = T["hyp"]; hk = list(hy.keys())
EXN, EXB = "neighbours: F and G stars within 1 deg and 75 pc in distance", "neighbours, minus the near-field median"      # adopted prior on the extinction; the same minus a possible bias
EXG, EXH, EXU = "dust map: A_G = 0.24 +- 0.05", "at least half of the mapped dust: flat 0.12-0.30", "extinction unknown: flat 0-0.30"
ext = R("dr4_night3_extinction.json"); xs_, xr_ = ext["at_the_star/corr"], ext["at_the_star/raw"]
_bin = lambda lo, hi: next(b_ for b_ in ext["bins"] if b_["sample"].startswith("F and G") and b_["d_lo"] == lo and b_["d_hi"] == hi)
M("nExtNbN", xs_["n"]); M("nExtNbMed", f(xs_["A_G_median"], 2)); M("nExtNbErr", f(xs_["A_G_median_err"], 2)); M("nExtNbLo", f(xs_["A_G_q16"], 2)); M("nExtNbHi", f(xs_["A_G_q84"], 2)); M("nExtNbRaw", f(xr_["A_G_median"], 2))
M("nExtNear", f(ext["near_field_FG_150_450pc"]["A_G_median"], 2)); M("nExtBinA", f(_bin(600, 750)["A_G_median"], 2)); M("nExtBinAerr", f(_bin(600, 750)["A_G_median_err"], 2)); M("nExtBinB", f(_bin(750, 900)["A_G_median"], 2)); M("nExtBinBerr", f(_bin(750, 900)["A_G_median_err"], 2))
M("nExtFar", f(_bin(900, 1200)["A_G_median"], 2)); M("nExtFracAbove", pc(xs_["frac_above_0p24"], 0)); M("nExtNtot", th(ext["n"])); M("nExtRadius", f(ext["radius_deg"], 0))
assert _bin(150, 300)["A_G_median"] < 0.06 and _bin(300, 450)["A_G_median"] < 0.06 and _bin(600, 750)["A_G_median"] < _bin(750, 900)["A_G_median"] < _bin(900, 1200)["A_G_median"] + 0.02, "the text says: the extinction of the neighbours rises with distance through the distance of the star"
QF, QD = "flat in mass ratio", "falling as q^-0.5"
M("nAphotAU", f(alt["inputs"]["a0_mas"] / alt["inputs"]["parallax_mas"], 3)); M("nRootFaint", f(V3c["faint_root"]["M_B"], 3))
ro = alt["roots_luminous_single_star"]; M("nRootBrightNaive", f(ro[-1]["Mc"], 2)); M("nRootBrightExcess", f(abs(alt["bright_root_total_light_excess_mag"]), 2))
M("nRootBright", f(rb_["M_B"], 2)); M("nHoneMA", f(rb_["M_A"], 2)); M("nRootBrightLight", pc(rb_["beta_G"], 0)); M("nDiluHone", pc(rb_["beta_RP"], 0)); M("nMbHone", f(rb_["m_b"], 2)); M("nHoneRA", f(rb_["R_A"], 2))
M("nRootBrightAF", f(rb_["a_pair_au"], 2)); M("nRootFaintAF", f(V3c["faint_root"]["a_pair_au"], 2)); M("nArelBright", f(rb_["a_rel"], 1)); M("nHoneTA", th(round(rb_["T_A"], -2))); M("nHoneTB", th(round(rb_["T_B"], -2)))
assert rb_["n_roots"] == 1
M("nLTs", sg(T["s_hat"], 2)); M("nLTsErr", f(max(T["s_err_formal"], T["s_err_permutation"]), 2)); M("nLTsErrFormal", f(T["s_err_formal"], 2)); M("nLThalf", f(T["half_range_full_orbit_min"], 1)); M("nLThalfEp", f(T["half_range_at_epochs_min"], 1))
M("nLTchi", f(T["chi2"], 1)); M("nLTdof", T["dof"])
for tag, k_ in zip(("Hzero", "Hone", "Htwo"), hk):
    M(f"nLTpred{tag}", sg(hy[k_]["s_pred"], 2)); M(f"nLTz{tag}", f(abs(hy[k_]["z"]), 1)); M(f"nLTLR{tag}", f(hy[k_]["LR_vs_H0"], 2))
tn = V3c["timing_nbody"]
M("nHoneLRtime", f(tn["H1"]["LR_vs_H0"], 2)); M("nHoneLRtimeLT", f(tn["H1"]["LR_light_time_only"], 2)); M("nHtwoLRtime", f(tn["H2"]["LR_vs_H0"], 3)); M("nHtwoLRtimeLT", f(tn["H2"]["LR_light_time_only"], 2))
M("nDynHzeroLo", f(tn["H0"]["half_range_dyn"][0], 1)); M("nDynHzeroHi", f(tn["H0"]["half_range_dyn"][1], 1)); M("nDynHoneLo", f(tn["H1"]["half_range_dyn"][0], 1)); M("nDynHoneHi", f(tn["H1"]["half_range_dyn"][1], 1))
M("nLTresHzero", f(tn["H0"]["half_range_lt"], 1)); M("nLTresHone", f(tn["H1"]["half_range_lt"], 1)); M("nNbChiHzero", f(tn["H0"]["chi2_min"], 1)); M("nNbChiLin", f(tn["H0"]["chi2_linear"], 1)); M("nNbNnode", tn["H0"]["n"])
ld = V3c["LR_data_H1"]; M("nHoneLRdata", f(ld["K_k_rho"], 2)); M("nHoneLRdataRaw", f(V3r["LR_data_H1"]["K_k_rho"], 1)); M("nHoneLRKk", f(ld["K_k"], 2)); M("nHoneRho", f(V3c["joint_H1"]["rho_pred"], 2)); M("nHoneLRrho", f(ld["rho_alone"], 1))
tl_ = V3c["third_light_H1"]; M("nHoneTLk", f(tl_["k"], 3)); M("nHoneTLb", f(tl_["b"], 2)); M("nHoneTLaR", f(tl_["aR"], 1)); M("nHoneTLfac", f(tl_["rho_factor"], 2)); M("nHoneTLrho", f(tl_["rho_gcc"], 2))
M("nHoneTLfacCT", f(tl_["rho_factor_contact_times"], 2)); assert tl_["refit_rms_ppm"] < 15 and 0.0 < tl_["rho_factor_contact_times"] - tl_["rho_factor"] < 0.05      # third referee round: limb-darkened refit instead of the contact-time formula
_altV4 = R("dr4_night3_alternatives_v4_before_third_referees.json")["v3"]; M("nHoneLRdataVfour", f(_altV4["corr"]["LR_data_H1"]["K_k_rho"], 2)); M("nPbrightVfour", pc(_altV4["corr"]["P_H1"][f"flat in mass ratio | {EXN}"]["P_H1"], 2))
M("nPbrightRawVfour", pc(_altV4["raw"]["P_H1"][f"flat in mass ratio | {EXN}"]["P_H1"], 1)); M("nBrightPriorOddsRawVfour", f(_altV4["raw"]["prior_odds_H1"]["flat in mass ratio"], 2)); M("nPbrightTwo", pc(V3c["P_H1"][f"flat in mass ratio | {EXN}"]["P_H1"], 2))
# fourth referee round (reader M2): the OLD value is read from the kept file of the second draft, not recomputed "the old way" with today's inputs (that gave 1.28 where the draft printed 1.25)
_altV3k = R("dr4_night3_alternatives_v3_density_not_diluted.json")["v3"]; M("nHoneLRdataOld", f(_altV3k["corr"]["LR_data_H1"]["K_k_rho"], 2)); M("nHoneLRdataRawOld", f(_altV3k["raw"]["LR_data_H1"]["K_k_rho"], 1))
M("nHoneLRdataWrong", f(V3c["LR_data_H1_density_not_diluted"], 2))      # what the third and fourth drafts printed as the old value (a recomputation with current inputs)
assert V3c["LR_data_H1"]["K_k_rho"] < _altV3k["corr"]["LR_data_H1"]["K_k_rho"] and abs(_altV3k["corr"]["LR_data_H1"]["K_k_rho"] - 1.25) < 0.006, "the second draft printed 1.25"
ti_ = V3c["timing_inflation"]; M("nTimInflTwo", f(ti_["second"], 2)); M("nTimInflTot", f(ti_["total"], 1)); assert abs(ti_["first"] - float(v3["ninflation"])) < 0.005
t1_ = V3c["timing_nbody_inflation_1p74_only"]; M("nHoneLRtimeOne", f(t1_["H1"]["LR_vs_H0"], 2)); M("nHtwoLRtimeOne", f(t1_["H2"]["LR_vs_H0"], 3)); M("nNbChiLinOne", f(t1_["H0"]["chi2_linear"], 0))
_hyo = R("dr4_night3_alternatives_v3_density_not_diluted.json")["timing"]["hyp"]; M("nLTpredHoneOld", sg(_hyo[hk[1]]["s_pred"], 2))        # the value the second draft printed, read from the kept output (not recomputed)
cm = V3c["cmd_H1"]; cmr = V3r["cmd_H1"]
_gn = min(cm["grid"], key=lambda g_: abs(g_["A_G"] - xs_["A_G_median"]))                 # the grid point nearest to the neighbours' median extinction
M("nCmdN", th(cm["n_local"])); M("nCmdColTarget", f(_gn["colour0"], 2)); M("nCmdColSingle", f(_gn["median_colour_single"], 2)); M("nCmdColPair", f(_gn["median_colour_pair"], 2)); M("nCmdMG", f(_gn["MG0"], 2)); M("nCmdAGat", f(_gn["A_G"], 2))
assert _gn["colour0"] < _gn["median_colour_single"] < _gn["median_colour_pair"], "the text says: the system is bluer than the median single star, which is bluer than the median pair"
M("nCmdLRnb", f(cm["LR_by_prior"][EXN], 2)); M("nCmdLRnbRaw", f(cmr["LR_by_prior"][EXN], 2)); M("nCmdLRnbB", f(cm["LR_by_prior"][EXB], 2)); M("nCmdLRnbBRaw", f(cmr["LR_by_prior"][EXB], 2))
M("nCmdLRunk", f(cm["LR_by_prior"][EXU], 2)); M("nCmdLRunkRaw", f(cmr["LR_by_prior"][EXU], 2)); M("nCmdLRzero", f(cm["LR_at_AG_0"], 2)); M("nCmdLRzeroRaw", f(cmr["LR_at_AG_0"], 2)); M("nCmdLRown", f(cm["LR_by_prior"][EXG], 3))
_c1 = R("dr4_night3_alternatives_v3a_extinction_from_dust_map.json")["v3"]["corr"]; M("nCmdLRmapOld", f(_c1["cmd_H1"]["LR_by_prior"][EXH], 3)); M("nPbrightMapOld", pc(_c1["P_H1"][f"flat in mass ratio | {EXH}"]["P_H1"], 1))
M("nCmdLRnbInd", f(cm["LR_independent"][EXN], 2)); M("nCmdLRnbCor", f(cm["LR_correlated"][EXN], 2)); assert cm["LR_correlated"][EXN] >= cm["LR_independent"][EXN], "the text says: the version with same-rank colours is the larger one"
# sensitivity of the ADOPTED colour factor (second referee round): one choice varied at a time, both parallax branches
csC, csR = V3c["cmd_sensitivity"]["variants"], V3r["cmd_sensitivity"]["variants"]
SV = (("Ad", "adopted"), ("Kn", "kernel 0.012"), ("Kw", "kernel 0.03"), ("Win", "window 0.20"), ("Dfour", "DR4 photometry of the target"), ("MHa", "[M/H] -0.35 to -0.05"), ("MHb", "[M/H] -0.50 to -0.20"),
      ("MHc", "[M/H] below -0.30"), ("SH", "StarHorse extinction"), ("Zero", "no extinction"))
for tag, nm in SV:
    a_, b_ = csC[nm], csR[nm]
    M(f"nCS{tag}F", f(a_["factor"], 2)); M(f"nCS{tag}Fraw", f(b_["factor"], 2)); M(f"nCS{tag}P", pc(a_["P_H1"], 1)); M(f"nCS{tag}Praw", pc(b_["P_H1"], 1)); M(f"nCS{tag}N", th(a_["n_local"]))
    if nm not in ("StarHorse extinction", "no extinction"):
        M(f"nCS{tag}PB", pc(a_["P_H1_bias_subtracted"], 1)); M(f"nCS{tag}PBraw", pc(b_["P_H1_bias_subtracted"], 1))
assert abs(csC["adopted"]["factor"] - cm["LR_by_prior"][EXN]) < 1e-9 and abs(csC["adopted"]["P_H1"] - V3c["P_H1"][f"flat in mass ratio | {EXN}"]["P_H1"]) < 1e-9
_var = [nm for _, nm in SV if nm != "no extinction"]          # every choice with some extinction prior
_pc = [csC[nm]["P_H1"] for nm in _var] + [csC[nm]["P_H1_bias_subtracted"] for nm in _var if nm != "StarHorse extinction"]
_pr = [csR[nm]["P_H1"] for nm in _var] + [csR[nm]["P_H1_bias_subtracted"] for nm in _var if nm != "StarHorse extinction"]
M("nPbrightLo", pc(min(_pc), 1)); M("nPbrightHi", pc(max(_pc), 1)); M("nPbrightRawLo", pc(min(_pr), 1)); M("nPbrightRawHi", pc(max(_pr), 0)); M("nPbrightZero", pc(csC["no extinction"]["P_H1"], 0)); M("nPbrightZeroRaw", pc(csR["no extinction"]["P_H1"], 0))
M("nPbrightHiR", pc(max(_pc), 0)); M("nPfaintLoR", pc(1 - max(_pc), 0)); M("nPfaintRawLoR", pc(1 - max(_pr), 0))
# the range that the THIRD draft printed ("0.3%-3.3%"), from the kept file of that draft (reader 4, M2)
_csV4 = _altV4["corr"]["cmd_sensitivity"]["variants"]; _pcV4 = [_csV4[nm]["P_H1"] for nm in _var] + [_csV4[nm]["P_H1_bias_subtracted"] for nm in _var if nm != "StarHorse extinction"]
M("nPbrightLoVfour", pc(min(_pcV4), 1)); M("nPbrightHiVfour", pc(max(_pcV4), 1)); assert MAC["nPbrightLoVfour"] == "0.3\\%" and MAC["nPbrightHiVfour"] == "3.3\\%", (MAC["nPbrightLoVfour"], MAC["nPbrightHiVfour"])
assert max(_pc) == csC["[M/H] below -0.30"]["P_H1_bias_subtracted"] and min(_pc) == csC["StarHorse extinction"]["P_H1"], "the text names the choices at the two ends of the range"
# third referee round: "one choice at a time" must mean one. Ranges: one row of the sensitivity table changed (no bias subtracted); the same with the bias subtracted
# (two changes); several unfavourable choices together.
_one = [csC[nm]["P_H1"] for nm in _var]; _oneR = [csR[nm]["P_H1"] for nm in _var]
M("nPbrightOneLo", pc(min(_one), 1)); M("nPbrightOneHi", pc(max(_one), 1)); M("nPbrightOneRawLo", pc(min(_oneR), 1)); M("nPbrightOneRawHi", pc(max(_oneR), 0)); M("nPbrightTwoHi", pc(max(_pc), 1)); M("nPbrightTwoRawHi", pc(max(_pr), 0))
assert max(_one) == csC["[M/H] below -0.30"]["P_H1"] and min(_one) == csC["StarHorse extinction"]["P_H1"]
CB = (("CbA", "kernel 0.03 and [M/H] below -0.30"), ("CbB", "kernel 0.03, [M/H] below -0.30 and DR4 photometry"), ("CbC", "kernel 0.03, window 0.20, [M/H] below -0.30 and DR4 photometry"))
for tag, nm in CB:
    a_, b_ = csC[nm], csR[nm]
    M(f"nCS{tag}F", f(a_["factor"], 2)); M(f"nCS{tag}P", pc(a_["P_H1"], 1)); M(f"nCS{tag}Praw", pc(b_["P_H1"], 1)); M(f"nCS{tag}PB", pc(a_["P_H1_bias_subtracted"], 1)); M(f"nCS{tag}PBraw", pc(b_["P_H1_bias_subtracted"], 1)); M(f"nCS{tag}N", th(a_["n_local"]))
_cb = [csC[nm][k_] for _, nm in CB for k_ in ("P_H1", "P_H1_bias_subtracted")]; _cbr = [csR[nm][k_] for _, nm in CB for k_ in ("P_H1", "P_H1_bias_subtracted")]
M("nPbrightAllHi", pc(max(_cb + _pc), 0)); M("nPbrightAllRawHi", pc(max(_cbr + _pr), 0)); M("nPbrightCbLo", pc(min(csC[nm]["P_H1"] for _, nm in CB), 1)); M("nPbrightCbHi", pc(max(_cb), 1))
# reader 4, m4: a complement printed beside its part takes the rounding of the part (7.0 % and 93 %, not floor(92.97) = 92 %)
M("nPfaintAllLo", pc(1 - max(_cb + _pc), 0)); M("nPfaintAllRawLo", pc(1 - max(_cbr + _pr), 0)); M("nPfaintAllLoFloor", pc(np.floor(100 * (1 - max(_cb + _pc))) / 100, 0))      # the last: what the fourth draft printed
assert abs(float(MAC["nPfaintAllLo"].rstrip("\\%")) + float(MAC["nPbrightAllHi"].rstrip("\\%")) - 100) < 0.5 and abs(float(MAC["nPfaintAllRawLo"].rstrip("\\%")) + float(MAC["nPbrightAllRawHi"].rstrip("\\%")) - 100) < 0.5
M("nPbrightFacUp", f(max(_cb + _pc) / csC["adopted"]["P_H1"], 0)); M("nPbrightFacDown", f(csC["adopted"]["P_H1"] / min(_pc), 0))
assert max(_cb) > max(_pc) and max(_cbr) > max(_pr), "the text says: several unfavourable choices together give more than one or two"
_lm = V3c["cmd_sensitivity"]["local_mh"]; M("nCmdMHmed", sg(_lm["median_gspspec"], 2)); M("nCmdMHn", th(_lm["n_gspspec"]))
M("nCmdDcol", f(abs(V3c["cmd_sensitivity"]["target_dr4"]["bp_rp"] - cm["grid"][0]["colour0"]), 3)); M("nCmdDcolFac", f(csC["DR4 photometry of the target"]["factor"] / csC["adopted"]["factor"], 1))
_t4 = V3c["cmd_sensitivity"]["target_dr4"]; M("nCmdGdrThree", f(cm["grid"][0]["MG0"] + 5 * np.log10(1000.0 / alt["inputs"]["parallax_mas"]) - 5, 2)); M("nCmdColDrThree", f(cm["grid"][0]["colour0"], 3)); M("nCmdGdrFour", f(_t4["G"], 2)); M("nCmdColDrFour", f(_t4["bp_rp"], 3))
shx = R("dr4_night3_starhorse.json")["at_the_star"]["corr"]; M("nSHn", shx["n_matched"]); M("nSHmed", f(shx["A_G_starhorse_median"], 2)); M("nSHlo", f(shx["A_G_starhorse_q16"], 2)); M("nSHhi", f(shx["A_G_starhorse_q84"], 2)); M("nSHfrac", pc(shx["frac_starhorse_above_0p24"], 0)); M("nSHrank", f(shx["spearman"], 1))
assert abs(shx["A_G_gspphot_median_same_stars"] - xs_["A_G_median"]) < 0.01
_dx = open(f"{PROJ}/paper/data/irsa_dust_317801367.xml", encoding="utf-8").read()
_ebv = float(re.search(r"<refPixelValueSandF>\s*([0-9.]+)", _dx).group(1)); M("nDustEBV", f(_ebv, 3)); M("nDustAG", f(2.74 * _ebv, 2))   # A_G = 2.74 E(B-V) for an F star (Casagrande & VandenBerg 2018 coefficient)
assert abs(2.74 * _ebv - APX["ag_gspphot"]) < 0.05, "the text says: the star's own GSP-Phot extinction is close to that of the whole sightline"
# calibration with the adopted statistic (second referee round): mock pairs with independent and with same-rank colours; mocks with the extinction known, and mocks analysed with the target's prior although their true extinction is zero
ckn, cwr = cmdcal["known_extinction"], cmdcal["target_prior"]; assert abs(cmdcal["LR_target"] - cm["LR_by_prior"][EXN]) < 1e-9, "the calibration was not run for the adopted factor"
_pk = ("pairs_independent", "pairs_same_rank")
M("nCmdCalN", th(ckn["pairs_same_rank"]["n"])); M("nCmdCalPairLow", pc(max(ckn[k_]["frac_below_target"] for k_ in _pk), 1)); M("nCmdCalPairBelowOne", pc(ckn["pairs_same_rank"]["frac_below_1"], 0)); M("nCmdCalPairBelowOneInd", pc(ckn["pairs_independent"]["frac_below_1"], 0))
M("nCmdCalSingleAbove", pc(ckn["singles"]["frac_above_1"], 0)); M("nCmdCalSingleLow", pc(ckn["singles"]["frac_below_target"], 0))
M("nCmdCalWrongN", cwr["pairs_same_rank"]["n"]); M("nCmdCalWrongPairLow", pc(max(cwr[k_]["frac_below_target"] for k_ in _pk), 1)); M("nCmdCalWrongPairBelowOneLo", pc(min(cwr[k_]["frac_below_1"] for k_ in _pk), 0)); M("nCmdCalWrongPairBelowOneHi", pc(max(cwr[k_]["frac_below_1"] for k_ in _pk), 0))
M("nCmdCalWrongSingleLow", pc(cwr["singles"]["frac_below_target"], 0))
_c1o = R("dr4_night3_cmd_calibration_v1_independent_mocks_only.json"); M("nCmdCalPairBelowOneOld", pc(_c1o["pairs"]["frac_below"]["1.0"], 0))
assert max(ckn[k_]["frac_below_target"] for k_ in _pk) < 0.01 and max(cwr[k_]["frac_below_target"] for k_ in _pk) < 0.01 and abs(cm["LR_by_prior"][EXN] - 0.06) < 0.005, "the text says: fewer than 1 % of mock pairs fall below the target's ratio of 0.06"
po_ = V3c["prior_odds_H1"]; M("nBrightPriorOdds", f(po_[QF], 2)); M("nBrightPriorOddsFall", f(po_[QD], 2))
M("nBrightPriorOddsRaw", f(V3r["prior_odds_H1"][QF], 2)); M("nHoneLRtimeRaw", f(V3r["timing_nbody"]["H1"]["LR_vs_H0"], 2))
_o = V3r["prior_odds_H1"][QF] * V3r["timing_nbody"]["H1"]["LR_vs_H0"] * V3r["LR_data_H1"]["K_k_rho"] * csR["adopted"]["factor"]; assert abs(_o / (1 + _o) - csR["adopted"]["P_H1"]) < 2e-4, "the four printed factors of the uncorrected branch do not give its probability"
ph, phr = V3c["P_H1"], V3r["P_H1"]; kad = f"{QF} | {EXN}"; kbi = f"{QF} | {EXB}"; kun = f"{QF} | {EXU}"
assert abs(po_[QF] * tn["H1"]["LR_vs_H0"] * ld["K_k_rho"] * cm["LR_by_prior"][EXN] - ph[kad]["odds"]) < 1e-9
M("nBrightPostOdds", f(ph[kad]["odds"], 3)); M("nPbright", pc(ph[kad]["P_H1"], 1)); M("nPbrightB", pc(ph[kbi]["P_H1"], 1)); M("nPbrightUnk", pc(ph[kun]["P_H1"], 1)); M("nPbrightRaw", pc(phr[kad]["P_H1"], 1)); M("nPbrightRawB", pc(phr[kbi]["P_H1"], 1))
# the printed factors of Equation (eq:h1) must multiply to the printed odds
assert abs(float(MAC["nBrightPriorOdds"]) * float(MAC["nHoneLRtime"]) * float(MAC["nHoneLRdata"]) * float(MAC["nCmdLRnb"]) - float(MAC["nBrightPostOdds"])) < 0.0015, "Equation (eq:h1): the printed factors do not give the printed odds"
_nc = [v_["without_colour"] for d_ in (ph, phr) for v_ in d_.values()]; M("nPbrightNoCol", pc(ph[kad]["without_colour"], 0)); M("nPbrightNoColLo", pc(min(_nc), 0)); M("nPbrightNoColHi", pc(max(_nc), 0))
# least favourable: over both parallax branches, both mass-ratio laws and the priors on the extinction that rest on data (neighbours, with and without the bias) or on nothing (flat)
M("nPfaintRawHi", pc(1 - phr[kad]["P_H1"], 0)); M("nPfaint", pc(1 - ph[kad]["P_H1"], 0)); M("nPfaintNoCol", pc(1 - ph[kad]["without_colour"], 0)); M("nPbrightFall", pc(ph[f"{QD} | {EXN}"]["P_H1"], 1))
assert 0.985 <= 1 - ph[kad]["P_H1"] < 0.995, "the text says: about 99 % on the adopted branch"
_v3o = R("dr4_night3_alternatives_v3_density_not_diluted.json")["v3"]; _oc, _or = _v3o["corr"]["P_H1"], _v3o["raw"]["P_H1"]
M("nPbrightVthree", pc(_oc[kad]["P_H1"], 1)); M("nPbrightMaxVthree", pc(_or[kbi]["P_H1"], 1)); M("nPbrightNoColVthree", pc(_oc[kad]["without_colour"], 0)); M("nPbrightNoColHiVthree", pc(max(v_["without_colour"] for d_ in (_oc, _or) for v_ in d_.values()), 0))
_o2 = alt_v2["probabilities"]["bright_root"]; M("nPbrightOld", pc(_o2["P"], 1)); M("nLRampHoneOld", f(_o2["LR_amplitude"], 2)); M("nLRmrHoneOld", f(_o2["LR_mass_radius"], 2)); M("nLTLRHoneOld", f(_o2["LR_timing"], 2)); M("nBrightPriorOddsOld", f(_o2["prior_odds"], 2))
# H2 and H3
pr2 = alt["H2_pairs_consistent_with_astrometry"][0]; H2_, H3_ = alt["H2"], alt["H3"]; PF = alt["P_eclipses_on_F"]
M("nHtwoPrim", f(pr2["m1p"], 2)); M("nHtwoLight", pc(pr2["beta_G"], 0)); M("nHtwoLightRP", pc(pr2["beta_RP"], 0)); M("nHtwoKtrue", f(pr2["K1_pair"], 0))
M("nKpredHzero", f(V3c["joint_H0"]["K_pred_at_m"][0], 1)); M("nKpredHone", f(V3c["joint_H1"]["K_pred_at_m"][0], 1))
M("nKpredHtwo", f(H2_["K_pred"][0], 1)); M("nKpredHtwoErr", f(H2_["K_pred"][1], 1)); M("nLRampHtwo", f(H2_["LR_amplitude"], 2)); M("nKpredBlend", f(H3_["K_pred"][0], 1)); M("nKpredBlendErr", f(H3_["K_pred"][1], 1)); M("nLRampBlend", f(H3_["LR_amplitude"], 2))
_dg = H3_["delta_G_of_pair"]; M("nHthreeDGlo", f(_dg[0], 1)); M("nHthreeDGmed", f(_dg[1], 1)); M("nHthreeDGhi", f(_dg[2], 1))
M("nHthreeFound", pc(1 - H3_["escape_fraction"], 1)); M("nHthreeEsc", pc(H3_["escape_fraction"], 1)); M("nHthreeSep", f(H3_["hidden_true_sep_au"][1], 0)); M("nHthreeN", th(H3_["n"]))
M("nHtwoLRcol", f(H2_["cmd"]["LR_by_prior"][EXN], 2)); M("nHthreeLRcol", f(H3_["cmd"]["LR_by_prior"][EXN], 2))
M("nHaltColFactor", int(np.floor(1.0 / max(max(H2_["cmd"]["LR_by_prior"][k_], H3_["cmd"]["LR_by_prior"][k_]) for k_ in (EXN, EXB, EXU)))))
wc = PF[EXN]["without_colour"]; M("nPHtwo", pc(wc["P_H2"], 2)); M("nPHthree", pc(wc["P_H3"], 2)); M("nPnotF", pc(wc["P_H2"] + wc["P_H3"], 2)); M("nPonFnew", pc(np.floor(wc["P_on_F"] * 1000) / 1000, 1))
_h2l = alt["H2_light_conserving"]["roots"]; assert alt["H2_light_conserving"]["n_roots"] == 1 and abs(_h2l[0]["total_light_over_observed"] - 1) < 1e-6; _h2l = _h2l[0]
M("nHtwoExcess", f(H2_["excess_light_mag"], 2)); M("nHtwoLCm", f(_h2l["m1"], 2)); M("nHtwoLCmb", f(_h2l["m_b"], 2)); M("nHtwoLCother", f(_h2l["M_other"], 2)); M("nHtwoLClight", pc(_h2l["beta_G_pair"], 0))
M("nHtwoLCthird", pc(1 - _h2l["beta_RP_pair"], 0)); M("nHtwoLCprior", f(_h2l["prior_odds"], 2)); M("nHtwoLCtime", f(_h2l["LR_timing"], 2)); M("nHtwoLCdata", f(_h2l["LR_data"], 1)); M("nHtwoLCK", f(_h2l["LR_K_alone"], 1)); M("nHtwoLCP", pc(_h2l["P_without_colour"], 1))
_wk = _h2l["prior_odds"] * _h2l["LR_timing"] * _h2l["LR_K_alone"]; M("nHtwoLCPK", pc(_wk / (1 + _wk), 1)); assert _wk / (1 + _wk) < 0.012 and _h2l["P_without_colour"] < H2_["P_H2_mass_interval_prior_without_colour"], "the text says: with the light conserved H2 is no more probable than before"
M("nHaltColNoExtLo", int(np.floor(1.0 / max(H2_["cmd"]["LR_at_AG_0"], H3_["cmd"]["LR_at_AG_0"])))); M("nHaltColNoExtHi", int(np.ceil(1.0 / min(H2_["cmd"]["LR_at_AG_0"], H3_["cmd"]["LR_at_AG_0"]))))     # a range: lower end down, upper end up (3.1 and 4.7 -> "3 to 5")
M("nHtwoPriOddsMass", f(H2_["prior_odds_mass_interval"], 2)); M("nPHtwoMass", pc(H2_["P_H2_mass_interval_prior_without_colour"], 1)); M("nPHtwoMassCol", pc(H2_["P_H2_mass_interval_prior"][EXN], 2))
M("nPonFmass", pc(np.floor((1 - H2_["P_H2_mass_interval_prior_without_colour"] - wc["P_H3"]) * 100) / 100, 0)); assert 1 - H2_["P_H2_mass_interval_prior_without_colour"] - wc["P_H3"] > 0.99, "the text says: above 99 % with either prior"
_v1 = R("dr4_night3_alternatives_v1_generic_blend_for_H2.json"); M("nPHtwoOld", pc(_v1["probabilities"]["P_H2_upper"], 2)); M("nLRampHtwoOld", f(_v1["velocity_amplitude"]["LR_blend_vs_H0"], 2))
M("nPHtwoVtwo", pc(alt_v2["probabilities"]["P_H2_upper"], 2)); M("nLTLRHtwoOld", f(alt_v2["timing"]["hyp"][list(alt_v2["timing"]["hyp"].keys())[2]]["LR_vs_H0"], 2))
# helium white dwarf: Tauris & Savonije (1999) period-mass relation, M_WD = (P/b)^(1/a) + c, Pop I: a = 4.50, b = 1.2e5 d, c = 0.120
TSa, TSb, TSc = 4.50, 1.2e5, 0.120
M("nWDmassAtP", f((kep["P_d"] / TSb) ** (1 / TSa) + TSc, 2)); M("nWDperAtM", f(TSb * (float(MAC["nMB"]) - TSc) ** TSa, 0))
wd = mim["B_white_dwarf_uv"]["rows"]; M("nWDTlo", th(round(min(r_["T_excluded_above"] for r_ in wd), -3))); M("nWDThi", th(round(max(r_["T_excluded_above"] for r_ in wd), -3)))

# ------------------------------------------------------------------------------------------- 10. geometry and dynamics (exploratory)
im = pt["i_mut_min_deg"]; mq_ = im["min_q_87p65"]
M("nImutMin", f(im["i_in_87p65"], 1)); M("nImutMinAlt", f(im["i_in_92p35"], 1)); M("nImutMinLo", f(mq_[0], 0)); M("nImutMinHi", f(mq_[4], 0)); M("nImutMinErr", f((mq_[3] - mq_[1]) / 2, 1))
M("nPrecRate", f(pt["precession_rate_deg_per_yr_at_cos_imut_1"], 2))   # (nPrecPer is computed below from the adopted masses, Equation eq:pnode)
# the eclipse history: night3_cycle.py (drift read from the two calibrated joint fits, adopted masses); ranges are envelopes of the 68 % intervals of the cases
cys = cy3
nod = [cys[c_]["nodal_period_yr"] for c_ in cys]; fr = [cys[c_]["frac_eclipsing"] for c_ in cys]
M("nNodLo", th(round(min(x[0] for x in nod), -1))); M("nNodHi", th(round(max(x[2] for x in nod), -1))); M("nFracEclLo", pc(min(x[0] for x in fr), 0)); M("nFracEclHi", pc(max(x[2] for x in fr), 0))
M("nNodMedLo", th(round(min(x[1] for x in nod), -1))); M("nNodMedHi", th(round(max(x[1] for x in nod), -1)))
_cy1 = R("dr4_night3_cycle_summary_v1_window_fraction_typed_geometry.json"); _f1 = [_cy1[c_]["frac_eclipsing"] for c_ in _cy1]; _n1 = [_cy1[c_]["nodal_period_yr"] for c_ in _cy1]
M("nFracEclLoOld", pc(min(x[0] for x in _f1), 0)); M("nFracEclHiOld", pc(max(x[2] for x in _f1), 0)); M("nNodLoOld", th(round(min(x[0] for x in _n1), -1))); M("nNodHiOld", th(round(max(x[2] for x in _n1), -1)))
_fw = [cys[c_]["frac_eclipsing_window"] for c_ in cys]; assert max(x[2] for x in fr) < max(x[2] for x in _fw), "the text says: the share over whole cycles is smaller than over the fixed window"
for c_ in cys:      # the text says: the weight and the physical limits reject the stated share; no draw was lost for another reason
    for fam_ in cys[c_]["n_tried"]:
        assert cys[c_]["n_tried"][fam_] - cys[c_]["n_rejected_geometry"][fam_] == 40, (c_, fam_)
M("nCycOneOnly", sum(cys[c_]["n_one_cycle_only"] for c_ in cys)); M("nCycBeforeSixty", sum(cys[c_]["n_end_before_2060"] for c_ in cys)); M("nCycRejFrac", pc(sum(sum(cys[c_]["n_rejected_geometry"].values()) for c_ in cys) / sum(sum(cys[c_]["n_tried"].values()) for c_ in cys), 0))
_g = cys["joint_harm"]["inputs"]; M("nCycARsd", f(_g["geometry_sd"][0], 1)); M("nCycBsd", f(_g["geometry_sd"][1], 2)); M("nCycInfl", f(_g["inflation"], 1)); M("nCycInflPre", f(cys["joint_pre"]["inputs"]["inflation"], 1))
M("nTthirtyDrOld", f(sorted(_cy1["joint_harm"]["T14_2030_h"])[1], 2)); M("nTthirtyNdOld", f(sorted(_cy1["nodrift"]["T14_2030_h"])[1], 2)); M("nSeasEndEarliestOld", f(min(_cy1[c_]["season_end_min"] for c_ in _cy1), 0))
# fifth referee round (reader M1): the fourth draft printed max of the three 84th percentiles (0.007) after "does not exceed"; 186 of the 480 runs exceed it.
# A bound takes the extreme over the single runs and is rounded in the safe direction.
_eruns = [r_["e_in_max"] for c_ in ("joint_harm", "joint_pre", "nodrift") for fam_ in R(f"dr4_night3_cycle_part_{c_}.json")["rows"].values() for r_ in fam_]
_emax = max(_eruns); M("nEinMax", f(np.ceil(_emax * 1e4) / 1e4, 4)); M("nNcycle", sum(cys[c_]["n"] for c_ in cys)); assert len(_eruns) == int(MAC["nNcycle"]) and float(MAC["nEinMax"]) >= _emax and _emax < 0.01
M("nEinMaxOld", f(max(cys[c_]["e_in_max"][2] for c_ in cys), 3)); M("nEinAboveOld", sum(e_ > float(MAC["nEinMaxOld"]) for e_ in _eruns)); assert MAC["nEinMaxOld"] == "0.007" and "does not exceed 0.007" in re.sub(r"\s+", " ", open(f"{PROJ}/research/referee_reports/drafts/round5_fulltext.txt", encoding="utf-8").read())
# upper limit on the lengthening: one-sided 95 % limits of the two calibrated joint fits (night3_duration.py)
uH, uP = dur["modes"]["harm"]["upper_limit"]["95"], dur["modes"]["pre"]["upper_limit"]["95"]
_ulo = [v_["limit_min_per_yr"] for v_ in dp["upper_limit"].values()]; M("nDTlimLoOld", f(min(_ulo), 1)); M("nDTlimHiOld", f(max(_ulo), 1))     # the first draft's "95 %" limits, which were mean + 3 sd of two superseded slopes
M("nDTlimLo", f(uH["limit_min_per_yr"], 1)); M("nDTlimHi", f(uP["limit_min_per_yr"], 1)); M("nImutUpLo", f(uH["i_mut_prograde"][1], 0)); M("nImutUpHi", f(uP["i_mut_prograde"][1], 0))
M("nImutRetLo", f(min(uH["i_mut_retrograde"][0], uP["i_mut_retrograde"][0]), 0)); M("nImutRetHi", f(max(uH["i_mut_retrograde"][1], uP["i_mut_retrograde"][1]), 0))
kz = chk["D_kozai"]["runs"]; tcs = [v["t_contact_yr"] for v in kz.values() if v["t_contact_yr"]]
M("nKozaiLo", f(min(tcs), 0)); M("nKozaiHi", f(max(tcs), 0)); M("nKozaiEmaxSafe", f(kz["45"]["e_max_1200yr"], 2))
et = chk["E_etv"]; M("nDynETVfortyfive", f(et["perpendicular-ish, i_mut 45"]["dyn_half_range_min_8yr"], 1))
# duration trend
H_, P_ = uni["modes"]["harm"], uni["modes"]["pre"]
for tag, U in (("Harm", H_), ("Pre", P_)):
    bc = U["bdot_calibrated"]; M(f"nBdot{tag}", sg(bc[0], 4)); M(f"nBdot{tag}Err", f(bc[1], 4)); M(f"nBdot{tag}Z", f(abs(U["z_joint"]), 1))
    n_ = U["null"]["n"]; kk = int(round(U["null"]["frac_bdot_le_real"] * n_)); M(f"nBdot{tag}K", kk); MW(f"nBdot{tag}K", kk); assert tag != "Harm" or kk == 0, "the text says: none of the trains reaches it"; M(f"nBdot{tag}Rank", f((kk + 1) / (n_ + 1), 3))
    M(f"nBdot{tag}Inj", sg(U["drift"]["recovered_mean"], 4)); M(f"nBdot{tag}InjSD", f(U["drift"]["recovered_sd"], 4))
    s_ = U["single"]; M(f"nSlope{tag}", sg(s_["slope_min_per_yr"], 2)); M(f"nSlope{tag}Err", f(s_["sigma"], 2)); M(f"nSlope{tag}Z", f((s_["slope_min_per_yr"] - s_["null_slope_mean"]) / s_["null_slope_sd"], 1))
    M(f"nARfit{tag}", f(U["real"]["aR"], 1)); M(f"nBzero{tag}", f(U["real"]["b0"], 2))
M("nNtrain", H_["null"]["n"]); M("nNtrainEff", f(H_["null"]["n_effective"], 0)); M("nBdotInj", sg(H_["drift"]["injected"], 3)); M("nTrainPfloor", f(1 / (H_["null"]["n"] + 1), 2))
dH, dP = dur["modes"]["harm"], dur["modes"]["pre"]
M("nTrainPfloorEff", f(dH["rank_floor_independent"], 2)); M("nSlopeHarmCal", sg(dH["single_slope"]["calibrated"][0], 1)); M("nSlopeHarmCalErr", f(dH["single_slope"]["calibrated"][1], 1)); M("nSlopePreCal", sg(dP["single_slope"]["calibrated"][0], 1)); M("nSlopePreCalErr", f(dP["single_slope"]["calibrated"][1], 1))
assert abs(dH["single_slope"]["z"] - float(MAC["nSlopeHarmZ"])) < 0.06 and abs(dP["single_slope"]["z"] - float(MAC["nSlopePreZ"])) < 0.06
M("nBdotHarmZraw", f(dH["joint"]["z_without_subtracting_train_mean"], 1)); M("nBdotPreZraw", f(dP["joint"]["z_without_subtracting_train_mean"], 1)); M("nScatterUnc", pc(dH["joint"]["scatter_fractional_uncertainty"], 0))
M("nBdotHarmZlo", f(dH["joint"]["z_range_from_scatter_uncertainty"][0], 1)); M("nBdotHarmZhi", f(dH["joint"]["z_range_from_scatter_uncertainty"][1], 1)); M("nBdotPreZlo", f(dP["joint"]["z_range_from_scatter_uncertainty"][0], 1)); M("nBdotPreZhi", f(dP["joint"]["z_range_from_scatter_uncertainty"][1], 1))
po = dp["posterior"]
k1_, k2_ = "isotropic | uniform raw pixels, joint fit, spots fitted with the transit", "isotropic | uniform raw pixels, joint fit, spot model subtracted first"
k3_, k4_ = k1_.replace("isotropic", "aligned-favouring"), k2_.replace("isotropic", "aligned-favouring")
_sl = sorted([po[k1_]["obs"][0], po[k2_]["obs"][0]]); M("nSlopeLoR", int(round(_sl[0]))); M("nSlopeHiR", int(round(_sl[1]))); assert _sl[0] > 0 and int(round(_sl[0])) < int(round(_sl[1]))       # the abstract: "3-4 minutes per year"
M("nSlopeJointHarm", sg(po[k1_]["obs"][0], 1)); M("nSlopeJointHarmErr", f(po[k1_]["obs"][1], 1)); M("nSlopeJointPre", sg(po[k2_]["obs"][0], 1)); M("nSlopeJointPreErr", f(po[k2_]["obs"][1], 1))
M("nPlenHarm", pc(min(po[k1_]["P_lengthening"], po[k3_]["P_lengthening"]), 0)); M("nPlenPre", pc(min(po[k2_]["P_lengthening"], po[k4_]["P_lengthening"]), 0)); M("nPlenPreHi", pc(max(po[k2_]["P_lengthening"], po[k4_]["P_lengthening"]), 0))
M("nPshortHarm", pc(max(po[k1_]["P_shortening"], po[k3_]["P_shortening"]), 2)); M("nPshortPre", pc(max(po[k2_]["P_shortening"], po[k4_]["P_shortening"]), 0)); M("nDriftThresh", f(dp["threshold_min_per_yr"], 1))
ra, gr_ = po["isotropic | referee: raw aperture"]["obs"], po["isotropic | referee: raw grown aperture (most hostile)"]["obs"]
M("nSlopeRaw", sg(ra[0], 2)); M("nSlopeRawErr", f(ra[1], 2)); M("nSlopeGrown", sg(gr_[0], 2)); M("nSlopeGrownErr", f(gr_[1], 2))
M("nSlopeStored", sg(tdv["trend_all"]["slope_min_per_yr"], 2)); M("nSlopeStoredErr", f(tdv["trend_all"]["sigma_min_per_yr"], 2)); M("nDTdb", f(abs(tdv["dT14_db_min"]), 0))
M("nTearly", f(dH["mean_early_h"], 2)); M("nTlate", f(dH["mean_late_h"], 2)); M("nTearlyN", dH["n_early"]); M("nTlateN", dH["n_late"])       # same reduction as the slope and Figure fig:tdv(a)
T17, B17 = gt3["modes"]["T14_2017_h_q"], gt3["modes"]["b_2017_q"]
M("nGTdur", f(T17[2], 2)); M("nGTdurLo", f(T17[1], 2)); M("nGTdurHi", f(T17[3], 2)); M("nGTb", f(B17[2], 2)); M("nGTbLo", f(B17[1], 2)); M("nGTbHi", f(B17[3], 2))
_tc = sorted([gH["T14_const_h"][1], gP["T14_const_h"][1]]); M("nGTdurConstLo", f(_tc[0], 2)); M("nGTdurConstHi", f(_tc[1], 2)); _td = sorted([gH["T14_drift_2017_h"][1], gP["T14_drift_2017_h"][1]]); M("nGTdurDriftLo", f(_td[0], 2)); M("nGTdurDriftHi", f(_td[1], 2))
_la = sorted([gH["LR_averaged"], gP["LR_averaged"]]); M("nGToddsAvgLo", f(_la[0], 1)); M("nGToddsAvgHi", f(_la[1], 1)); M("nGToddsLo", f(gt3["LR_range_own_errors"][0], 1)); M("nGToddsHi", f(gt3["LR_range_own_errors"][1], 1))
_gv = gt3["variants"]; _l3 = sorted(_gv["every epoch with the scatter of its band (version 3)"][m_]["LR_averaged"] for m_ in ("harm", "pre")); M("nGToddsTypLo", f(_l3[0], 1)); M("nGToddsTypHi", f(_l3[1], 1))
_l7 = sorted(_gv["egress G point from the seven CCDs that agree"][m_]["LR_averaged"] for m_ in ("harm", "pre")); M("nGToddsSevenLo", f(_l7[0], 1)); M("nGToddsSevenHi", f(_l7[1], 1))
_l0 = sorted(_gv["without the egress G point"][m_]["LR_averaged"] for m_ in ("harm", "pre")); M("nGToddsNoEgLo", f(_l0[0], 1)); M("nGToddsNoEgHi", f(_l0[1], 1))
_lv = sorted(gtV3["modes"][m_]["LR_averaged"] for m_ in ("harm", "pre")); M("nGToddsVthreeLo", f(_lv[0], 1)); M("nGToddsVthreeHi", f(_lv[1], 1)); assert abs(_lv[0] - _l3[0]) < 0.05 and abs(_lv[1] - _l3[1]) < 0.05, "the variant with the errors of version 3 must reproduce version 3"
_t3 = gtV3["modes"]["T14_2017_h_q"]; M("nGTdurVthree", f(_t3[2], 2)); M("nGTdurVthreeLo", f(_t3[1], 2)); M("nGTdurVthreeHi", f(_t3[3], 2))
M("nGTtref", f(jcov["modes"]["harm"]["t_ref"], 1)); M("nGTegressTrendOld", sg(gt["pred_egress_mmag_at_trend"], 1)); M("nGToddsOld", f(np.exp(gt["dlnL_at_trend_prediction"] - gt["dlnL_if_no_change"]), 1))
M("nGToddsVtwo", f(gt2["modes"]["harm"]["LR_trend_vs_nochange"], 1)); M("nGToddsVtwoAvg", f(gt2["modes"]["harm"]["LR_trend_vs_nochange_averaged"], 1)); M("nGTltRelVtwo", f(gt2["ltte_rel_min"], 1))
assert 0.95 < gt3["LR_range_own_errors"][0] and gt3["LR_range_own_errors"][1] < 3.0 and _la[1] < 2.0, "the text says: with its own error the Gaia point does not distinguish the two cases (ratios between 1 and 2.5)"
dr_, nd_ = cys["joint_harm"], cys["nodrift"]; dq_ = cys["joint_pre"]
for tag, c_ in (("Dr", dr_), ("Nd", nd_)):
    M(f"nSeasStart{tag}", f(c_["season_start"][1], 0)); M(f"nSeasStart{tag}Lo", f(c_["season_start"][0], 0)); M(f"nSeasStart{tag}Hi", f(c_["season_start"][2], 0))
    M(f"nSeasEnd{tag}", f(c_["season_end"][1], 0)); M(f"nSeasEnd{tag}Lo", f(c_["season_end"][0], 0)); M(f"nSeasEnd{tag}Hi", f(c_["season_end"][2], 0)); M(f"nSeasEndMin{tag}", f(c_["season_end_min"], 0))
    M(f"nBthirty{tag}", f(c_["b_2030"][1], 2)); M(f"nBthirty{tag}Lo", f(c_["b_2030"][0], 2)); M(f"nBthirty{tag}Hi", f(c_["b_2030"][2], 2))
    t30 = sorted(c_["T14_2030_h"]); t40 = sorted(c_["T14_2040_h"])
    M(f"nOpenEnd{tag}", pc(c_["open_end"], 0))
    M(f"nTthirty{tag}", f(t30[1], 2)); M(f"nTthirty{tag}Lo", f(t30[0], 2)); M(f"nTthirty{tag}Hi", f(t30[2], 2)); M(f"nTforty{tag}", f(t40[1], 2)); M(f"nPnoNinety{tag}", pc(c_["P_no_eclipse_in_1990"], 0))
M("nSeasEndAllLo", int(np.floor(min(cys[c_]["season_end"][0] for c_ in cys) / 10) * 10)); M("nSeasEndAllHi", int(np.ceil(max(cys[c_]["season_end"][2] for c_ in cys) / 10) * 10))      # envelope of the 68 % intervals, rounded outwards
M("nSeasEndEarliest", int(np.floor(min(cys[c_]["season_end_min"] for c_ in cys))));      # "none ends before": rounded down (third referee round; it was rounded to the nearest year)
_cyA = [r_ for fam_ in R("dr4_night3_cycle.json")["cases"].values() for rr_ in fam_.values() for r_ in rr_]; assert len(_cyA) == 480
M("nFracEclAllLo", pc(np.floor(100 * min(r_["frac_eclipsing"] for r_ in _cyA)) / 100, 0)); M("nFracEclAllHi", pc(np.ceil(100 * max(r_["frac_eclipsing"] for r_ in _cyA)) / 100, 0))
M("nNodAllLo", th(np.floor(min(r_["nodal_period_yr"] for r_ in _cyA) / 10) * 10)); M("nNodAllHi", th(np.ceil(max(r_["nodal_period_yr"] for r_ in _cyA) / 10) * 10))
M("nNdBdotSD", f(cys["nodrift"]["drift"][1], 3)); assert cys["nodrift"]["drift"][0] == 0.0
M("nTdiffThirty", f((sorted(dr_["T14_2030_h"])[1] - sorted(nd_["T14_2030_h"])[1]) * 60, 0))
M("nSeasEndDq", f(dq_["season_end"][1], 0)); M("nSeasEndDqLo", f(dq_["season_end"][0], 0)); M("nSeasEndDqHi", f(dq_["season_end"][2], 0)); M("nSeasStartDq", f(dq_["season_start"][1], 0))
M("nSeasStartLatest", f(max(cys[c_]["season_start_max"] for c_ in cys), 0)); assert max(cys[c_]["season_start_max"] for c_ in cys) < 2017.86, "an integration starts the eclipses after the transit that Gaia saw in 2017"

# ------------------------------------------------------------------------------------------- 11. fourth body and planets (exploratory)
ml = acc["mass_limit_95"]; rr = np.array(ml["r_au"]); mm = np.array(ml["m4_Msun"])
M("nAccLim", f(acc["upper95_mas_yr2"], 3)); M("nAccChi", f(acc["chi2_2dof"], 1)); M("nAccMten", f(float(np.interp(10, rr, mm)), 2)); M("nAccMtwenty", f(float(np.interp(20, rr, mm)), 2)); M("nAccMthirty", f(float(np.interp(30, rr, mm)), 1))
M("nWidP", f(wid["real"]["p"], 2)); wl = wid["limit"]; M("nWidDGthirty", f(float(np.interp(30, wl["sep_au"], wl["delta_G"])), 1)); M("nWidDGsixty", f(float(np.interp(59, wl["sep_au"], wl["delta_G"])), 1))
M("nImgN", img["AF"]["n_good"]); M("nImgNsm", img["SM"]["n_good"]); L4 = syn["fourth_star_image_limits"]; s4 = np.array([x["sep_au"] for x in L4]); m4 = np.array([x["mass_limit_Msun"] for x in L4]); d4 = np.array([x["delta_G"] for x in L4]); o4 = np.argsort(s4)
M("nImgMninety", f(float(np.interp(89, s4[o4], m4[o4])), 2)); M("nImgMtwoh", f(float(np.interp(190, s4[o4], m4[o4])), 2)); M("nImgSepLo", f(s4.min(), 0)); M("nImgSepHi", th(round(s4.max(), -1))); M("nImgDGninety", f(float(np.interp(89, s4[o4], d4[o4])), 1))
M("nImgMfar", f(float(np.median(m4[o4][s4[o4] > 250])), 2))
_f4v1 = R("dr4_night3_fourth_v1_extinction_0p24.json"); assert abs(_f4v1["flat"]["completeness"] - f4["completeness"]) < 1e-9 and abs(f4b["flat"]["completeness"] - f4["completeness"]) < 0.005
M("nFourthLoOld", pc(f4["P_hidden_fourth_star_prior_0.15"], 1)); M("nFourthHiOld", pc(f4["P_hidden_fourth_star_prior_0.25"], 1))
_phv = [_f4v1[l_]["P_hidden"][p_] for l_ in ("flat", "falling", "imf") for p_ in ("0.15", "0.38")]; M("nFourthLoVone", pc(min(_phv), 0)); M("nFourthHiVone", pc(max(_phv), 0))      # the range of the correction of item "fourth star", frozen
M("nFourthCompl", pc(f4b["flat"]["completeness"], 0)); M("nFourthComplFall", pc(f4b["falling"]["completeness"], 0)); M("nFourthComplImf", pc(f4b["imf"]["completeness"], 0)); M("nFourthN", th(f4["n"]))
_ph = [f4b[l_]["P_hidden"][p_] for l_ in ("flat", "falling", "imf") for p_ in ("0.15", str(5 / 13))]; M("nFourthLo", pc(min(_ph), 0)); M("nFourthHi", pc(max(_ph), 0)); M("nFourthFracHi", pc(5 / 13, 0))   # Tokovinin (2014): 8:4:1 for 3, 4, 5 components
M("nImgMfarLo", f(float(m4[o4][s4[o4] > 250].min()), 2)); M("nImgMfarHi", f(float(m4[o4][s4[o4] > 250].max()), 2))
ci = Table.read(f"{LIVE}/controls_ipd.ecsv")                          # share of control stars with a larger image-asymmetry statistic than the target
M("nIpdCtl", pc(float(np.mean(np.array(ci["ipd_gof_harmonic_amplitude"], float) >= ASA["ipd_gof_harmonic_amplitude"])), 1)); M("nIpdAmp", f(ASA["ipd_gof_harmonic_amplitude"], 2))
cs_ = Table.read(f"{LIVE}/controls_spurious.ecsv"); sc = [c for c in cs_.colnames if c.endswith("scanangle_sig24")][0]
v_ = np.array(cs_[sc].filled(np.nan) if hasattr(cs_[sc], "filled") else cs_[sc], float); v_ = v_[np.isfinite(v_)]
M("nScanCtl", pc(float(np.mean(v_ >= SPU["phot_g_scanangle_sig24"])), 0)); M("nScanSig", f(SPU["phot_g_scanangle_sig24"], 1)); M("nRotP", f(ROTT["best_rotation_period"], 1)); M("nRotFapAfter", f(rot["P=32.61"]["fap_after"], 2)); M("nRotFapRaw", f(rot["P=32.61"]["fap_raw"], 3))
sa, sb_, sc_ = pl["summary"]["A"], pl["summary"]["B"], pl["summary"]["C"]; hw = pl["holman_wiegert_1999"]
M("nStabAin", f(sa["widest_stable_run"][0], 2)); M("nStabAout", f(sa["widest_stable_run"][1], 2)); M("nStabBout", f(sb_["widest_stable_run"][1], 2)); M("nStabCin", f(sc_["widest_stable_run"][0], 1)); M("nStabN", sa["n"] + sb_["n"] + sc_["n"])
# survivors outside the unbroken runs (second referee round: the text said that everything between the runs is cleared)
_sa = sorted(sa["survivors_a"]); _xa = [x for x in _sa if x > sa["widest_stable_run"][1] + 1e-9]; _sc = sorted(sc_["survivors_a"]); _xc = [x for x in _sc if x < sc_["widest_stable_run"][0] - 1e-9]
assert len(_xa) == 0, "the text says: around the inner pair the survivors form one unbroken run (with the masses of the first solution three more lay beyond a gap)"
M("nStabCextraN", len(_xc)); MW("nStabCextraN", len(_xc)); M("nStabCextraLo", f(min(_xc), 1)); M("nStabCextraHi", f(max(_xc), 1))
M("nStabYr", th(pl["T_END_yr"])); M("nStabOrbits", th(round(pl["n_outer_orbits"], -1))); M("nHWa", f(hw["P_inner_pair_au"], 2)); M("nHWb", f(hw["S_inner_pair_au"], 2)); M("nHWc", f(hw["S_tertiary_au"], 2)); M("nHWd", f(hw["P_triple_au"], 1)); M("nStabImut", f(pl["i_mut_deg"], 0))
Pk = lambda a_, M_: 365.25 * np.sqrt(a_ ** 3 / M_)
_MinS = MAS["inputs"]["M_star"][0] + MAS["M_Ab"][2]; assert abs(_MinS - 1.352) < 0.002      # mass of the inner pair (a typed, rounded value of the first solution until the check of the masses, 2026-12-05)
M("nStabPin", f(Pk(sa["widest_stable_run"][0], _MinS), 0)); M("nStabPout", f(Pk(sa["widest_stable_run"][1], _MinS), 0)); M("nUnstabPmax", f(Pk(hw["P_inner_pair_au"], _MinS), 0))
_tlz = sorted((p_["t_lost"], p_["zone"], p_["a0"]) for p_ in pl["particles"] if p_["t_lost"] is not None); assert _tlz[-1][1] == "C" and _tlz[-1][0] > 0.8 * pl["T_END_yr"], "the text says: the last loss comes near the end of the run"
M("nStabLostLastA", f(_tlz[-1][2], 1)); assert abs(pl["a_in_au"] - MAS["a_in_au"][2]) < 2e-4, "the integration and the table of masses differ in the size of the inner orbit"
Teq = lambda a_: 278.3 * (hc["L_star"][2]) ** 0.25 / np.sqrt(a_)
M("nStabTin", int(round(Teq(sa["widest_stable_run"][0]), -1))); M("nStabTout", int(round(Teq(sa["widest_stable_run"][1]), -1))); M("nHZau", f(np.sqrt(hc["L_star"][2]), 1))

# ------------------------------------------------------------------------------------------- 11b. other photometry
bm = R("beaming_test_317801367.json"); M("nBeamExp", f(bm["A_beam_expected_star_ppm"], 0)); M("nBeamNull", th(round(bm["null_sd_ppm"], -1))); M("nBeamZ", f(bm["z_emp"], 1))
import pandas as pd
kk_, bb_ = fit["k"][1], fit["b"][1]; T14h = fit["T14_h"][1]; T23h = T14h * np.sqrt((1 - kk_) ** 2 - bb_ ** 2) / np.sqrt((1 + kk_) ** 2 - bb_ ** 2)
for band in ("r", "g"):                              # ZTF light curves (IRSA), public data release; HJD is within about a minute of BJD_TDB
    z = pd.read_csv(f"{PROJ}/paper/data/ztf_{band}.csv", comment="#"); z = z[z["catflags"] == 0]
    dt = ((z["hjd"].values - float(v3["nTzero"])) / float(v3["nPval"]) + 0.5) % 1.0 - 0.5; dt = dt * float(v3["nPval"]) * 24.0
    inn = np.abs(dt) < T23h / 2; out_ = np.abs(dt) > T14h / 2 + 0.5; mo = z["mag"].values[out_]
    # scatter of the points outside transit: the standard deviation, which is larger than the MAD-based value here (11.9 against
    # 10.2 mmag in both bands) and is the one the working log quotes; each file holds two ZTF object ids, whose offsets it includes
    sd_ = float(np.std(mo, ddof=1)); assert sd_ >= 1.4826 * np.median(np.abs(mo - np.median(mo)))
    M(f"nZtfN{band}", int(inn.sum())); MW(f"nZtfN{band}", int(inn.sum())); M(f"nZtfNall{band}", int(len(z))); M(f"nZtfD{band}", f(1e3 * (z["mag"].values[inn].mean() - np.median(mo)), 0)); M(f"nZtfE{band}", f(1e3 * sd_ / np.sqrt(max(inn.sum(), 1)), 0))
M("nTflat", f(T23h, 2))

# ------------------------------------------------------------------------------------------- 11c. numbers quoted in the prose
M("nKbias", f(cj["K"] - G1["gaia_pipeline"]["corr_1.349"]["K_fixed"][0], 1)); assert abs(rva["frozen_model_bias"]["K_parabola_on_data"][0] - cj["K"]) < 0.01
brk = R("dr4_night2_rvs_spectra_v1_BROKEN_selftemplate.json")["K_fits"]["all_measured"]["K_joint"]; M("nKbroken", f(brk[0], 1))
M("nMassEcc", pc(1 - np.sqrt(1 - 0.2 ** 2), 0))                                  # K is proportional to M sin i / sqrt(1 - e^2)
AUD = 1731.4568                                                                  # 1 au per day in km/s
si_ = np.sin(np.radians(kep["i_deg"]))
M("nKoutBright", f(2 * np.pi * rb_["a_pair_au"] * si_ / kep["P_d"] * AUD, 0)); M("nSepBright", f(2 * np.pi * rb_["a_rel"] * si_ / kep["P_d"] * AUD, 0))
M("nDTdbHund", f(abs(tdv["dT14_db_min"]) / 100, 1)); M("nCoplanarSigma", f((fit["inc_deg"][1] - iq[2]) / ((iq[3] - iq[1]) / 2), 0))
M("nHtwoSec", f(pr2["Mc"] - pr2["m1p"], 2)); M("nHtwoKone", f(pr2["K1_pair"], 0))
tl_ = np.array([x["t_lost"] for x in pl["particles"] if x["t_lost"] is not None], float)
M("nStabNlost", len(tl_)); M("nStabLostMed", f(np.median(tl_), 0)); M("nStabLostMax", th(round(tl_.max(), -1))); M("nStabNlate", int((tl_ > 1000).sum()))
M("nGTBPsd", f(D["BP"]["oot_robust_sd_mmag"], 1)); M("nGTRPsd", f(D["RP"]["oot_robust_sd_mmag"], 1))
cone = Table.read(f"{LIVE}/cone30.ecsv"); cone.sort("sep"); md = cone[1]; assert abs(float(md["parallax"]) - 15.0) < 0.1, "second source of the cone is not the red dwarf"
sim = R("dr4_night3_simbad.json"); assert len(sim["rows"]) == 1 and sim["rows"][0][1] == "X" and len(sim["positive_control"]) == 1, "the text says: one SIMBAD entry within 30 arcsec, an X-ray source"
from astropy.coordinates import SkyCoord as _SC
import astropy.units as _u
_x = _SC(sim["rows"][0][2] * _u.deg, sim["rows"][0][3] * _u.deg); _sF = _x.separation(_SC(float(cone[0]["ra"]) * _u.deg, float(cone[0]["dec"]) * _u.deg)).arcsec; _sM = _x.separation(_SC(float(md["ra"]) * _u.deg, float(md["dec"]) * _u.deg)).arcsec
assert abs(_sF - sim["rows"][0][4]) < 1.0, (_sF, sim["rows"][0][4])
M("nXrayName", sim["rows"][0][0].replace("-", "$-$")); M("nXraySepF", f(_sF, 0)); M("nXraySepMd", f(_sM, 0))
M("nMdG", f(float(md["phot_g_mean_mag"]), 2)); M("nMdPlx", f(float(md["parallax"]), 2)); M("nMdDist", f(1000.0 / float(md["parallax"]), 1)); M("nMdSep", f(float(md["sep"]), 1))
M("nMbPipeRelErr", pc(float(MAC["nMbPipeErr"]) / float(MAC["nMbPipe"]), 0))
# ------------------------------------------------------------------------------------------- second referee round: small additions
_p3 = R("dr4_night3_rv_perm3.json"); _sz = _p3["size_under_null"]["schemes"]
M("nPermThreeSize", pc(_sz["errors stay"]["frac_p_below_0p05"], 1)); M("nPermSizeLo", pc(min(_sz[k_]["frac_p_below_0p05"] for k_ in ("velocity and error together", "standardised residuals")), 1))
M("nPermSizeHi", pc(max(_sz[k_]["frac_p_below_0p05"] for k_ in ("velocity and error together", "standardised residuals")), 1)); M("nPermSizeN", th(_p3["size_under_null"]["n_data_sets"]))
assert _sz["errors stay"]["frac_p_below_0p05"] < 0.03 and abs(_sz["standardised residuals"]["frac_p_below_0p05"] - 0.05) < 0.015, "the text says: the third scheme errs on the cautious side, the other two have the right size"
M("nPermThreeN", _p3["n_ge"]); M("nPermThreeTot", th(_p3["n"])); M("nPermThreeP", sci(_p3["p"], 0)); assert _p3["catalogue_orbit_flags"]["rv_used"] == "1" and abs(_p3["K"] - rva["K"]) < 0.02
M("nOmOutAsc", f((kep["Omega_deg"] + 180.0) % 360.0, 1)); assert rva["S_free"][0] < 0, "the text says: the velocities select the node opposite to the one the astrometric fit returns"
_oc = E["prior"]["outcomes"]; _k = {k_.split(" (")[0].split(",")[0]: v_ for k_, v_ in _oc.items()}
_tr = [v_ for k_, v_ in _oc.items() if k_.startswith("triple star")][0]; _bi = [v_ for k_, v_ in _oc.items() if k_.startswith("binary star")][0]
_gpo = [v_ for k_, v_ in _oc.items() if k_.startswith("giant planet + outer")][0]; _gpn = [v_ for k_, v_ in _oc.items() if k_.startswith("giant planet, no outer")][0]
M("nPriCompStar", pc(_tr / (_tr + _bi), 0)); M("nPriCompPlanet", pc(_gpo / (_gpo + _gpn), 0))
_pl = float(MAC["nOldPrealLo"]); assert 0.1 < _pl < 0.5, "the lowest prior that the first analysis considered"; _dr, _da = E["assumptions"]["P_det_real"], E["assumptions"]["P_det_artefact"]
M("nPostAstroLowPrior", pc(_pl * _dr / (_pl * _dr + (1 - _pl) * _da), 0)); M("nPostAstroLowPriorWorst", pc(_pl * _dr / (_pl * _dr + (1 - _pl) * 0.2), 0)); assert "0.2" in E["sensitivity_P_det_artefact"]
assert abs(E["prior"]["P_real"] * _dr / (E["prior"]["P_real"] * _dr + (1 - E["prior"]["P_real"]) * _da) - E["astrometry_only"]["P_real"]) < 1e-6, "the astrometry-only probability is not the simple Bayes update the text describes"

# ------------------------------------------------------------------------------------------- software versions (second referee round)
import importlib.metadata as _md, glob as _glob
_sv = {p_: _md.version(p_) for p_ in ("numpy", "scipy", "astropy", "astroquery", "batman-package", "emcee", "rebound", "lightkurve", "wotan", "matplotlib", "pandas", "pyvo", "tess-point", "dynesty", "triceratops")}
for _n, _p in (("Numpy", "numpy"), ("Scipy", "scipy"), ("Astropy", "astropy"), ("Astroquery", "astroquery"), ("Batman", "batman-package"), ("Emcee", "emcee"), ("Rebound", "rebound"), ("Lightkurve", "lightkurve"), ("Wotan", "wotan"),
               ("Matplotlib", "matplotlib"), ("Pandas", "pandas"), ("Pyvo", "pyvo"), ("TessPoint", "tess-point"), ("Dynesty", "dynesty")):
    M(f"nV{_n}", _sv[_p].split(".post")[0])
assert _sv["triceratops"] == "1.1.0", "the text says TRICERATOPS 1.1.0"
M("nVPython", ".".join(str(x) for x in sys.version_info[:2]))
_tv = _glob.glob("C:/Users/tugsat/AppData/Local/exo-hunt/.venv/Lib/site-packages/torch-*.dist-info"); assert len(_tv) == 1, _tv     # the search of Section 2.1 ran in a second environment
M("nVTorch", os.path.basename(_tv[0]).split("-")[1].split("+")[0])

# ------------------------------------------------------------------------------------------- residuals before ingress and the depth (second and third referee rounds)
_fr, _pi, _dk, _en, _rf = R("dr4_night3_fit_residuals.json"), R("dr4_night3_preingress.json"), R("dr4_night3_depth_check.json"), R("dr4_night3_excess_null.json"), R("dr4_night3_refit_modulation.json")
M("nPreIngFlat", f(_fr["pre_ingress_mean_ppm"] / 1e3, 1)); M("nPreIngFlatPct", pc(_pi["flattened_fit_fraction_of_depth"], 0)); M("nPreIngWin", f(_fr["window_h"], 1)); M("nPreIngPostFlat", sg(_fr["post_egress_mean_ppm"] / 1e3, 1))
_np = sum(v_["mean_ppm"] > 0 for v_ in _fr["per_transit"].values()); assert len(_fr["per_transit"]) == 8; MW("nPreIngFlatNpos", _np)
for _tg, _md in (("Harm", "harm"), ("Pre", "pre")):
    _su = _pi["modes"][_md]["summary"]; _s2, _sf, _sa, _sp = _su["2-min sectors"]["pre"], _su["200-s sectors"]["pre"], _su["all"]["pre"], _su["200-s sectors"]["post"]
    M(f"nPreIng{_tg}", sg(100 * _s2["mean_corrected"], 0)); M(f"nPreIng{_tg}Err", f(100 * _s2["sem_corrected"], 0)); M(f"nPreIngFFI{_tg}", sg(100 * _sf["mean_corrected"], 0)); M(f"nPreIngFFI{_tg}Err", f(100 * _sf["sem_corrected"], 0))
    M(f"nPreIngAtt{_tg}", f(_s2["mean_attenuation"], 1)); assert _s2["n"] == 8 and _sf["n"] == 10 and _sa["n"] == 18 and _sp["n"] == 10
    M(f"nPreIngAll{_tg}", sg(100 * _sa["mean_corrected"], 0)); M(f"nPreIngAll{_tg}Err", f(100 * _sa["sem_corrected"], 0)); M(f"nPostFFI{_tg}", sg(100 * _sp["mean_corrected"], 0)); M(f"nPostFFI{_tg}Err", f(100 * _sp["sem_corrected"], 0)); MW(f"nPostFFI{_tg}Npos", _sp["n_positive"])
    # the same statistics against trains of copies at other orbital phases (night3_excess_null.py); the raw means of the two scripts must agree
    _st = _en["unflattened"][_md]["stats"]; assert abs(_st["2-min sectors|pre"]["real"] - _s2["mean"]) < 1e-9 and abs(_st["200-s sectors|post"]["real"] - _sp["mean"]) < 1e-9
    M(f"nPreIng{_tg}Z", f(_st["2-min sectors|pre"]["z"], 1)); M(f"nPostFFI{_tg}Z", f(_st["200-s sectors|post"]["z"], 1)); M(f"nPreIngAll{_tg}Z", f(abs(_st["all|pre"]["z"]), 1))
    _m = _dk["modes"][_md]; M(f"nDepChk{_tg}", f(_m["corrected"], 2)); M(f"nDepChk{_tg}Err", f(_m["corrected_err"], 2)); M(f"nDepChk{_tg}ErrReal", f(_m["corrected_err_from_real_scatter"], 2)); M(f"nDepRec{_tg}", f(_m["recovery"], 2)); M(f"nDepRaw{_tg}", f(_m["real_over_adopted_mean"], 2))
    # refit with k, b and a/R* free and the modulation in the model (night3_refit_modulation.py); bias measured with injected copies removed
    _r = _rf["summary"][_md]; _c = _rf["modes"][_md]
    M(f"nRefK{_tg}", f(_r["k"], 3)); M(f"nRefK{_tg}Err", f(_r["k_sd"], 3)); M(f"nRefT{_tg}", f(_r["T14_h"], 2)); M(f"nRefT{_tg}Err", f(_r["T14_sd"], 2)); M(f"nRefAR{_tg}", f(_r["aR"], 1)); M(f"nRefAR{_tg}Err", f(_r["aR_sd"], 1))
    M(f"nRefB{_tg}", f(_r["b"], 2)); M(f"nRefB{_tg}Err", f(_r["b_sd"], 2)); M(f"nRefZK{_tg}", f(abs(_r["z_k"]), 1)); M(f"nRefZT{_tg}", f(abs(_r["z_T14"]), 1)); M(f"nRefNtr{_tg}", _c["n_trains_used"])
    M(f"nRefBiasK{_tg}", pc(abs(_r["bias_k_fraction"]), 0)); M(f"nRefBiasT{_tg}", f(abs(_r["bias_T14_min"]), 0)); assert _r["bias_k_fraction"] < 0 and _r["bias_T14_min"] < 0 and _r["z_k"] > 0 and _r["z_T14"] > 0, "the text says: the method returns k and the duration too small, and both refits lie above the adopted fit"
assert abs(_pi["half_T14_h"] * 2 - fit["T14_h"][1]) < 0.02 and _dk["modes"]["harm"]["n_copies"] == _dk["modes"]["pre"]["n_copies"]
M("nDepChkN", _dk["modes"]["harm"]["n_copies"]); M("nDepSysPct", pc(_dk["summary"]["depth_uncertainty_fraction"], 0)); M("nKchkPct", pc(_dk["summary"]["k_uncertainty_fraction"], 0))
M("nDepSecLo", f(_dk["summary"]["sector_corrected_min"], 2)); M("nDepSecHi", f(_dk["summary"]["sector_corrected_max"], 2))
_rs = _rf["summary"]; _kr = sorted([_rs["harm"]["k_ratio"], _rs["pre"]["k_ratio"]]); _dt = sorted([_rs["harm"]["dT14_min"], _rs["pre"]["dT14_min"]])
M("nRefKpctLo", pc(_kr[0] - 1, 0)); M("nRefKpctHi", pc(_kr[1] - 1, 0)); M("nRefDTLo", f(_dt[0], 0)); M("nRefDTHi", f(_dt[1], 0)); M("nRefNtrLo", min(_rf["modes"][m_]["n_trains_used"] for m_ in ("harm", "pre")))
M("nKsysPct", pc(_rs["k_systematic_fraction"], 0)); M("nKdilPct", pc(_rs["k_uncertainty_dilution"], 0)); M("nKtotPct", pc(_rs["k_uncertainty_total"], 0))
assert abs(_rs["k_systematic_fraction"] - max(_kr[1] - 1, 1 - _kr[0])) < 1e-9, "the text says: the adopted further uncertainty of k is the departure of the refit that differs most"
_zmx = max(abs(_rs[m_][q_]) for m_ in ("harm", "pre") for q_ in ("z_k", "z_T14", "z_aR", "z_b")); M("nRefZmax", f(np.ceil(10 * _zmx) / 10, 1)); assert _zmx < 2.5, "the text says: no parameter of the refits differs from the adopted fit by more than about 2 standard deviations"
# the flattening of the light curves of the adopted fit: the mask is the argument of the run that wrote them (REPORT.md), which reproduces them exactly
_ra = _en["recorded_arguments"]; M("nFlatMaskH", f(_ra["D_hours"], 1)); _fl = _en["flattened"]
assert max(v_["max_diff_recorded_arguments_ppm"] for v_ in _fl["per_sector"].values()) < 0.01 and all(len(v_["filter_actions"]) == 0 for v_ in _fl["per_sector"].values()), "the stored light curves must follow from the recorded arguments with the spot filter doing nothing"
_amp = [v_["spot_half_amplitude_ppm"] for v_ in _fl["per_sector"].values()]; M("nSpotLeftLo", f(min(_amp) / 1e3, 1)); M("nSpotLeftHi", f(max(_amp) / 1e3, 1)); M("nFlatWinInside", pc(_fl["frac_window_inside_mask"], 0))
M("nPreIngInside", f(_fl["mean_inside_mask_ppm"] / 1e3, 1)); M("nPreIngOutside", f(_fl["mean_outside_mask_ppm"] / 1e3, 1)); assert abs(_fl["real_window_mean_ppm"] - _fr["pre_ingress_mean_ppm"]) < 1.0
_nl = _fl["null"]; M("nExcNullN", _nl["n_trains"]); M("nExcNullSD", f(_nl["sd_ppm"] / 1e3, 1)); M("nExcNullZ", f(_nl["z"], 1)); MW("nExcNullNge", _nl["n_ge"]); M("nExcNullNunf", _en["unflattened"]["harm"]["stats"]["2-min sectors|pre"]["n_trains"])
_gin = D["G"]["in_transit"][0]; _gr = _gin["dmag_mmag"] / D["G"]["expected_flat_mmag"]; M("nGTdepthRatio", f(_gr, 2)); M("nGTdepthRatioErr", f(D["G"]["oot_robust_sd_mmag"] / D["G"]["expected_flat_mmag"], 2))
# eccentricity with a/R* of the refits (night3_ecc.py, last block)
_ev = R("dr4_night3_ecc.json")["refit_variants"]; _pe = [x_ for m_ in ("harm", "pre") for x_ in _ev[m_]["P_e_gt_0p2"].values()]; M("nPeccRefLo", pc(min(_pe), 0)); M("nPeccRefHi", pc(max(_pe), 0))
# controls with fitted periods of one to three years (the range of the target's orbit), and the third control near a multiple of the scanning-law period
_cy = [c_ for c_ in gat["controls"] if 365.25 <= c_["P_d"] <= 3 * 365.25]; MW("nCtlYrPass", sum(c_["pass_all"] for c_ in _cy)); M("nCtlYrMaxDBIC", f(max(c_["dbic_kep"] for c_ in _cy if c_["pass_all"]), 0))
_pp = sorted(gat["summary"]["periods_pass_all"]); MW("nCtlPassNprec", sum(abs(p_ - 64.0) < 2.0 for p_ in _pp)); M("nCtlPassDouble", f(min(_pp, key=lambda p_: abs(p_ - 128.0)), 0)); assert abs(min(_pp, key=lambda p_: abs(p_ - 128.0)) - 128.4) < 0.5
M("nRadRawPct", pc(sysj["host"]["raw"]["R_star"][2] / sysj["host"]["corr"]["R_star"][2] - 1, 0))
_kerr = 0.5 * (fit["k"][2] - fit["k"][0]) / fit["k"][1]; _rberr = (Rc[3] - Rc[1]) / 2 / Rc[2]; M("nKerrPct", pc(_kerr, 1)); M("nRbStatPct", pc(_rberr, 0)); M("nRbTotPct", pc(float(np.hypot(_rberr, _rs["k_uncertainty_total"])), 0))
assert 2.5 < _rs["k_uncertainty_total"] / _kerr < 3.5, "the text says: about three times the quoted error of k"
M("nRbJsys", f(Rc[2] / RJ * _rs["k_uncertainty_total"], 2)); M("nRbSys", f(Rc[2] * _rs["k_uncertainty_total"], 3))
M("nMuIn", f(MAS["M_Ab"][2] / (MAS["inputs"]["M_star"][0] + MAS["M_Ab"][2]), 3)); assert MAS["M_Ab"][2] / (MAS["inputs"]["M_star"][0] + MAS["M_Ab"][2]) < 0.1, "the text says: outside the range 0.1-0.9 of the fit of Holman & Wiegert"
M("nBmed", f(fit["b"][1], 2)); M("nFlatMaskHOld", "3.7"); assert "flattened with ±3.7 h around each transit masked" in re.sub(r"\s+", " ", open(f"{PROJ}/research/referee_reports/drafts/round3_fulltext.txt", encoding="utf-8").read())          # the mask half-width printed in the third draft (it was derived from the fitted duration; the recorded argument is 0.149 d)
_cd = sorted([(gt3["modes"][m_]["T14_const_h"][1] - fit["T14_h"][1]) * 60 for m_ in ("harm", "pre")]); M("nConstDTLo", sg(_cd[0], 0)); M("nConstDTHi", sg(_cd[1], 0))
_s33 = [_dk["modes"][m_]["by_sector"]["33"]["corrected"] for m_ in ("harm", "pre")]; M("nDepSecThreeLo", f(min(_s33), 2)); M("nDepSecThreeHi", f(max(_s33), 2))
assert all(abs(_dk["modes"][m_]["by_sector"]["33"]["corrected"] - max(v_["corrected"] for v_ in _dk["modes"][m_]["by_sector"].values())) < 1e-9 for m_ in ("harm", "pre")), "the text says: Sector 33 gives the deepest transit in both reductions"
_olds = [float(MAC[k_].replace("\\%", "")) for k_ in ("nPbrightOld", "nPbrightMapOld", "nPbrightVthree")]; M("nPbrightOldSpread", f(max(_olds) / min(_olds), 0))
_ph = R("dr4_night2_tdv_uniform.json")["phases"]; M("nPhaseGrid", f((_ph[1] - _ph[0]) * float(v3["nPval"]), 2)); assert abs((_ph[1] - _ph[0]) - (_ph[2] - _ph[1])) < 1e-9
# the secondary-eclipse test of the first analysis left out the first flattening of the 2-min sectors (night3_occ_flatten.py); sensitivity of its priors (night3_secfactor_recovery.py)
_of = R("dr4_night3_occ_flatten.json"); _sf = R("dr4_night3_secfactor_recovery.json"); _o1 = _of["summary"]["r1.0"]
assert all(v_["filter_actions"] == 0 for v_ in _of["sectors"].values()) and abs(_o1["recovery_first_analysis"] - float(v3["nrecnom"])) < 0.006, (_o1["recovery_first_analysis"], v3["nrecnom"])
M("nOccFlatTwoMin", f(_o1["ratio_two_min_mean"], 2)); M("nOccFlatWeight", pc(_of["weight_of_2min_sectors"], 0)); M("nOccRecOne", f(_o1["recovery_corrected"], 2)); M("nOccRecLong", f(_of["summary"]["r1.6"]["recovery_corrected"], 2)); M("nOccRecShort", f(_of["summary"]["r0.6"]["recovery_corrected"], 2))
_rr = [v_["runs"][k_]["ratio"] for v_ in _of["sectors"].values() for k_ in v_["runs"] if k_.endswith("|1.0")]; M("nOccFlatSecLo", f(min(_rr), 2)); M("nOccFlatSecHi", f(max(_rr), 2))
_pc, _pf = _sf["prior_with_corrected_recovery"], _sf["prior_first_analysis"]; assert abs(_pf["SEB"] - rep["E"]["prior"]["SEB"]) < 1e-12 and abs(_sf["runs"]["first_analysis"]["SEB_factor"] - _sf["other_variants_first_analysis"]["baseline"]["SEB"]) < 1e-9
M("nPriSEBcorr", pc(_pc["SEB"], 1)); M("nPriStarCorr", pc(_pc["VLMS"], 1)); M("nPriGPcorr", pc(_pc["GP"], 1)); M("nPriBDcorr", pc(_pc["BD"], 1)); M("nSecFacOld", f(_sf["runs"]["first_analysis"]["SEB_factor"], 2)); M("nSecFacNew", f(_sf["runs"]["corrected"]["SEB_factor"], 2))
_fo = _sf["prior_odds_pair_over_star"]; M("nPriOddsPairCorr", f(_fo["corrected"], 3)); M("nPriOddsCorrFac", f(_fo["corrected"] / _fo["first"], 1))
# fourth referee round: H2 and H3 with the corrected priors AND with the pairs of H3 selected with the corrected calibration (night3_h3_selection.py)
_h3s = R("dr4_night3_h3_selection.json"); _pcs = _h3s["probabilities"]["corrected_priors_corrected_selection"]["without_colour"]; _pfs = _h3s["probabilities"]["first_priors_stored_H3"]["without_colour"]
assert abs(_pfs["P_H2"] - wc["P_H2"]) < 1e-12 and abs(_pfs["P_H3"] - wc["P_H3"]) < 1e-12 and abs(_pfs["P_on_F"] - wc["P_on_F"]) < 1e-12
M("nPHtwoCorr", pc(_pcs["P_H2"], 2)); M("nPHthreeCorr", pc(_pcs["P_H3"], 2)); M("nPonFcorr", pc(np.floor(_pcs["P_on_F"] * 1000) / 1000, 1)); M("nPonFnewX", pc(wc["P_on_F"], 2)); M("nPonFcorrX", pc(_pcs["P_on_F"], 2))
assert abs(_pcs["P_H2"] + _pcs["P_H3"] + _pcs["P_on_F"] - 1) < 1e-12
_hc, _hf = _h3s["corrected_selection"], _h3s["first_selection"]; _m1c = _h3s["M1_lcs"]["corrected"]
M("nHthreeMoneCorr", f(_m1c[1], 2)); M("nHthreeMoneCorrLo", f(_m1c[0], 2)); M("nHthreeMoneCorrHi", f(_m1c[2], 2)); M("nHthreeFoundCorr", pc(1 - _hc["escape_fraction"], 1)); M("nHthreeEscCorr", pc(_hc["escape_fraction"], 1))
M("nKpredBlendCorr", f(_hc["K_pred"][0], 1)); M("nKpredBlendCorrErr", f(_hc["K_pred"][1], 1)); M("nLRampBlendCorr", f(_hc["LR_amplitude"], 2))
assert pc(_h3s["probabilities"]["corrected_priors_first_selection"]["without_colour"]["P_H3"], 2) == MAC["nPHthreeCorr"], "the text says: the new selection of the pairs does not change the probability of H3 at the printed precision"
assert _hc["escape_fraction"] > _hf["escape_fraction"] and _hc["K_pred"][0] < _hf["K_pred"][0] and _hc["LR_amplitude"] < _hf["LR_amplitude"], "the text says: the fainter pairs are found less often and predict a smaller amplitude"
M("nPbrightNoColVfour", pc(_altV4["corr"]["P_H1"][f"flat in mass ratio | {EXN}"]["without_colour"], 0)); M("ninjshortloExact", f(float(__import__("scipy.stats").stats.beta.ppf(0.05, 133, 2)), 3)); assert v3["ninjshort"] == "133/134" and MAC["ninjshortloExact"] == "0.965"

# nodal period from Equation (eq:pnode) with the ADOPTED masses and cos(i_mut) = 1 (night2_precession.py stored the same formula
# with the masses of the first solution until 2026-12-05, which gave 1170 yr; it reads the adopted masses now)
_Min = float(MAC["nMstar"]) + float(MAC["nMbPipe"]); _MB = float(MAC["nMB"])
_Pn = 4.0 / 3.0 * (_Min + _MB) / _MB * (kep["P_d"] ** 2 / EPH["P"]) / 365.25 * (1 - kep["e"] ** 2) ** 1.5
assert abs(_Pn / pt["nodal_period_yr_at_cos_imut_1"] - 1) < 0.005, "formula value and the stored one differ by more than the rounding of the masses"
# angular momenta of the two orbits (circular inner orbit): L = mu sqrt(G M a (1 - e^2)); the factor L_out / J of Equation (eq:pnode)
_mA, _mb = float(MAC["nMstar"]), float(MAC["nMbPipe"]); _ain, _aout = MAS["a_in_au"][2], mbC["a_out_au"][2]
_Lin = _mA * _mb / _Min * np.sqrt(_Min * _ain); _Lout = _Min * _MB / (_Min + _MB) * np.sqrt((_Min + _MB) * _aout * (1 - kep["e"] ** 2))
_im = np.radians(float(MAC["nImutMin"])); _J = np.sqrt(_Lin ** 2 + _Lout ** 2 + 2 * _Lin * _Lout * np.cos(_im))
M("nPrecPerOld", th(round(_Pn, -1))); M("nLratio", f(_Lin / _Lout, 2)); M("nLoutJ", f(_Lout / _J, 2)); M("nPrecPer", th(round(_Pn / np.cos(_im) * _Lout / _J, -1))); M("nPrecPerNoL", th(round(_Pn / np.cos(_im), -1)))
bug = R("dr4_night2_tdv_v1_STACKED_INJECTION_BUG.json")["trend_all"]; M("nSlopeBug", sg(bug["slope_min_per_yr"], 1)); M("nSlopeBugErr", f(bug["sigma_min_per_yr"], 1))
M("nSlopeFix", sg(tdv["trend_all"]["slope_min_per_yr"], 1)); M("nSlopeFixErr", f(tdv["trend_all"]["sigma_min_per_yr"], 1))
M("nRJconv", pc(RJ / 0.10045 - 1, 0))                                           # nominal equatorial against the mean radius of Jupiter used at first
SCO = open(f"{PROJ}/research/05c_ADDENDUM2_DR4_SCORECARD.md", encoding="utf-8").read(); assert "+1.4 mmag" in SCO; M("nScoreEgOld", "1.4")

# ------------------------------------------------------------------------------------------- 12. tables: transit times and coming transits
# The ephemeris is refitted here from the transit times AS PRINTED in the table (weighted linear fit, formal errors, then inflated),
# so that the O-C column and the predicted times belong to the ephemeris that the paper prints. (results/extra_317801367.json holds
# a fit with unrounded errors: P differs by 4e-7 d and T0 by 0.13 min, which showed as 0.1-min differences in the O-C column.)
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation, AltAz, get_sun
import astropy.units as u

star = SkyCoord(host["tic"]["ra"] * u.deg, host["tic"]["dec"] * u.deg)
geo = EarthLocation.from_geocentric(0, 0, 0, unit=u.m)


def geo_utc(bjd):
    t = Time(bjd, format="jd", scale="tdb", location=geo)
    for _ in range(2):
        t = Time(bjd - t.light_travel_time(star, "barycentric").jd, format="jd", scale="tdb", location=geo)
    return t.utc


rows = list(csv.DictReader(open(f"{PROJ}/paper/data/transit_times.csv")))
E_t = np.array([int(r_["epoch"]) for r_ in rows], float); tc_t = np.array([float(f"{float(r_['tc_bjd_tdb']):.5f}") for r_ in rows]); sg_t = np.array([float(f"{float(r_['sigma_min_formal']):.1f}") for r_ in rows]) / 1440.0
TREF = 2458000.0
A_ = np.vstack([np.ones_like(E_t), E_t]).T / sg_t[:, None]; cov_ = np.linalg.inv(A_.T @ A_); be_ = cov_ @ A_.T @ ((tc_t - TREF) / sg_t)
T0fit, P_e = float(be_[0] + TREF), float(be_[1]); oc_t = (tc_t - (T0fit + E_t * P_e)) * 1440.0
chi_e = float(np.sum((oc_t / (sg_t * 1440.0)) ** 2)); infl_e = float(np.sqrt(chi_e / (len(E_t) - 2))); covI = cov_ * infl_e ** 2
assert f"{P_e:.7f}" == v3["nPval"] and f"{T0fit:.5f}" == v3["nTzero"] and f"{infl_e:.2f}" == v3["ninflation"] and f"{chi_e:.1f}" == v3["nchisqeph"], (P_e, T0fit, infl_e, chi_e)
# fifth referee round (reader m9): the flattening mask was centred on the ephemeris of the first analysis; largest offset from the adopted one at the observed epochs, rounded up
_moff = ((_ra["T0"] + E_t * _ra["P"]) - (T0fit - 2457000.0 + E_t * P_e)) * 1440.0; M("nMaskOffMax", int(np.ceil(np.abs(_moff).max()))); assert np.abs(_moff).max() < 20
# fifth referee round (reader m5): computed numbers that were typed in the text
_kzc = sorted((int(k_), v_["t_contact_yr"]) for k_, v_ in kz.items() if v_["t_contact_yr"]); assert len(_kzc) == 2 and "e_max_1200yr" in kz["45"] and all(v_["t_contact_yr"] is None for k_, v_ in kz.items() if int(k_) < _kzc[0][0])
M("nKozaiTiltA", _kzc[0][0]); M("nKozaiTiltB", _kzc[1][0]); M("nKozaiTA", f(_kzc[0][1], 0)); M("nKozaiTB", f(_kzc[1][1], 0)); M("nKozaiYr", th(1200))
M("nAoutInt", f(mbC["a_out_au"][2], 0)); M("nNrvLowSig", f((float(MAC["nPreNrv"]) - C["n_good"]) / float(MAC["nPreNrvErr"]), 0)); assert MAC["nNrvLowSig"] == "1"
M("nVTriceratops", __import__("importlib.metadata").metadata.version("triceratops")); M("nOldPrealHiPct", pc(float(MAC["nOldPrealHi"]), 0)); assert MAC["nOldPrealHiPct"] == "100\\%"
assert f"{np.sqrt(covI[1, 1]):.7f}" == v3["nPerr"] and f"{np.sqrt(covI[0, 0]):.5f}" == v3["nTzeroerr"] and f"{np.sqrt(np.mean(oc_t ** 2)):.1f}" == v3["nrmsoc"], (covI, np.sqrt(np.mean(oc_t ** 2)))
assert max(abs(oc_t[i_] - float(r_["oc_min_vs_18tr_ephemeris"])) for i_, r_ in enumerate(rows)) < 0.2, "O-C changed by more than the 0.13-min offset of the two fits"
with open(f"{OUT}/tab_ttimes.tex", "w", encoding="utf-8") as fh:
    for i_, r_ in enumerate(rows):
        tc = float(r_["tc_bjd_tdb"]); cad = "2 min" if int(r_["sector"]) in (6, 33, 107, 108) else "200 s"
        oc = float(oc_t[i_])
        fh.write(f"{int(r_['epoch'])} & {int(r_['sector'])} & {cad} & {Time(tc, format='jd', scale='tdb').utc.iso[:10]} & {tc:.5f} & {float(r_['sigma_min_formal']):.1f} & ${'-' if oc < 0 else '+'}{abs(oc):.1f}$ \\\\\n")

# light-travel term of the inner pair on the outer orbit (adopted picture: faint companion; node chosen by the velocities), as in night3_alternatives.py
J2017_5 = 2451545.0 + 17.5 * 365.25
a_ph = alt["inputs"]["a0_mas"] / alt["inputs"]["parallax_mas"]


def ltte_min(t):
    Mm = kep["M0"] + 2 * np.pi * (np.asarray(t) - J2017_5) / kep["P_d"]; Ek = A3.kepler_E(Mm, kep["e"])
    X = np.cos(Ek) - kep["e"]; Y = np.sqrt(1 - kep["e"] ** 2) * np.sin(Ek); w, inc = np.radians(kep["omega_deg"]), np.radians(kep["i_deg"])
    return T["node_sign"] * a_ph * np.sin(inc) * (np.sin(w) * X + np.cos(w) * Y) * A3.C_AU_MIN


tc_obs = np.array([float(r_["tc_bjd_tdb"]) for r_ in rows]); Lobs = ltte_min(tc_obs)
E_obs = np.array([int(r_["epoch"]) for r_ in rows], float); w_obs = 1.0 / np.array([float(r_["sigma_min_formal"]) for r_ in rows]) ** 2
cL = np.polyfit(E_obs, Lobs, 1, w=np.sqrt(w_obs))                 # what the linear ephemeris has already absorbed of the light-travel term
assert abs((Lobs.max() - Lobs.min()) / 2 - T["half_range_at_epochs_min"]) < 0.01, "light-travel template differs from night3_alternatives.py"
saao = EarthLocation(lat=-32.3783 * u.deg, lon=20.8107 * u.deg, height=1798 * u.m)
tug = EarthLocation(lat=36.8244 * u.deg, lon=30.3356 * u.deg, height=2500 * u.m)
HALF = 2.05 / 24.0                              # half of a 4.1-h window (the longest duration the drift allows by 2030)


def visible(bjd, site):
    tt = geo_utc(bjd) + np.linspace(-HALF, HALF, 25) * u.day
    fr_ = AltAz(obstime=tt, location=site)
    alt_ = star.transform_to(fr_).alt.deg; sun = get_sun(tt).transform_to(fr_).alt.deg
    return bool(np.all(alt_ > 30) and np.all(sun < -12)), float(alt_.min()), float(sun.max())


t_today = Time(TODAY + " 00:00:00", scale="utc").tdb.jd
E_next = int(np.ceil((t_today - T0fit) / P_e))
pred = []
for E_ in range(E_next, E_next + 150):
    bjd = T0fit + E_ * P_e; sig = float(np.sqrt(covI[0, 0] + 2 * E_ * covI[0, 1] + E_ ** 2 * covI[1, 1])) * 1440.0
    ok, amin, smax = visible(bjd, saao)
    pred.append(dict(E=E_, bjd=bjd, utc=geo_utc(bjd), sig=sig, lt=float(ltte_min(bjd) - np.polyval(cL, E_)), saao=ok, amin=amin, smax=smax))
assert pred[0]["utc"].iso[:10] >= TODAY
with open(f"{OUT}/tab_pred.tex", "w", encoding="utf-8") as fh:
    for p_ in pred[:6]:
        fh.write(f"{p_['E']} & {p_['utc'].iso[:16]} & {p_['bjd']:.4f} & {p_['sig']:.1f} & ${'-' if p_['lt'] < 0 else '+'}{abs(p_['lt']):.1f}$ & {'yes' if p_['saao'] else 'no'} \\\\\n")
    fh.write("\\hline\n")
    for p_ in [x for x in pred[6:] if x["saao"]][:6]:
        fh.write(f"{p_['E']} & {p_['utc'].iso[:16]} & {p_['bjd']:.4f} & {p_['sig']:.1f} & ${'-' if p_['lt'] < 0 else '+'}{abs(p_['lt']):.1f}$ & yes \\\\\n")
M("nPredFirst", pred[0]["utc"].strftime("%Y %B %d").replace(" 0", " ")); M("nPredFirstE", pred[0]["E"]); M("nToday", Time(TODAY).strftime("%Y %B %d").replace(" 0", " "))
s_ok = [x for x in pred if x["saao"]]
M("nSaaoFirst", s_ok[0]["utc"].strftime("%Y %B %d").replace(" 0", " ")); M("nSaaoFirstE", s_ok[0]["E"]); M("nSaaoFirstUT", s_ok[0]["utc"].iso[11:16]); M("nSaaoN", len([x for x in s_ok if x["utc"].jd < t_today + 4 * 365.25])); MW("nSaaoN", len([x for x in s_ok if x["utc"].jd < t_today + 4 * 365.25]))
# the Turkish national observatory: hours above 30 degrees on the best night
tt = Time("2026-12-20 12:00:00", scale="utc") + np.linspace(0, 1, 1441) * u.day
a_t = star.transform_to(AltAz(obstime=tt, location=tug)).alt.deg
M("nTugMaxAlt", f(a_t.max(), 1)); M("nTugHours", f(float(np.sum(a_t > 30)) / 60.0, 1))

# ------------------------------------------------------------------------------------------- fourth referee round (2026-12-04, changes only)
# (1) why the template filter did not act; the null of the excess before ingress with 300 phases (night3_round4_checks.py)
_r4 = R("dr4_night3_round4_checks.json"); _ft = _r4["filter"]; _n3 = _r4["null_300"]
assert _ft["n_would_act"] == 0 and _ft["n_segments"] == _ft["n_peak_period_too_long"] + _ft["n_power_too_low"] and _ft["n_power_too_low"] == 1
_low = [x_ for x_ in _ft["segments"] if x_.get("why_no_action", "").startswith("power")][0]; assert abs(_low["peak_period_d"] - 0.452) < 0.01 and _low["peak_power"] < 0.10
M("nFiltNseg", _WORDS[_ft["n_segments"]]); M("nFiltNlong", _WORDS[_ft["n_peak_period_too_long"]]); M("nFiltPerLo", f(_ft["peak_period_range_of_those_d"][0], 0)); M("nFiltPerHi", f(_ft["peak_period_range_of_those_d"][1], 0)); M("nFiltPowLow", f(_low["peak_power"], 3))
assert abs(_n3["null_60"]["z"] - _nl["z"]) < 1e-6 and _n3["null_60"]["n_ge"] == _nl["n_ge"], "night3_round4_checks.py must reproduce the 60 phases of night3_excess_null.py"
M("nExcNullNbig", _n3["n_trains"]); M("nExcNullZbig", f(_n3["z"], 1)); M("nExcNullNgeBig", _n3["n_ge"]); M("nExcNullPctBig", pc(_n3["frac_ge"], 0)); M("nExcNullSDbig", f(_n3["sd_ppm"] / 1e3, 1))
M("nExcNullEightN", _n3["n_trains_with_8_windows"]); M("nExcNullEightPct", pc(_n3["frac_of_those_with_7_or_more_positive"], 0)); assert _n3["real_windows_positive"] == [7, 8]
assert float(MAC["nExcNullZbig"]) < float(MAC["nExcNullZ"]), "the text gives the two values as a range, smaller one first"
# (2) the refits, named by reduction, so that the order in the sentence cannot be mixed up (reader 4, m5)
M("nRefKpctHarm", pc(_rs["harm"]["k_ratio"] - 1, 0)); M("nRefKpctPre", pc(_rs["pre"]["k_ratio"] - 1, 0)); M("nRefDTHarm", f(_rs["harm"]["dT14_min"], 0)); M("nRefDTPre", f(_rs["pre"]["dT14_min"], 0))
# (3) the recovery of the secondary-eclipse scan: spread over the phases, and for a shallow occultation (night3_occ_flatten.py depth 250)
_phr = [_o1["recovery_first_analysis"] * v_["all_sectors"] for v_ in _o1["by_phase"].values()]; M("nOccRecPhLo", f(min(_phr), 2)); M("nOccRecPhHi", f(max(_phr), 2)); M("nOccNph", _WORDS[len(_phr)]); assert len(_phr) == int(v3["nninjphase"])
_of2 = R("dr4_night3_occ_flatten_depth250.json"); assert _of2["injected_ppm"] == 250.0 and all(v_["filter_actions"] == 0 for v_ in _of2["sectors"].values()); _o2 = _of2["summary"]["r1.0"]
# the secondary-eclipse scan of the first analysis (results/secondary_317801367.json): the numbers of the first paragraph of Section 4.3, which the first paper typed by hand (reader 4, M5)
_se = json.load(open(f"{PROJ}/results/secondary_317801367.json")); _sph = np.array(_se["scan"]["phase"]); _sz = (np.array(_se["scan"]["depth_ppm"]) / np.array(_se["scan"]["sigma_ppm"]))[(_sph >= 0.10) & (_sph <= 0.90)]
M("nOccErrScale", f(float(_sz.std()), 2)); M("nOccBaseNum", f(_se["combined_phase05"]["depth_ppm"], 0)); M("nOccBaseErr", f(round(_se["combined_phase05"]["sigma_ppm"] * float(MAC["nOccErrScale"]), -1), 0)); M("nOccMaxSnr", f(_se["scan_summary"]["max_snr"], 1))
assert MAC["nOccErrScale"] == "1.24" and MAC["nOccBaseErr"] == "270" and MAC["nOccMaxSnr"] == "3.0" and v3["noccbase"] == "$" + MAC["nOccBaseNum"] + "$", "the first paper printed 1.24, -28 +- 270 ppm and 3.0"
_ost = float(v3["noccvlms"]); M("nOccStarTrue", f(round(_ost, -1), 0)); assert MAC["nOccStarTrue"] == "250"
M("nOccRecLowDepth", f(_o2["recovery_corrected"], 2)); M("nOccRecLowDepthOne", f(_o2["recovery_corrected"], 1)); M("nOccStarSeen", f(round(_ost * _o2["recovery_corrected"], -1), 0)); M("nOccStarSigma", f(_ost * _o2["recovery_corrected"] / float(MAC["nOccBaseErr"]), 1))
# the introduction: velocity amplitudes of a planet at the upper mass limit and of a star of a tenth of a solar mass
M("nGTegressZHi", f(max(abs(gH["z_egress_const"]), abs(gP["z_egress_const"])), 1)); M("nGTegressZtypHi", f(max(abs(gH["z_egress_const_typical_error"]), abs(gP["z_egress_const_typical_error"])), 1))
M("nIncMedInt", f(fit["inc_deg"][1], 0)); M("nLinDof", EPH["n_transits"] - 2); assert EPH["n_transits"] == 18
M("nRbJone", f(float(MAC["nRbJ"]), 1))
M("nKintroPlanet", f(KofM(13 * MJ), 0)); M("nKintroStar", f(KofM(0.10), 0)); M("nKfixPipeInt", f(float(MAC["nKfixPipe"]), 0)); assert KofM(13 * MJ) <= 1.0, "the introduction says: at most 1 km/s"
# (4) the priors of the first analysis with the corrected calibration: factor, rate and occultation ratio (night3_secfactor_recovery.py, version 2)
assert _sf["version"] == 2; _rc, _rf0 = _sf["runs"]["corrected"], _sf["runs"]["first_analysis"]
M("nVlmsOccOld", f(_rf0["VLMS_occ_ratio"], 2)); M("nVlmsOccNew", f(_rc["VLMS_occ_ratio"], 2)); M("nSecRateFall", pc(1 - _sf["ratio_SEB_rate"], 0)); assert 0 < 1 - _sf["ratio_SEB_rate"] < 0.03
_spp = _sf["spread_over_phases"]; M("nSecFacPhLo", f(_spp["SEB_factor"][0], 2)); M("nSecFacPhHi", f(_spp["SEB_factor"][1], 2)); M("nPriSEBcorrLo", pc(_spp["prior_SEB"][0], 1)); M("nPriSEBcorrHi", pc(_spp["prior_SEB"][1], 1))
_q = dict(_pf); _q["SEB"] *= _rc["SEB_factor"] / _rf0["SEB_factor"] * _rc["SEB_rate_lcs"] / _rf0["SEB_rate_lcs"]; _q["VLMS"] *= _rc["VLMS_occ_ratio"] / _rf0["VLMS_occ_ratio"]; _qs = sum(_q.values()) / sum(_pf.values())
assert all(abs(_q[k_] / _qs - _pc[k_]) < 1e-9 for k_ in _q), "the factors named in Section 5 must reproduce the probabilities printed there"
assert abs(sum(float(MAC[k_].rstrip("\\%")) for k_ in ("nPriStarCorr", "nPriGPcorr", "nPriBDcorr", "nPriSEBcorr")) - 100) < 0.15
M("nPriSEBcorrVone", pc(_sf["version_1_factor_only"]["prior"]["SEB"], 1)); M("nPriStarCorrVone", pc(_sf["version_1_factor_only"]["prior"]["VLMS"], 1)); M("nPriOddsPairCorrVone", f(_sf["version_1_factor_only"]["prior_odds_pair_over_star"], 3))
_sfk = R("dr4_night3_secfactor_recovery_v1_factor_only.json"); assert abs(_sfk["prior_with_corrected_recovery"]["VLMS"] - _sf["version_1_factor_only"]["prior"]["VLMS"]) < 1e-9, "version 1 as kept"
# (5) Table 8 with the corrected priors, and with the radius itself shifted (night2_synthesis.py prior_corr / radius_sys prior_corr / radius_shift)
_spc = R("dr4_night2_synthesis_prior_corr.json"); _spcs = R("dr4_night2_synthesis_radius_sys_prior_corr.json"); _ssh = R("dr4_night2_synthesis_radius_shift.json")
assert _spc["flags"] == ["prior_corr"] and _spcs["flags"] == ["prior_corr", "radius_sys"] and _ssh["flags"] == ["radius_shift"] and abs(_ssh["radius_shift_fraction"] - _rs["k_systematic_fraction"]) < 1e-12
_mn = lambda d_, kind_: min(v_["star"] for v_ in d_["age_sensitivity"][kind_]["rows"].values()); _fl1 = lambda x_: pc(np.floor(1000 * x_) / 1000, 1)
for _kind in ("gaia_flame", "uniform", "log_uniform"):
    assert _mn(_spc, _kind) > _mn(syn, _kind) and _mn(_spcs, _kind) > _mn(_sv2, _kind) and _mn(_ssh, _kind) > _mn(syn, _kind), "the text says: the corrected priors and a larger radius both raise the lower limits"
M("nPriStarRcorr", pc(_spc["prior_radius_divided_out"]["star"], 0)); M("nPriGPRcorr", pc(_spc["prior_radius_divided_out"]["planet"], 0)); M("nPriBDRcorr", pc(_spc["prior_radius_divided_out"]["brown dwarf"], 0))
M("nAgeStarUnifPC", _fl1(_mn(_spc, "uniform"))); M("nAgeStarLogPC", _fl1(_mn(_spc, "log_uniform"))); M("nAgeStarUnifSysPC", _fl1(_mn(_spcs, "uniform"))); M("nAgeStarLogSysPC", _fl1(_mn(_spcs, "log_uniform")))
M("nAgePCdelta", f(np.ceil(1000 * max(max(_mn(_spc, k_) - _mn(syn, k_), _mn(_spcs, k_) - _mn(_sv2, k_)) for k_ in ("gaia_flame", "uniform", "log_uniform"))) / 10, 1))
M("nAgeStarUnifShift", _fl1(_mn(_ssh, "uniform"))); M("nAgeStarLogShift", _fl1(_mn(_ssh, "log_uniform")))

# (6) the injection test for further planets, repeated from the raw aperture sums (night3_inject_raw.py; science referee 4, M1)
from scipy.stats import beta as _beta
_ir = R("dr4_night3_inject_raw.json"); _irs = R("dr4_night3_inject_raw_sectors.json"); _runs = _ir["runs"]; assert _ir["n"] == 300 == len(_runs) == _irs["n"]
_iP = np.array([x_["P"] for x_ in _runs]); _iR = np.array([x_["Rp"] for x_ in _runs]); _iN = np.array([x_["recovered"] for x_ in _runs]); _iO = np.array([x_["first_analysis"]["recovered"] for x_ in _runs])
_frac = lambda m_, a_=None: f"{int((_iN if a_ is None else a_)[m_].sum())}/{int(m_.sum())}"
_cplo = lambda k_, n_: float(_beta.ppf(0.05, k_, n_ - k_ + 1)) if k_ < n_ else 0.05 ** (1.0 / n_)       # one-sided 95 % lower bound (Clopper-Pearson)
_lo2 = lambda m_: f(np.floor(100 * _cplo(int(_iN[m_].sum()), int(m_.sum()))) / 100, 2)                    # a lower bound is rounded down
assert _frac(_iR >= 8, _iO) == v3["ninjbig"] and _frac((_iR >= 6) & (_iR < 8), _iO) == v3["ninjmid"] and _frac(_iR < 4, _iO) == v3["ninjsmall"] and _frac((_iP <= 8) & (_iR >= 6), _iO) == v3["ninjshort"], "the stored first test must give the fractions of the first paper"
M("nInjRawBig", _frac(_iR >= 8)); M("nInjRawMid", _frac((_iR >= 6) & (_iR < 8))); M("nInjRawSmall", _frac(_iR < 4)); M("nInjRawShort", _frac((_iP <= 8) & (_iR >= 6))); M("nInjRawShortLo", _lo2((_iP <= 8) & (_iR >= 6)))
_ten = _iR >= 10; assert _iN[_ten].all(), "the text says: all planets larger than 10 Earth radii are recovered"; M("nInjRawTenN", int(_ten.sum())); M("nInjRawTenLo", _lo2(_ten))
_es = (_iR >= 8) & (_iP <= 15); M("nInjRawEightShort", _frac(_es)); M("nInjRawEightShortLo", _lo2(_es)); _gap = (_iR >= 8) & (_iR < 10) & (_iP > 15); M("nInjRawGap", _frac(_gap).replace("/", " of "))
assert int(_iN[_es].sum()) >= int(_es.sum()) - 1 and _iN[_gap].mean() < 0.6
_kq = _ir["summary"]["kept"]; M("nInjKept", f(_kq["all"][1], 2)); M("nInjKeptLo", f(_kq["all"][0], 2)); M("nInjKeptHi", f(_kq["all"][2], 2)); M("nInjKeptShort", f(_kq["by_duration"]["0-2h"]["q"][1], 2)); M("nInjKeptLong", f(_kq["by_duration"]["5-8h"]["q"][1], 2))
M("nInjKeptTwoMin", f(_irs["kept_2min"][1], 2)); M("nInjKeptFFI", f(_irs["kept_200s"][1], 2)); M("nInjRawLost", int((_iO & ~_iN).sum())); MW("nInjRawGained", int((_iN & ~_iO).sum()))
_miss = [x_ for x_ in _runs if not x_["recovered"]]; M("nInjRawMiss", len(_miss)); M("nInjRawMissPeak", sum(1 for x_ in _miss if x_["best"] is not None and abs(x_["best"][0] - 31.53) < 0.3))
_msde = [x_["best"][1] for x_ in _miss if x_["best"] is not None and abs(x_["best"][0] - 31.53) < 0.3]; M("nInjRawMissSdeLo", f(np.floor(10 * min(_msde)) / 10, 1)); M("nInjRawMissSdeHi", f(np.ceil(10 * max(_msde)) / 10, 1))
# fifth referee round (reader m4, m3; science m1, m2): the bin of 4-6 Earth radii, the chance match of job 21, and the star that the 300 injections assumed
_b46 = (_iR >= 4) & (_iR < 6); M("nInjRawFour", _frac(_b46)); M("nInjOldFour", _frac(_b46, _iO)); assert int(_b46.sum()) + sum(int(m_.sum()) for m_ in (_iR >= 8, (_iR >= 6) & (_iR < 8), _iR < 4)) == 300
_own = [x_ for x_ in _runs if x_["recovered"] and abs(x_["best"][0] / 31.530163924759567 - 1) < 0.005]; assert len(_own) == 1 and 6 <= _own[0]["Rp"] < 8 and not _own[0]["first_analysis"]["recovered"]
MW("nInjRawOwnPeak", len(_own)); M("nInjRawOwnP", f(_own[0]["P"], 1)); M("nInjRawOwnSDE", f(_own[0]["best"][1], 1))
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("_inj_raw_consts", f"{PROJ}/src/dr4/night3_inject_raw.py"); _irsrc = open(f"{PROJ}/src/dr4/night3_inject_raw.py", encoding="utf-8").read()
assert "RS, RHO, FA = 1.30, 0.83 / 1.41, 0.80" in _irsrc; M("nInjOldRstar", "1.30"); M("nInjOldRho", "0.83"); M("nInjShare", "0.80"); M("nInjOldRadPct", pc(hc["R_star"][2] / 1.30 - 1, 0)); M("nInjRawTenLong", int(((_iR >= 10) & (_iP > 15)).sum()))
# Table 2 (carried over, typed by hand): its numbers of points are those of the raw aperture sums
_rawz = np.load(f"{LIVE}/night2_raw_lcs.npz"); _v3tex = open(f"{PROJ}/paper/tic317801367b_v3.tex", encoding="utf-8").read()
for s_ in (6, 33, 87, 98, 107, 108, 109, 110):
    n_ = len(_rawz[f"t{s_}"]); assert re.search(r"(?m)^%d\s*&.*& %s &" % (s_, f"{n_:,}".replace(",", "\\\\,")), _v3tex), (s_, n_)
# (6b) fifth referee round (science M1, reader M2 and M3): a map of the periodic search that is uniform inside each cell, with the adopted star; the single-event
#      scan on the orbits where test planets survive; test planets around the F star inside the orbit of Ab. Design fixed before the runs (header of night3_inject_map.py).
_im = R("dr4_night3_inject_map.json"); _is = R("dr4_night3_inject_single.json"); _pin = R("dr4_night3_planets_inner.json"); _ims = _im["summary"]; _iss = _is["summary"]
assert _im["n"] == 600 == len(_im["runs"]) and _im["n_per_cell"] == 24 and _is["n"] == 800 and _pin["complete"]
assert abs(_im["star"]["R"] - sysj["host"]["corr"]["R_star"][2]) < 1e-9 and abs(_is["star"]["R"] - sysj["host"]["corr"]["R_star"][2]) < 1e-9, "the map must assume the adopted star"
# recount of every cell and region from the single runs (not from the summary that the run script wrote)
_mP = np.array([x_["P"] for x_ in _im["runs"]]); _mR = np.array([x_["Rp"] for x_ in _im["runs"]]); _mOK = np.array([x_["recovered"] for x_ in _im["runs"]]); _re, _pe = _im["radius_edges"], _im["period_edges"]
for ir_ in range(len(_re) - 1):
    for ip_ in range(len(_pe) - 1):
        m_ = (_mR >= _re[ir_]) & (_mR < _re[ir_ + 1]) & (_mP >= _pe[ip_]) & (_mP < _pe[ip_ + 1]); c_ = _ims["cells"][ir_][ip_]; assert (int(m_.sum()), int(_mOK[m_].sum())) == (c_["n"], c_["recovered"]) == (24, c_["recovered"]), (ir_, ip_)
for nm_, ((r0_, r1_), (p0_, p1_)) in _im["unions_declared"].items():
    m_ = (_mR >= r0_) & (_mR < r1_) & (_mP >= p0_) & (_mP < p1_); assert (int(m_.sum()), int(_mOK[m_].sum())) == (_ims["unions"][nm_]["n"], _ims["unions"][nm_]["recovered"]), nm_
assert all((x_["recovered"] == (x_["recovered_plain"] and abs(x_["best"][0] / _im["best_peak_without_injection"][0] - 1) >= 0.005)) for x_ in _im["runs"] if x_["best"] is not None) and all(not x_["recovered"] for x_ in _im["runs"] if x_["best"] is None)
assert all(x_["recovered_plain"] == (x_["best"] is not None and x_["best"][1] >= 7 and any(abs(x_["best"][0] / (q_ * x_["P"]) - 1) < 0.01 for q_ in (0.5, 1, 2))) for x_ in _im["runs"]), "the recovery rule of the first test"
_sC = np.array([x_["cell"] for x_ in _is["runs"]]); _sF = np.array([x_["flagged"] for x_ in _is["runs"]]); _sRr = np.array([x_["Rp"] for x_ in _is["runs"]]); _se = _is["radius_edges"]
for ir_ in range(len(_se) - 1):
    m_ = (_sRr >= _se[ir_]) & (_sRr < _se[ir_ + 1]); assert (int(m_.sum()), int(_sF[m_].sum())) == (_iss["by_radius"][ir_]["n"], _iss["by_radius"][ir_]["flagged"]) and np.all(_sC[m_] == ir_)
assert all(x_["flagged"] == any(t_["z"] > 5 and t_["z_without"] == 0.0 for t_ in x_["transits"]) for x_ in _is["runs"])
M("nMapN", _im["n"]); M("nMapNcell", _im["n_per_cell"]); M("nMapRstar", f(_im["star"]["R"], 2)); M("nMapRho", f(_im["star"]["rho"], 2)); assert MAC["nMapRstar"] == MAC["nRstar"], (MAC["nMapRstar"], MAC["nRstar"])
M("nMapRec", _ims["recovered"]); MW("nMapOwn", _ims["own_peak_matches"]); M("nMapPeakP", f(_im["best_peak_without_injection"][0], 1)); M("nMapPeakSDE", f(_im["best_peak_without_injection"][1], 1))
_fa2 = {s_: float(np.load(f"{PROJ}/results/apA_317801367_s{s_}.npz")["fracA"]) for s_ in (6, 33, 107, 108)}; M("nShareLo", f(np.floor(100 * min(_fa2.values())) / 100, 2)); M("nShareHi", f(np.ceil(100 * max(_fa2.values())) / 100, 2))
_lo2k = lambda k_, n_: f(np.floor(100 * _cplo(k_, n_)) / 100, 2)
for nm_, u_ in _ims["unions"].items():
    nm_ = "U" + "abcdef"[int(nm_[1]) - 1]                       # macro names hold letters only: U1 -> Ua ... U6 -> Uf
    M(f"nMap{nm_}", f"{u_['recovered']}/{u_['n']}"); M(f"nMap{nm_}Lo", _lo2k(u_["recovered"], u_["n"])); M(f"nMap{nm_}N", u_["n"]); M(f"nMap{nm_}Pct", pc(u_["recovered"] / u_["n"], 0))
    assert abs(_cplo(u_["recovered"], u_["n"]) - u_["lo95"]) < 1e-9
_MAPALL = {nm_: bool(u_["all_recovered"]) for nm_, u_ in _ims["unions"].items()}; assert _MAPALL["U1"] and _MAPALL["U2"] and not any(_MAPALL[k_] for k_ in ("U3", "U4", "U5", "U6")), "the text says: all recovered in U1 and U2, fractions elsewhere"
_kc = [c_["kept_median"] for row_ in _ims["cells"] for c_ in row_]; M("nMapKeptLo", f(min(_kc), 2)); M("nMapKeptHi", f(max(_kc), 2))
_REd = lambda a_, b_: f"{a_:.0f}--{b_:.0f}"
_Pd = lambda a_, b_: f"{a_:g}--{b_:g}"
with open(f"{OUT}/tab_injmap.tex", "w", encoding="utf-8") as fh:
    # the title row of the first block stands in the manuscript source: \input before \multicolumn gives "Misplaced \omit"
    fh.write("Period (d) & " + " & ".join(_Pd(c_["P"][0], c_["P"][1]) for c_ in _ims["cells"][0]) + " \\\\\n\\hline\n")
    for row_ in _ims["cells"][::-1]:
        assert all(c_["n"] == _im["n_per_cell"] for c_ in row_); fh.write(_REd(*row_[0]["R"]) + "\\,$\\rearth$ & " + " & ".join(str(c_["recovered"]) for c_ in row_) + " \\\\\n")
    fh.write("\\hline\n\\multicolumn{6}{c}{\\textit{Single-event scan: planets flagged of those injected}} \\\\\n")
    fh.write("Period (d) & " + " & ".join(_Pd(round(c_["P"][0]), round(c_["P"][1])) for c_ in _iss["cells"][0]) + " & all & \\\\\n\\hline\n")
    for row_, br_ in list(zip(_iss["cells"], _iss["by_radius"]))[::-1]:
        assert sum(c_["n"] for c_ in row_) == br_["n"] and sum(c_["flagged"] for c_ in row_) == br_["flagged"]
        fh.write(_REd(*br_["R"]) + "\\,$\\rearth$ & " + " & ".join(f"{c_['flagged']}/{c_['n']}" for c_ in row_) + f" & {br_['flagged']}/{br_['n']} & \\\\\n")
M("nSingN", _is["n"]); M("nSingNcell", _is["n_per_cell"]); M("nSingPlo", f(_is["periods_d"][0], 0)); M("nSingPhi", f(_is["periods_d"][1], 0)); assert MAC["nSingPlo"] == MAC["nStabPin"] and MAC["nSingPhi"] == MAC["nStabPout"], (MAC["nSingPlo"], MAC["nStabPin"], MAC["nSingPhi"], MAC["nStabPout"])
_sb = {f"{int(b_['R'][0])}": b_ for b_ in _iss["by_radius"]}
for k_, nm_ in (("6", "Six"), ("8", "Eight"), ("10", "Ten"), ("12", "Twelve")):
    b_ = _sb[k_]; M(f"nSing{nm_}", f"{b_['flagged']}/{b_['n']}"); M(f"nSing{nm_}Pct", pc(b_["flagged"] / b_["n"], 0)); M(f"nSing{nm_}Lo", pc(np.floor(100 * b_["lo95"]) / 100, 0)); M(f"nSing{nm_}Hi", pc(np.ceil(100 * b_["hi95"]) / 100, 0))
    M(f"nSing{nm_}Tr", f"{b_['transits_flagged']}/{b_['transits_in_data']}"); M(f"nSing{nm_}TrPct", pc(b_["transits_flagged"] / b_["transits_in_data"], 0))
M("nSingInData", pc(sum(b_["with_transit_in_data"] for b_ in _iss["by_radius"]) / _is["n"], 0))
# added AFTER the run (not in the design): planets whose transit would have been the strongest event of the real scan
_zmaxreal = max(e_["z"] for e_ in R("system_317801367.json")["single_events"]); M("nSingZreal", f(_zmaxreal, 1)); M("nSingNreal", len(R("system_317801367.json")["single_events"]))
for k_, nm_ in ((2, "Ten"), (3, "Twelve")):
    rr_ = [x_ for x_ in _is["runs"] if x_["cell"] == k_]; M(f"nSing{nm_}Top", pc(sum(any(t_["flagged"] and t_["z"] > _zmaxreal for t_ in x_["transits"]) for x_ in rr_) / len(rr_), 0))
# test planets around the F star inside the orbit of Ab
_ps = _pin["summary"]; M("nPinN", _ps["n"]); M("nPinNsurv", _ps["n_survive"])
M("nPinYr", th(_pin["T_END_yr"])); M("nPinOrbits", th(round(_pin["n_orbits_Ab"], -3))); M("nPinAlo", f(min(p_["a0"] for p_ in _pin["particles"]), 3)); M("nPinAhi", f(max(p_["a0"] for p_ in _pin["particles"]), 3))
M("nPinAsurv", f(_ps["outermost_survivor_au"], 3)); M("nPinPsurv", f(_ps["outermost_survivor_period_d"], 1)); M("nPinAlost", f(_ps["innermost_lost_au"], 3)); M("nPinTlost", f(_ps["t_lost_max_yr"], 0))
# the planet next to the last survivor is lost late; all others in the first year
_pl_in = sorted([p_ for p_ in _pin["particles"] if p_["t_lost"] is not None], key=lambda p_: p_["a0"]); _pm = _pl_in[0]
assert _pm["t_lost"] > 100 and all(p_["t_lost"] <= 1.0 for p_ in _pl_in[1:]) and _pm["t_lost"] == _ps["t_lost_max_yr"], "the text says: one test planet is lost late, the others in the first year"
M("nPinAmarg", f(_pm["a0"], 3)); M("nPinPmarg", f(_pm["P0_d"], 1)); M("nPinTmarg", f(_pm["t_lost"], 0)); M("nPinAfast", f(_pl_in[1]["a0"], 3)); M("nPinPfast", f(_pl_in[1]["P0_d"], 1))
M("nPinEmaxOuter", f(_ps["e_max_survivors"][-1], 2)); M("nPinEmaxRest", f(np.ceil(100 * max(_ps["e_max_survivors"][:-1])) / 100, 2)); M("nPinHWa", f(_pin["holman_wiegert_1999_S_au"], 3)); M("nPinHWp", f(_pin["holman_wiegert_1999_S_period_d"], 1))
assert _ps["survivors_a"] == sorted(_ps["survivors_a"]) and _ps["outermost_survivor_au"] < _ps["innermost_lost_au"] and 3.4 <= _ps["outermost_survivor_period_d"] < 3.5 < _pm["P0_d"], "the text says: all survivors lie inside all losses; the first period column of the map (1-3.5 d) ends between the last test planet that survives (3.4 d) and the first that is lost"
# the two test planets of night2_planets.py between the end of the injections and the first survivor
_pA = sorted([p_ for p_ in pl["particles"] if p_["zone"] == "A"], key=lambda p_: p_["a0"]); _pAl = [p_ for p_ in _pA if p_["a0"] < sa["widest_stable_run"][0] - 1e-9]
assert len(_pAl) == 2 and all(p_["t_lost"] is not None and p_["t_lost"] <= 10.0 for p_ in _pAl), "the text says: the two test planets inside the first survivor are lost within ten years"
_PCin = Pk(sc_["widest_stable_run"][0], _MinS + float(MAC["nMB"])) / 365.25; _span = (float(_rawz["t110"].max()) - float(_rawz["t6"].min())) / 365.25; assert _PCin > _span, "the text says: longer than the span of the TESS data"
M("nStabCinPyr", f(np.floor(_PCin), 0)); M("nTessSpanYr", f(_span, 1))
M("nStabInA", f(_pAl[0]["a0"], 2)); M("nStabInB", f(_pAl[1]["a0"], 2)); M("nStabInPA", f(Pk(_pAl[0]["a0"], _MinS), 0)); M("nStabInPB", f(Pk(_pAl[1]["a0"], _MinS), 0)); M("nStabInT", f(max(p_["t_lost"] for p_ in _pAl), 0))
# (6c) own finding before the sixth referee round: the integrations of single configurations used the masses of the first solution
# (night2_precession.system_elements). Values made with them, from the kept files, for the list of errors; night3_planets_masses.py
_V1 = lambda f_: R(f_.replace(".json", "_v1_first_solution_masses.json")); _rt = R("dr4_night3_masscheck_rates.json")
assert all(_rt["kozai_reproduces_stored"].values()) and _rt["stored_file_made_with"] == "adopted" and abs(_rt["masses_adopted"][1] - MAS["M_Ab"][2]) < 1e-12 and abs(_rt["masses_adopted"][2] - mbC["M_B_dark"][2]) < 1e-12
assert "made_by" in pl and abs(pl["masscheck"]["masses_adopted"][1] - MAS["M_Ab"][2]) < 1e-12 and abs(_pin["masscheck"]["masses_adopted"][2] - mbC["M_B_dark"][2]) < 1e-12, "the planet files are not those made with the adopted masses"
M("nFixMAb", f(_rt["masses_old"][1], 3)); M("nFixMB", f(_rt["masses_old"][2], 3)); M("nFixMAbPct", pc(_rt["masses_old"][1] / _rt["masses_adopted"][1] - 1, 0)); M("nFixMBPct", pc(_rt["masses_old"][2] / _rt["masses_adopted"][2] - 1, 0))
_rr = [1 - r_["ratio"] for r_ in _rt["secular"]]; assert max(_rr) - min(_rr) < 1e-9 and all(0.019 < 1 - r_["ratio"] < 0.026 for r_ in _rt["nbody"]); M("nFixRatePct", pc(_rr[0], 0))
assert (_rt["masses_old"][1] - MAS["M_Ab"][2]) < 0.5 * (MAS["M_Ab"][3] - MAS["M_Ab"][2]) and (_rt["masses_old"][2] - mbC["M_B_dark"][2]) < (mbC["M_B_dark"][3] - mbC["M_B_dark"][2]), "the text says: within their errors"
_kz1 = _V1("dr4_night2_advisor_checks.json")["D_kozai"]["runs"]; M("nKozaiEmaxFirstM", f(_kz1["45"]["e_max_1200yr"], 2)); M("nKozaiTAFirstM", f(_kz1["85"]["t_contact_yr"], 0)); M("nKozaiTBFirstM", f(_kz1["100"]["t_contact_yr"], 0))
M("nApsRateFirstM", f(_V1("dr4_night2_mimics.json")["A_eccentric_mimic"]["e=0.14"]["apsidal_rate_deg_per_yr"], 2)); _e1 = _V1("dr4_night3_ecc.json")["branches"]; _e1 = [_e1["R* = 1.352 (741 pc)"], _e1["R* = 1.420 (779 pc)"]]
M("nEccMimicMaxBigFirstM", pc(np.ceil(1e4 * max(b_[k_]["P_gt_2p5"] for b_ in _e1 for k_ in _EP)) / 1e4, 2)); assert pc(np.ceil(1e3 * max(b_[k_]["P_gt_1p5"] for b_ in _e1 for k_ in _EP)) / 1e3, 1) == MAC["nEccMimicMax"], "the text says: of the two shares only the smaller changes"
assert MAC["nKozaiEmaxFirstM"] != MAC["nKozaiEmaxSafe"] and MAC["nKozaiTAFirstM"] != MAC["nKozaiTA"] and MAC["nKozaiTBFirstM"] != MAC["nKozaiTB"] and MAC["nApsRateFirstM"] != MAC["nApsRate"] and MAC["nEccMimicMaxBigFirstM"] != MAC["nEccMimicMaxBig"], "the list of errors names a change that does not show at the printed precision"
_du1 = _V1("dr4_night3_duration.json")["modes"]; assert all(f(_du1[m_]["upper_limit"]["95"]["i_mut_prograde"][1], 0) == f(dur["modes"][m_]["upper_limit"]["95"]["i_mut_prograde"][1], 0) for m_ in ("harm", "pre")), "the upper limits of the tilt change at the printed precision, and the list of errors does not say so"
_pl1 = _V1("dr4_night2_planets.json"); _pin1 = _V1("dr4_night3_planets_inner.json"); _o1 = {p_["hash"]: p_ for p_ in _pl1["particles"]}; _n1 = {p_["hash"]: p_ for p_ in pl["particles"]}
_dfo = sorted(k_ for k_ in _o1 if (_o1[k_]["t_lost"] is None) != (_n1[k_]["t_lost"] is None)); assert len(_dfo) == 1 and _o1[_dfo[0]]["zone"] == "A" and _n1[_dfo[0]]["t_lost"] is None and _pl1["T_END_yr"] == pl["T_END_yr"]
M("nFixAflip", f(_o1[_dfo[0]]["a0"], 2)); M("nFixTflip", th(_o1[_dfo[0]]["t_lost"])); M("nStabAoutFirstM", f(_pl1["summary"]["A"]["widest_stable_run"][1], 2)); assert MAC["nStabAoutFirstM"] != MAC["nStabAout"] and _o1[_dfo[0]]["a0"] > _pl1["summary"]["A"]["widest_stable_run"][1]
_oi = {p_["hash"]: p_ for p_ in _pin1["particles"]}; _ni = {p_["hash"]: p_ for p_ in _pin["particles"]}; _dfi = [k_ for k_ in _oi if (_oi[k_]["t_lost"] is None) != (_ni[k_]["t_lost"] is None)]
assert len(_dfi) == 1 and _oi[_dfi[0]]["t_lost"] is None and _oi[_dfi[0]]["a0"] == _pm["a0"] and _pin1["T_END_yr"] == _pin["T_END_yr"]; M("nPinEmargFirstM", f(_oi[_dfi[0]]["e_max"], 2)); MW("nFixNflip", len(_dfo) + len(_dfi))
_is1 = R("dr4_night3_inject_single_v1_periods_to_153d.json"); M("nSingPhiOld", f(_is1["periods_d"][1], 0)); _b1 = [b_ for b_ in _is1["summary"]["by_radius"] if int(b_["R"][0]) == 12][0]; M("nSingTwelveOld", f"{_b1['flagged']}/{_b1['n']}")
assert f(_is1["periods_d"][0], 0) == MAC["nSingPlo"] and MAC["nSingPhiOld"] != MAC["nSingPhi"] and _is1["n"] == _is["n"] and _is1["seed"] == _is["seed"]
# (7) the calibration of the colour test in the first draft (kept file), for the list of errors (reader 3, M7; reader 4, m9)
M("nCmdCalSingleLowOld", pc(_c1o["singles"]["frac_below"]["0.06"], 0)); M("nCmdCalSingleAboveOld", pc(1 - _c1o["singles"]["frac_below"]["1.0"], 0))

# ------------------------------------------------------------------------------------------- guards on the prose
assert float(MAC["nKfixPipe"]) < float(MAC["nKpre"]), "the text says the pre-registered K is the larger one"
assert float(MAC["nBICfixPipe"]) < float(MAC["nBICfreePipe"]) < float(MAC["nBICquadPipe"]), "the text says BIC prefers the fixed outer orbit in the pipeline velocities"
assert float(MAC["nBICfixCaT"]) < float(MAC["nBICquadCaT"]) and float(MAC["nBICfixLoo"]) < float(MAC["nBICquadLoo"])
assert abs(float(MAC["nPout"]) - orb["period"]) < 2 * orb["period_error"], "own outer period and Gaia's differ"
assert MAC["nImutUpLo"] != MAC["nImutUpHi"] and MAC["nNodLo"] != MAC["nNodHi"] and MAC["nFracEclLo"] != MAC["nFracEclHi"], "degenerate range"
assert MAC["nPostRealLo"] != MAC["nPostRealHi"] and MAC["nFourthLo"] != MAC["nFourthHi"] and MAC["nPeccLo"] != MAC["nPeccHi"], "degenerate range"
assert float(MAC["nKwrongMax"]) < float(MAC["nKfixPipe"]) and float(MAC["nPermMax"]) < float(MAC["nKfixPipe"]), "the text says no wrong period and no shuffle reaches the observed K"
assert float(MAC["nHoneLRtime"]) > float(MAC["nHoneLRtimeLT"]), "the text says the dynamical delays weaken the timing argument against H1"
assert float(MAC["nMbRadLo"]) < float(MAC["nMbRad"]) < float(MAC["nMbRadHi"])

with open(f"{OUT}/numbers.tex", "w", encoding="utf-8") as fh:
    fh.write("% written by paper/make_tables_v4.py on " + TODAY + "; do not edit\n")
    for k, v in MAC.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
with open(f"{OUT}/numbers_listing.txt", "w", encoding="utf-8") as fh:
    for k, v in MAC.items():
        fh.write(f"{k} = {v}\n")
print(f"{len(MAC)} macros -> v4/numbers.tex; tab_ttimes.tex ({len(rows)} rows); tab_pred.tex")
for k, v in MAC.items():
    print(f"{k} = {v}")
