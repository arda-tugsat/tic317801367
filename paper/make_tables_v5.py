"""Numbers and tables of manuscript v5 (TIC 317801367 is a triple star; final version, organised by the physics).

The numbers of v5 are those of v4 plus a few that only v5 prints. This script therefore runs the code of make_tables_v4.py
unchanged (the same result files, the same asserts on the prose), with the output directory and the date replaced, and then adds
the v5 block below. make_tables_v4.py and paper/v4/ are not modified.

What the v5 block adds:
  (1) the class probabilities of Ab and the probabilities of the alternatives with the prior probabilities that use the measured
      recovery of the secondary-eclipse search (v4 printed the older priors and gave these as a variant);
  (2) the test planets as shares over eight starting positions (night3_planets_phases.py; sixth referee round, science M1/M2);
  (3) the injection test with transit times from three-body integrations (night3_inject_ttv.py; science M3);
  (4) small items of the sixth round (bounds rounded in the safe direction, percentages with one decimal, the two SDE values).

Output: paper/v5/numbers.tex, numbers_listing.txt, tab_ttimes.tex, tab_pred.tex, tab_injmap.tex
Run:    env -u PYTHONPATH <venv312>/python.exe -I -W ignore paper/make_tables_v5.py
"""
import sys

PROJ5 = "C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
TODAY5 = "2026-12-05"
_src = open(f"{PROJ5}/paper/make_tables_v4.py", encoding="utf-8").read()
for _a, _b in (('OUT = f"{PROJ}/paper/v4"', 'OUT = f"{PROJ}/paper/v5"'), ('TODAY = "2026-12-04"', f'TODAY = "{TODAY5}"')):
    assert _src.count(_a) == 1, _a
    _src = _src.replace(_a, _b)
_cut = 'with open(f"{OUT}/numbers.tex", "w", encoding="utf-8") as fh:'
assert _src.count(_cut) == 1
exec(compile(_src[:_src.index(_cut)], f"{PROJ5}/paper/make_tables_v4.py", "exec"), globals())
assert OUT.endswith("/paper/v5") and TODAY == TODAY5
N_V4 = len(MAC)

# =========================================================================================== the v5 block
fl1 = lambda x_: pc(np.floor(1000 * x_) / 1000, 1)                 # a lower bound: rounded down
ce2 = lambda x_: pc(np.ceil(1e4 * x_) / 1e4, 2)                    # an upper bound: rounded up

# ---- (1a) classes of Ab with the priors that use the measured recovery of the secondary-eclipse search
SPC, SPCS = _spc, _spcs; SSHP = R("dr4_night2_synthesis_radius_shift_prior_corr.json")
assert SPC["flags"] == ["prior_corr"] and SPCS["flags"] == ["prior_corr", "radius_sys"] and SSHP["flags"] == ["prior_corr", "radius_shift"]
assert abs(SSHP["radius_shift_fraction"] - _rs["k_systematic_fraction"]) < 1e-12 and abs(SPCS["radius_systematic_fraction"] - _sv2["radius_systematic_fraction"]) < 1e-12
_p3 = SPC["prior_radius_divided_out"]; assert abs(sum(_p3.values()) - 1) < 1e-9
M("nFvPriStarR", pc(_p3["star"], 1)); M("nFvPriGPR", pc(_p3["planet"], 1)); M("nFvPriBDR", pc(_p3["brown dwarf"], 1))
assert abs(sum(float(MAC[k_].rstrip("\\%")) for k_ in ("nFvPriStarR", "nFvPriGPR", "nFvPriBDR")) - 100) < 0.05
# the priors of the text (with the radius) are those of the corrected calibration; the three classes without the pair must be in the same ratio after the radius likelihood is removed
# The class probabilities are Monte Carlo sums. One run (seed 5; 60 000 and 120 000 draws: the stored files SPC, SPCS, SSHP) scatters
# by 0.02-0.03 percentage points, more than the last printed digit (science referee 7, M1). v5 prints the means over six seeds of
# 2 000 000 draws (night3_class_mc.py, which runs the unchanged code of night2_synthesis.py). Rules, fixed before the runs (log,
# 2026-12-05 04:39): R1 a bound is the extreme over the combinations of mean -+ 3 standard errors, rounded in the safe direction;
# R2 a value without a bound word keeps a decimal only if 3 standard errors are below half a unit of it.
_MCS = R("dr4_night3_class_mc.json"); assert _MCS["N"] == 2000000
def _mc(tag_, flags_):
    m_, e_ = R(f"class_mc/dr4_night3_synthesis{tag_}_mean.json"), R(f"class_mc/dr4_night3_synthesis{tag_}_se.json")
    assert m_["flags"] == flags_ and m_["mc"]["seeds"] == [21, 22, 23, 24, 25, 26] and m_["mc"]["N_main"] == m_["mc"]["N_age"] == 2000000
    runs_ = [R(f"class_mc/dr4_night3_synthesis{tag_}_seed{s_}_N2000000.json") for s_ in m_["mc"]["seeds"]]
    assert all(r_["flags"] == flags_ and r_["mc"]["N_main"] == 2000000 for r_ in runs_)
    return m_, e_, runs_
MPC, EPC, RPC = _mc("_prior_corr", ["prior_corr"]); MPCS, EPCS, RPCS = _mc("_radius_sys_prior_corr", ["prior_corr", "radius_sys"]); MSHP, ESHP, RSHP = _mc("_radius_shift_prior_corr", ["prior_corr", "radius_shift"])
assert abs(MPCS["radius_systematic_fraction"] - SPCS["radius_systematic_fraction"]) < 1e-12 and abs(MSHP["radius_shift_fraction"] - SSHP["radius_shift_fraction"]) < 1e-12
assert all(abs(MPC["prior_radius_divided_out"][c_] - _p3[c_]) < 1e-12 for c_ in _p3), "the priors are not Monte Carlo quantities"
_rw = lambda d_, kind_: d_["age_sensitivity"][kind_]["rows"]
def _lob(m_, e_, kind_):
    """R1: the lower bound of the star probability over the combinations"""
    assert len(_rw(m_, kind_)) == int(MAC["nNcomb"]) and set(_rw(m_, kind_)) == set(_rw(e_, kind_))
    return min(_rw(m_, kind_)[k_]["star"] - 3 * _rw(e_, kind_)[k_]["star"] for k_ in _rw(m_, kind_))
def _upb(m_, e_, kind_, cls_):
    return max(_rw(m_, kind_)[k_][cls_] + 3 * _rw(e_, kind_)[k_][cls_] for k_ in _rw(m_, kind_))
def _r2(x_, se_, nmax_=2):
    """R2: the value in per cent with the largest number of decimals (at most nmax_) for which 3 standard errors stay below half a unit"""
    for n_ in range(nmax_, -1, -1):
        if 3 * 100 * se_ < 0.5 * 10 ** (-n_):
            return pc(x_, n_)
    raise AssertionError(("Monte Carlo error too large to print", x_, se_))
_flo = lambda x_: np.floor(1000 * x_) / 1000; _cei = lambda x_: np.ceil(1e4 * x_) / 1e4
_ckm, _cke = MPC["classes"][key0]["K_only_radius_free_prior"], EPC["classes"][key0]["K_only_radius_free_prior"]
_bdK = [(v_["K_only_radius_free_prior"]["brown dwarf"], EPC["classes"][k_]["K_only_radius_free_prior"]["brown dwarf"]) for k_, v_ in MPC["classes"].items()]; assert len(_bdK) == int(MAC["nNcomb"])
# Eighth referee round (science M1, m1, m7): the same model integrated without random numbers (night3_class_quad.py). Rules, fixed
# before the run (log, 2026-12-05 07:59): Q1 every printed limit must hold against the exact value of both mass interpolations;
# Q2 a value without a bound word is the exact value of the adopted interpolation, and the Monte Carlo mean must agree with it within
# 5 standard errors; Q3 the range of the velocity-only number is the floor and the ceiling of the exact extremes.
_QD = R("dr4_night3_class_quad.json"); _QC = _QD["controls"]; _QK = R("dr4_night3_class_quad_mc_check.json")
assert _QC["radius_function"]["passed"] and _QC["radius_function"]["n_compared"] == 20 and _QC["two_resolutions_max_abs_diff"] < 1e-6
assert len(_QK) == 6 and all(v_["ks_p"] > 0.01 and v_["max_abs_diff_points"] < 0.01 for v_ in _QK.values()), "the Monte Carlo means must scatter around the integrals as their standard errors say (Student t), and by less than 0.01 points"
_qs = lambda t_, mi_: _QD["sets"][t_][f"mass_{mi_}__age_log"]
_qk, _qkl = _qs("_prior_corr", "lin")["K_only"], _qs("_prior_corr", "log")["K_only"]
assert set(_qk) == set(MPC["classes"]) and max(abs(_qk[k_]["brown dwarf"] - _qkl[k_]["brown dwarf"]) for k_ in _qk) < 1e-12, "the velocity-only number does not use a radius"
assert all(abs(_qk[k_]["brown dwarf"] - v_["K_only_radius_free_prior"]["brown dwarf"]) < 5 * EPC["classes"][k_]["K_only_radius_free_prior"]["brown dwarf"] for k_, v_ in MPC["classes"].items()), "Q2"
_kb = _qk[key0]["brown dwarf"]; _kbx = [v_["brown dwarf"] for v_ in _qk.values()]; assert len(_kbx) == int(MAC["nNcomb"]) and abs((1000 * _kb) % 1 - 0.5) > 1e-3
print(f"velocity-only brown dwarf: exact {100 * _kb:.4f} % (Monte Carlo mean {100 * _ckm['brown dwarf']:.4f} +- {100 * _cke['brown dwarf']:.4f}, which printed {_r2(_ckm['brown dwarf'], _cke['brown dwarf'], 1)}); exact range {100 * min(_kbx):.4f}-{100 * max(_kbx):.4f} %")
M("nFvKonlyBD", pc(_kb, 1)); M("nFvKonlyBDlo", pc(np.floor(1000 * min(_kbx)) / 1000, 1)); M("nFvKonlyBDhi", pc(np.ceil(1000 * max(_kbx)) / 1000, 1))
assert all(m_ - 3 * e_ >= np.floor(1000 * min(_kbx)) / 1000 and m_ + 3 * e_ <= np.ceil(1000 * max(_kbx)) / 1000 for m_, e_ in _bdK), "the printed range also covers every Monte Carlo mean with three standard errors"
assert float(MAC["nFvKonlyBD"].rstrip("\\%")) < float(MAC["nPhblPipe"].rstrip("\\%")), "the text says: lower than the probability that the same velocities give without class priors"
_mn5 = lambda d_, kind_: min(v_["star"] for v_ in _rw(d_, kind_).values())
_dl, _se3 = [], []
# The model radii are interpolated in the BHAC15 table linearly in the mass. Linear in log mass is as good a choice and moves the
# class probabilities by about 0.02 percentage points (found with the value of science referee 7; night3_class_mc_interp.py repeats
# the converged runs with it). Rules, fixed before the runs (log, 2026-12-05 06:12): I1 a printed limit is the less favourable of the
# two interpolations; I2 a value without a bound word keeps a decimal only if both print the same.
_LI = R("dr4_night3_class_mc_loginterp.json"); assert _LI["N"] == 2000000 and _LI["seeds_variant"] == [21, 22, 23, 24]
_LT = ("_prior_corr", "_radius_sys_prior_corr", "_radius_shift_prior_corr"); assert set(_LI["sets"]) == set(_LT) and all(_LI["sets"][t_]["seeds_mass"] == [21, 22, 23, 24, 25, 26] for t_ in _LT)
_ichg = []
def _nd(x_, se_, y_, sy__, nmax_=2):
    """R2 and I2: the largest number of decimals (at most nmax_) at which 3 standard errors of both interpolations stay below half a unit and both print the same value"""
    for n_ in range(nmax_, -1, -1):
        if 3 * 100 * max(se_, sy__) < 0.5 * 10 ** (-n_) and pc(x_, n_) == pc(y_, n_):
            return n_
    raise AssertionError(("the two interpolations agree at no printed digit", x_, y_))
for kind, tag in (("gaia_flame", "Flame"), ("uniform", "Unif"), ("log_uniform", "Log")):
    st_, gp_, bd_ = _lob(MPC, EPC, kind), _upb(MPC, EPC, kind, "planet"), _upb(MPC, EPC, kind, "brown dwarf"); sy_, sh_ = _lob(MPCS, EPCS, kind), _lob(MSHP, ESHP, kind)
    _a, _as, _ah = (_LI["sets"][t_]["mass"][kind] for t_ in _LT); _b, _bs, _bh = (_LI["sets"][t_]["log_mass"][kind] for t_ in _LT); assert _a["n_rows"] == _b["n_rows"] == int(MAC["nNcomb"])
    assert max(abs(_a["star_min_minus_3se"] - st_), abs(_a["planet_max_plus_3se"] - gp_), abs(_a["bd_max_plus_3se"] - bd_), abs(_as["star_min_minus_3se"] - sy_), abs(_ah["star_min_minus_3se"] - sh_)) < 1e-12, "the summary of night3_class_mc_interp.py must reproduce the limits of the adopted interpolation"
    _lin = (st_, gp_, bd_, sy_, sh_)
    st_, gp_, bd_, sy_, sh_ = min(st_, _b["star_min_minus_3se"]), max(gp_, _b["planet_max_plus_3se"]), max(bd_, _b["bd_max_plus_3se"]), min(sy_, _bs["star_min_minus_3se"]), min(sh_, _bh["star_min_minus_3se"])     # I1
    _ichg += [(kind, n_, f_(x_), f_(y_)) for n_, x_, y_, f_ in zip(("star", "planet", "brown dwarf", "star, radius uncertain", "star, radius larger"), _lin, (st_, gp_, bd_, sy_, sh_), (fl1, ce2, ce2, fl1, fl1)) if f_(x_) != f_(y_)]
    M(f"nFvStar{tag}", fl1(st_)); M(f"nFvAgeGP{tag}", ce2(gp_)); M(f"nFvAgeBD{tag}", ce2(bd_)); M(f"nFvStar{tag}Sys", fl1(sy_)); M(f"nFvStar{tag}Shift", fl1(sh_))
    # every single converged run obeys the printed bounds (and so does the mean of every combination, by construction)
    for runs_, lo_ in ((RPC, st_), (RPCS, sy_), (RSHP, sh_)):
        assert all(_mn5(r_, kind) >= _flo(lo_) for r_ in runs_), ("a single run falls below the printed lower bound", kind, tag)
    assert all(max(v_["planet"] for v_ in _rw(r_, kind).values()) <= _cei(gp_) and max(v_["brown dwarf"] for v_ in _rw(r_, kind).values()) <= _cei(bd_) for r_ in RPC), ("a single run exceeds a printed upper bound", kind)
    # the single run that v5 printed before lies within the scatter of such runs around the converged value
    assert abs(_mn5(SPC, kind) - _mn5(MPC, kind)) < 1.5e-3 and abs(_mn5(SPCS, kind) - _mn5(MPCS, kind)) < 1.5e-3 and abs(_mn5(SSHP, kind) - _mn5(MSHP, kind)) < 1.5e-3
    # the adopted combination (R2)
    r0_, e0_ = _rw(MPC, kind)[key0], _rw(EPC, kind)[key0]; assert abs(r0_["star"] + r0_["planet"] + r0_["brown dwarf"] - 1) < 1e-9 and r0_["star"] >= _mn5(MPC, kind)
    q_ = _b["adopted"]; assert all(abs(_a["adopted"][c_]["mean"] - r0_[c_]) < 1e-12 and abs(_a["adopted"][c_]["se"] - e0_[c_]) < 1e-12 for c_ in ("star", "planet", "brown dwarf"))
    _top = min(r0_["star"] - 3 * e0_["star"], q_["star"]["mean"] - 3 * q_["star"]["se"]) > 0.9999
    _ns, _nb = _nd(r0_["star"], e0_["star"], q_["star"]["mean"], q_["star"]["se"]), _nd(r0_["brown dwarf"], e0_["brown dwarf"], q_["brown dwarf"]["mean"], q_["brown dwarf"]["se"], 3 if max(r0_["brown dwarf"], q_["brown dwarf"]["mean"]) < 5e-4 else 2)
    if not _top: _ns = _nb = min(_ns, _nb)                              # star and brown dwarf of one row are complements: the same number of decimals
    _ichg += [(kind, "adopted, decimals", _r2(r0_["star"], e0_["star"]), pc(r0_["star"], _ns))] if not _top and _r2(r0_["star"], e0_["star"]) != pc(r0_["star"], _ns) else []
    M(f"nFvAgeStarAd{tag}", r"$>$99.99\%" if _top else pc(r0_["star"], _ns))
    assert max(r0_["planet"] + 3 * e0_["planet"], q_["planet"]["mean"] + 3 * q_["planet"]["se"]) < 1e-6; M(f"nFvAgeGPAd{tag}", r"$<$0.0001\%")
    M(f"nFvAgeBDAd{tag}", pc(r0_["brown dwarf"], _nb))
    assert _mn5(MPCS, kind) < _mn5(MPC, kind) < _mn5(MSHP, kind), "the text says: the further uncertainty lowers the limits, a larger radius raises them"
    assert _bs["star_min"] < _b["star_min"] < _bh["star_min"], "the same order with the other interpolation"
    _dl += [_mn5(MPC, kind) - _mn5(MPCS, kind), _b["star_min"] - _bs["star_min"]]; _se3 += [3 * 100 * max(v_["star"] for v_ in _rw(e_, kind).values()) for e_ in (EPC, EPCS, ESHP)] + [3 * 100 * x_["largest_se"]["star"] for x_ in (_b, _bs, _bh)]
M("nFvAgeSysDelta", f(np.ceil(1000 * max(_dl)) / 10, 1))
assert _mn5(MPC, "log_uniform") <= _mn5(MPC, "uniform") <= _mn5(MPC, "gaia_flame"), "the abstract calls the log-uniform prior the least favourable"
assert float(MAC["nFvStarLog"].rstrip("\\%")) <= float(MAC["nFvStarUnif"].rstrip("\\%")) <= float(MAC["nFvStarFlame"].rstrip("\\%")) and float(MAC["nFvStarLogSys"].rstrip("\\%")) < float(MAC["nFvStarLog"].rstrip("\\%"))
assert all(float(MAC[f"nFvStar{t_}"].rstrip("\\%")) - float(MAC[f"nFvStar{t_}Sys"].rstrip("\\%")) <= float(MAC["nFvAgeSysDelta"]) + 1e-9 for t_ in ("Unif", "Log")), "the text says: lowers these limits by at most ... percentage points, to ..."
MW("nFvMcSeedsLog", len(_LI["seeds_variant"])); print("printed limits that the second interpolation changes (I1, I2):", _ichg)
# I4: the masses that use the same radii, at the printed digit
for _k, _mac, _i in (("mass_K_and_radius_adopted", "nMbComb", 2),):
    _ml, _mg = _LI["sets"]["_prior_corr"]["mass_" + _k][_i][0], _LI["sets"]["_prior_corr"]["log_mass_" + _k][_i][0]
    print(f"I4 {_k}: printed {MAC[_mac]}; converged, linear in mass {_ml:.4f}; linear in log mass {_mg:.4f}"); assert abs(_ml - float(MAC[_mac])) < 0.0015 and abs(_mg - float(MAC[_mac])) < 0.0015
_rl, _rg = _LI["sets"]["_prior_corr"]["mass_mass_from_radius_alone"], _LI["sets"]["_prior_corr"]["log_mass_mass_from_radius_alone"]
print("I4 mass from the radius alone (16, 50, 84 %): linear in mass", [round(v_[0], 4) for v_ in _rl[1:4]], "| linear in log mass", [round(v_[0], 4) for v_ in _rg[1:4]])
assert f(_rl[2][0], 3) == f(_rg[2][0], 3) == MAC["nMbRad"] and f(_rl[3][0], 3) == f(_rg[3][0], 3) == MAC["nMbRadHi"] and abs(_rl[1][0] - float(MAC["nMbRadLo"])) < 0.001 and abs(_rg[1][0] - float(MAC["nMbRadLo"])) < 0.001, "the mass from the radius alone does not depend on the interpolation at the printed digit (its lower end sits at a rounding edge: 0.1055 and 0.1054)"
MW("nFvMcSeeds", len(RPC)); M("nFvMcErr", f(np.ceil(100 * max(_se3)) / 100, 2)); assert max(_se3) < 0.03, "the note of the class table says: three standard errors are at most this many percentage points"
# Q1: every printed limit against the exact values of both mass interpolations; the adopted rows against the exact values
_pv = lambda k_: float(MAC[k_].rstrip("\\%")); _qmarg = {}
for kind, tag in (("gaia_flame", "Flame"), ("uniform", "Unif"), ("log_uniform", "Log")):
    for mi_ in ("lin", "log"):
        e_, es_, eh_ = (_qs(t_, mi_)["extremes"][kind] for t_ in _LT)
        for n_, v_ in (("star", 100 * e_["star_min"] - _pv(f"nFvStar{tag}")), ("planet", _pv(f"nFvAgeGP{tag}") - 100 * e_["planet_max"]), ("brown dwarf", _pv(f"nFvAgeBD{tag}") - 100 * e_["bd_max"]),
                       ("star, radius uncertain", 100 * es_["star_min"] - _pv(f"nFvStar{tag}Sys")), ("star, radius larger", 100 * eh_["star_min"] - _pv(f"nFvStar{tag}Shift"))):
            _qmarg[(kind, mi_, n_)] = v_
        a_ = _qs("_prior_corr", mi_)["rows"][kind][key0]; ps_, pb_ = MAC[f"nFvAgeStarAd{tag}"], MAC[f"nFvAgeBDAd{tag}"]; _dec = lambda s_: len(s_.rstrip("\\%").split(".")[1])
        assert (a_["star"] > 0.9999) if ps_.startswith("$>$") else (pc(a_["star"], _dec(ps_)) == ps_), ("Q2: adopted row, star", kind, mi_, a_["star"], ps_)
        assert pc(a_["brown dwarf"], _dec(pb_)) == pb_ and a_["planet"] < 1e-6, ("Q2: adopted row", kind, mi_, a_, pb_)
assert min(_qmarg.values()) > 0, ("Q1: a printed limit does not hold against the exact value", min(_qmarg, key=_qmarg.get))
print("Q1: smallest margins of the printed limits against the exact values (percentage points):", sorted((round(v_, 4), k_) for k_, v_ in _qmarg.items())[:4])
# science m1: the radii between the tabulated ages are linear in log age; a test that leaves one age out, and the limits with radii linear in age
_iso = _QD["leave_one_isochrone_out"]["rows"]; assert len(_iso) == 14 and min(min(r_["masses"]) for r_ in _iso) == 0.05 and max(max(r_["masses"]) for r_ in _iso) == 0.2 and all(len(r_["masses"]) >= 11 for r_ in _iso)
assert all(r_["lin_age_mean"] >= r_["log_age_mean"] - 1e-4 for r_ in _iso) and min(r_["log_age_mean"] for r_ in _iso) > -1e-3, "the text says: the interpolation gives radii too large; linear in the age more so"
M("nFvIsoLogMax", pc(np.ceil(1000 * max(r_["log_age_mean"] for r_ in _iso)) / 1000, 1)); M("nFvIsoLinMax", pc(np.ceil(1000 * max(r_["lin_age_mean"] for r_ in _iso)) / 1000, 1))
_qa = lambda t_, mi_, ai_, k_, q_: _QD["sets"][t_][f"mass_{mi_}__age_{ai_}"]["extremes"][k_][q_]
_dage = {(t_, mi_, k_, q_): 100 * (_qa(t_, mi_, "lin", k_, q_) - _qa(t_, mi_, "log", k_, q_)) for t_ in _LT for mi_ in ("lin", "log") for k_ in ("gaia_flame", "uniform", "log_uniform") for q_ in ("star_min", "planet_max", "bd_max")}
assert all(v_ < 1e-3 for k_, v_ in _dage.items() if k_[3] == "star_min") and all(v_ > -1e-3 for k_, v_ in _dage.items() if k_[3] == "bd_max"), "the text says: larger model radii work against the star"
M("nFvIsoLinShift", f(np.ceil(100 * max(abs(v_) for v_ in _dage.values())) / 100, 2)); print("largest change of a limit with radii linear in age:", max(_dage.items(), key=lambda kv_: abs(kv_[1])))
assert all(100 * _qa("_prior_corr", mi_, "lin", "log_uniform", "star_min") >= _pv("nFvStarLog") and 100 * _qa("_radius_sys_prior_corr", mi_, "lin", "uniform", "star_min") >= _pv("nFvStarUnifSys") for mi_ in ("lin", "log")), "the limits of the abstract hold with radii linear in age as well"
# science m2: the 3-Gyr table has no entry at 0.12 solar masses; the text gives tabulated values and the mass to two decimals
_tb = S.bhac15("BHAC15_iso.2mass", 3.0); _tm = [round(float(x_), 3) for x_ in _tb[:, 0]]; assert 0.12 not in _tm and all(m_ in _tm for m_ in (0.10, 0.11, 0.13))
M("nFvBHRthirteen", f(float(_tb[_tm.index(0.13), 4]), 3)); assert f(float(_tb[_tm.index(0.10), 4]), 3) == MAC["nBHRten"] and f(float(_tb[_tm.index(0.11), 4]), 3) == MAC["nBHReleven"]
_o3 = np.argsort(_tb[:, 4]); _mlin = float(np.interp(Rc[2], _tb[_o3, 4], _tb[_o3, 0])); _mlog = float(np.exp(np.interp(Rc[2], _tb[_o3, 4], np.log(_tb[_o3, 0]))))
M("nFvMbRadAbout", f(_mlin, 2)); assert f(_mlin, 2) == f(_mlog, 2) and f(_mlin, 3) == MAC["nMbRadNoInfl"], (_mlin, _mlog)
# the single runs with the original sample sizes scatter as the referee found (reproduction of his finding; seeds 5-9)
_s1 = [v_["log_uniform"]["star_min"] for v_ in _MCS["single_seeds_original_sizes_prior_corr"].values()]; assert len(_s1) == 5 and abs(_s1[0] - _mn5(SPC, "log_uniform")) < 1e-12
assert min(_s1) < 0.958 < max(_s1), "the printed 'at least 95.8%' of the first v5 build held in some seeds and failed in others"
assert all(v_ >= _flo(_lob(MPC, EPC, "log_uniform")) for v_ in _s1), "even the small single runs stay above the printed bound"
# the share of the log-uniform prior below 0.3 Gyr is known in closed form; the Monte Carlo value must agree with it
_yl = np.log(0.3 / 0.05) / np.log(6.0 / 0.05); _ym, _ye = MPC["age_sensitivity"]["log_uniform"]["prior_P_age_lt_0p3"], EPC["age_sensitivity"]["log_uniform"]["prior_P_age_lt_0p3"]
assert abs(_ym - _yl) < 4 * _ye + 1e-9, (_ym, _yl, _ye); M("nFvYoungPriLog", pc(_yl, 1))
assert "return np.exp(rng.uniform(np.log(0.05), np.log(6.0), n))" in open(f"{PROJ}/src/dr4/night2_synthesis.py", encoding="utf-8").read(), "the age range of the log-uniform prior"

# ---- (1b) the alternatives H2 and H3 with these priors (pairs of H3 selected with the same recovery)
_hc5 = _h3s["corrected_selection"]; _dg5 = _hc5["delta_G_of_pair"]
M("nFvHthreeDGlo", f(_dg5[0], 1)); M("nFvHthreeDGmed", f(_dg5[1], 1)); M("nFvHthreeDGhi", f(_dg5[2], 1)); M("nFvHthreeN", th(_hc5["n"])); M("nFvHthreeMtwo", f(_hc5["selection"]["m2"][0], 2))
_pf5 = 1 - H2_["P_H2_mass_interval_prior_without_colour"] - _pcs["P_H3"]; assert _pf5 > 0.99; M("nFvPonFmass", pc(np.floor(_pf5 * 100) / 100, 0))
assert _pcs["P_on_F"] > _pf5, "the text says: less with a prior built from the astrometric orbit"
_lc5 = _hc5["LR_colour"]
M("nFvHaltColFactor", int(np.floor(1.0 / max(max(H2_["cmd"]["LR_by_prior"][k_], _lc5[k_]) for k_ in (EXN, EXB, EXU)))))
M("nFvHaltColNoExtLo", int(np.floor(1.0 / max(H2_["cmd"]["LR_at_AG_0"], _hc5["LR_colour_at_AG_0"])))); M("nFvHaltColNoExtHi", int(np.ceil(1.0 / min(H2_["cmd"]["LR_at_AG_0"], _hc5["LR_colour_at_AG_0"]))))
assert MAC["nFvHaltColNoExtLo"] != MAC["nFvHaltColNoExtHi"]

# ---- (1c) the outer orbit with even prior odds (the anomalies of DR2 and DR3 are parts of the same measurements)
_pdr, _pda = E["assumptions"]["P_det_real"], E["assumptions"]["P_det_artefact"]; _pri = pr["P_real"]
assert abs(_pri * _pdr / (_pri * _pdr + (1 - _pri) * _pda) - E["astrometry_only"]["P_real"]) < 1e-9, "the formula of the text must reproduce the stored posterior"
M("nFvPostEven", pc(0.5 * _pdr / (0.5 * _pdr + 0.5 * _pda), 1))

# ---- (1d) small items
M("nFvJitAd", f(rva["jitter"], 1))
_tic = host["tic"]; M("nFvMtic", f(_tic["mass"], 2)); M("nFvMticErr", f(_tic["e_mass"], 2))
_ms, _mse = float(MAC["nMstar"]), float(MAC["nMstarErr"])
assert all(abs(float(MAC[k_]) - _ms) <= _mse for k_ in ("nMflame", "nMphot", "nFvMtic")), "the text says: the adopted mass covers all three"
M("nFvPfaintZero", f"{100 - int(MAC['nPbrightZero'].rstrip(chr(92) + '%'))}\\%"); M("nFvPfaintZeroRaw", f"{100 - int(MAC['nPbrightZeroRaw'].rstrip(chr(92) + '%'))}\\%")
assert float(MAC["nFvPfaintZeroRaw"].rstrip("\\%")) < float(MAC["nPfaintAllRawLo"].rstrip("\\%")), "the text says: apart from the limiting case without dust"
# science m7 (i): the stability margin and the ratio of the periods with the adopted masses print as before
_mi5, _mb5, _ao5, _ai5, _eo5 = _MinS, float(mbC["M_B_dark"][2]), float(mbC["a_out_au"][2]), float(MAS["a_in_au"][2]), kep["e"]
_marg = (_ao5 * (1 - _eo5) / _ai5) / (2.8 * ((1 + _mb5 / _mi5) * (1 + _eo5) / np.sqrt(1 - _eo5)) ** 0.4)
assert f(_marg, 1) == MAC["nStabMargin"], (_marg, MAC["nStabMargin"])

# ---- (2) the test planets as shares over eight starting positions (night3_planets_phases.py; science referee 6, M1 and M2)
_mad = _pin["masscheck"]["masses_adopted"]; PH = R("dr4_night3_planets_phases.json"); assert PH["complete"], "the phase runs are not complete"
assert all(abs(PH["masses"][k_] - _mad[k_]) < 1e-12 for k_ in (0, 1, 2)), "the phase runs use the adopted masses"
NPH = PH["zones"]["A"]["n_phases"]; assert all(z_["n_phases"] == NPH for z_ in PH["zones"].values()) and NPH == 8; M("nFvPhN", _WORDS[NPH])
assert PH["zones"]["A"]["T_END_yr"] == pl["T_END_yr"] and PH["zones"]["S"]["T_END_yr"] == _pin["T_END_yr"]
_DEC = {"S": 3, "A": 2, "B": 2, "C": 1}
def _zone(z_):
    rows_ = PH["zones"][z_]["rows"]; ks_ = [r_["n_survive"] for r_ in rows_]; aa_ = [r_["a0"] for r_ in rows_]; assert aa_ == sorted(aa_) and all(r_["n"] == NPH for r_ in rows_)
    best_, i_ = (0, 0, 0), 0                      # the longest unbroken run of orbits on which all starting positions survive
    while i_ < len(ks_):
        if ks_[i_] == NPH:
            j_ = i_
            while j_ + 1 < len(ks_) and ks_[j_ + 1] == NPH:
                j_ += 1
            if j_ - i_ + 1 > best_[0]:
                best_ = (j_ - i_ + 1, i_, j_)
            i_ = j_ + 1
        else:
            i_ += 1
    _, i0_, i1_ = best_; other_ = [(aa_[k_], ks_[k_]) for k_ in range(len(ks_)) if ks_[k_] > 0 and not (i0_ <= k_ <= i1_)]
    return dict(a=aa_, k=ks_, run=(aa_[i0_], aa_[i1_]), i=(i0_, i1_), other=other_, rows=rows_)
def _clause(other_, dec_):
    """the orbits outside the unbroken run on which some starting positions survive, as words"""
    fa_ = lambda x_: f(x_, dec_)
    if not other_:
        return "on no other orbit that I tested does a test planet survive"
    seq_ = lambda xs_: xs_[0] if len(xs_) == 1 else ", ".join(xs_[:-1]) + " and " + xs_[-1]
    if len(other_) <= 4:
        return "at " + seq_([fa_(a_) for a_, _ in other_]) + "\\,au " + seq_([_WORDS[k_] for _, k_ in other_]) + " of the " + _WORDS[NPH] + (" survive" if len(other_) > 1 or other_[0][1] != 1 else " survives")
    ks_ = [k_ for _, k_ in other_]
    return f"on the {_WORDS[len(other_)] if len(other_) < len(_WORDS) else len(other_)} orbits from {fa_(other_[0][0])} to {fa_(other_[-1][0])}\\,au between {_WORDS[min(ks_)]} and " + (f"all {_WORDS[NPH]}" if max(ks_) == NPH else f"{_WORDS[max(ks_)]} of the {_WORDS[NPH]}") + " survive"
ZS, ZA, ZB, ZC = (_zone(z_) for z_ in "SABC"); PHZ = dict(S=ZS, A=ZA, B=ZB, C=ZC)
# inside the orbit of Ab
assert ZS["i"][0] == 0, "the text says: all survive within ... au"
M("nFvInAall", f(ZS["run"][1], 3)); _Pd1 = lambda a_: 365.25 * np.sqrt(a_ ** 3 / _mad[0]); M("nFvInPall", f(np.floor(100 * _Pd1(ZS["run"][1])) / 100, 2))
assert abs(_Pd1(ZS["run"][1]) - _ps["outermost_survivor_period_d"]) < 0.01 and float(MAC["nFvInPall"]) < float(MAC["nPinHWp"]) + 0.05
assert len(ZS["other"]) == 1 and ZS["other"][0][0] == ZS["a"][ZS["i"][1] + 1], "the text says: on the next orbit some survive, beyond it none"
M("nFvInAmix", f(ZS["other"][0][0], 3)); M("nFvInKmixw", _WORDS[ZS["other"][0][1]]); M("nFvInPmix", f(_Pd1(ZS["other"][0][0]), 1))
_tin = [t_ for r_ in ZS["rows"] if r_["n_survive"] == 0 for t_ in r_["t_lost"]]; assert len(_tin) == NPH * sum(1 for r_ in ZS["rows"] if r_["n_survive"] == 0); M("nFvInLostYr", int(np.ceil(max(_tin))))
assert max(_tin) <= 10, "the text says: lost within a few years"
# around the inner pair
M("nFvAAlo", f(ZA["run"][0], 2)); M("nFvAAhi", f(ZA["run"][1], 2)); M("nFvAPlo", f(Pk(ZA["run"][0], _MinS), 0)); M("nFvAPhi", f(Pk(ZA["run"][1], _MinS), 0)); M("nFvAOther", _clause(ZA["other"], 2))
M("nFvATin", int(round(Teq(ZA["run"][0]), -1))); M("nFvATout", int(round(Teq(ZA["run"][1]), -1)))
# the orbits around the pair inside the unbroken run: lost from all starting positions, or from some (the long end of the periodic search)
_ain = [r_ for r_ in ZA["rows"] if r_["a0"] < ZA["run"][0] - 1e-9]; _ain0 = [r_ for r_ in _ain if r_["n_survive"] == 0]; _ainm = [r_ for r_ in _ain if r_["n_survive"] > 0]
assert len(_ain0) == 1 and len(_ainm) == 2 and _ain0[0]["a0"] < _ainm[0]["a0"] < _ainm[1]["a0"], "the text says: one orbit inside the run loses all test planets, the next two keep some"
M("nFvAInZero", f(_ain0[0]["a0"], 2)); M("nFvAInZeroP", f(Pk(_ain0[0]["a0"], _MinS), 0)); M("nFvAInLostYr", int(np.ceil(max(t_ for t_ in _ain0[0]["t_lost"]))))
M("nFvAInMixA", " and ".join(f(r_["a0"], 2) for r_ in _ainm)); M("nFvAInMixP", " and ".join(f(Pk(r_["a0"], _MinS), 0) for r_ in _ainm)); M("nFvAInMixK", " and ".join(_WORDS[r_["n_survive"]] for r_ in _ainm))
assert Pk(_ainm[1]["a0"], _MinS) < 33.0 < Pk(ZA["run"][0], _MinS) and Pk(_ainm[0]["a0"], _MinS) > 25.0, "the text says: the two orbits with some survivors lie in the last period column of the search (25-33 d); the orbits on which all survive begin beyond its range"
_s0 = [r_ for r_ in ZS["rows"] if r_["n_survive"] == 0]; M("nFvInAlost", f(_s0[0]["a0"], 3)); M("nFvInPlost", f(_Pd1(_s0[0]["a0"]), 1)); assert MAC["nFvInAlost"] == MAC["nPinAfast"] and MAC["nFvInPlost"] == MAC["nPinPfast"] and _s0[-1]["a0"] == ZS["a"][-1]
# around B
assert ZB["i"][0] == 0; M("nFvBAhi", f(ZB["run"][1], 2)); M("nFvBOther", _clause(ZB["other"], 2))
# around all three
assert ZC["i"][1] == len(ZC["a"]) - 1, "the text says: all survive from ... au to the outermost orbit tested"
M("nFvCAlo", f(ZC["run"][0], 1)); M("nFvCAmax", f(ZC["a"][-1], 0)); M("nFvCOther", _clause(ZC["other"], 1))
_ci = [ZC["a"].index(a_) for a_, _ in ZC["other"]]; assert _ci == list(range(_ci[0], ZC["i"][0])), "the text says: on the orbits from ... to ... au (every orbit between the first survivor and the unbroken run)"
_Mtot = _MinS + float(mbC["M_B_dark"][2]); _PyC = lambda a_: np.sqrt(a_ ** 3 / _Mtot); _cany = min([ZC["run"][0]] + [a_ for a_, _ in ZC["other"]])
M("nFvCPallYr", f(np.floor(_PyC(ZC["run"][0])), 0)); M("nFvCPanyYr", f(np.floor(_PyC(_cany)), 0)); M("nFvCAany", f(_cany, 1))
assert _PyC(_cany) > float(MAC["nFvCPanyYr"]) and int(np.floor(_span / _PyC(_cany))) + 1 == 2 and _PyC(ZC["run"][0]) > _span, "the text says: periods above ... yr, so one transit, or at most two; where all survive the period exceeds the span of the data"
# the limits of Holman & Wiegert (1999) beside the edges found here
_hwp = [(ZA["run"][0], hw["P_inner_pair_au"]), (ZA["run"][1], hw["S_inner_pair_au"]), (ZB["run"][1], hw["S_tertiary_au"]), (ZC["run"][0], hw["P_triple_au"]), (ZS["run"][1], _pin["holman_wiegert_1999_S_au"])]
M("nFvHWpct", pc(np.ceil(100 * max(abs(a_ / b_ - 1) for a_, b_ in _hwp)) / 100, 0)); assert max(abs(a_ / b_ - 1) for a_, b_ in _hwp) < 0.25
# the losses over all runs: early ones and late ones (no single loss time is printed)
_tl = [t_ for z_ in "ABC" for r_ in PHZ[z_]["rows"] for t_ in r_["t_lost"] if t_ is not None]; _nrun = NPH * sum(len(PHZ[z_]["rows"]) for z_ in "ABC"); assert sum(len(PHZ[z_]["rows"]) for z_ in "ABC") == int(MAC["nStabN"])
M("nFvLostAll", th(len(_tl))); M("nFvRunsAll", th(_nrun)); M("nFvLostEarly", th(sum(t_ <= 10.0 for t_ in _tl))); MW("nFvLostLate", sum(t_ > 0.5 * pl["T_END_yr"] for t_ in _tl)); M("nFvLostEarlyPct", pc(sum(t_ <= 10.0 for t_ in _tl) / len(_tl), 0))
assert min(_tl) >= 10.0 - 1e-9, "the first check of the integration is after 10 yr"
# a ninth integration: the masses of the first solution (kept files), same starting positions as the installed run
_v1o = R("dr4_night2_planets_v1_first_solution_masses.json"); _v1i = R("dr4_night3_planets_inner_v1_first_solution_masses.json"); _off = []
for z_, parts_ in (("S", _v1i["particles"]), ("A", [p_ for p_ in _v1o["particles"] if p_["zone"] == "A"]), ("B", [p_ for p_ in _v1o["particles"] if p_["zone"] == "B"]), ("C", [p_ for p_ in _v1o["particles"] if p_["zone"] == "C"])):
    byA_ = {round(p_["a0"], 4): p_["t_lost"] is None for p_ in parts_}; assert len(byA_) == len(PHZ[z_]["a"])
    for a_, k_ in zip(PHZ[z_]["a"], PHZ[z_]["k"]):
        if (k_ == NPH and not byA_[round(a_, 4)]) or (k_ == 0 and byA_[round(a_, 4)]):
            _off.append((z_, a_, k_, byA_[round(a_, 4)]))
print("ninth integration (first-solution masses) against the eight:", _off)
# one orbit around the pair stands out: its survivors are excited, and the ninth integration loses its planet there
_inrun = [r_ for r_ in ZA["rows"] if ZA["run"][0] - 1e-9 <= r_["a0"] <= ZA["run"][1] + 1e-9]; _res = max(_inrun, key=lambda r_: max(r_["e_max_survivors"])); _oth = [max(r_["e_max_survivors"]) for r_ in _inrun if r_ is not _res]
assert len(_off) == 1 and _off[0][0] == "A" and abs(_off[0][1] - _res["a0"]) < 1e-9 and _off[0][2] == NPH, "the text says: the ninth integration differs on one orbit, the excited one, where it loses the planet"
M("nFvResA", f(_res["a0"], 2)); M("nFvResEmax", f(max(_res["e_max_survivors"]), 2)); M("nFvResNeigh", f(np.ceil(100 * max(_oth)) / 100, 2)); M("nFvResRatio", f(kep["P_d"] / Pk(_res["a0"], _MinS), 1))
assert max(_res["e_max_survivors"]) > 2 * max(_oth) and abs(kep["P_d"] / Pk(_res["a0"], _MinS) - 5) < 0.15, "the text says: about a fifth of the outer period; eccentricities well above those of the other orbits"
M("nFvNinthN", sum(1 for z_ in "SABC" for k_ in PHZ[z_]["k"] if k_ in (0, NPH)))
# reader m3: the last period column of the map (25-33 d) lies inside the orbits on which all starting positions survive
_lastc = (_mR >= 8) & (_mP >= _pe[-2]); assert f"{int(_mOK[_lastc].sum())}/{int(_lastc.sum())}" == MAC["nMapUe"] and _mP.max() < Pk(ZA["run"][0], _MinS)
# the single-event injections cover the orbits around the pair on which all starting positions survive
assert _is["periods_d"][0] <= Pk(ZA["run"][0], _MinS) + 1e-6 and Pk(ZA["run"][1], _MinS) <= _is["periods_d"][1] + 1e-6, "the single-event test must cover the surviving orbits around the pair"

# ---- (3) the first period column of the map with transit times from three-body integrations (night3_inject_ttv.py; science referee 6, M3)
_tv = R("dr4_night3_inject_ttv.json"); _tvs = _tv["summary"]; _tr = _tv["runs"]
assert _tv["n"] == 120 == len(_tr) and all(r_["cell"][1] == 0 for r_ in _tr) and all(abs(_tv["masses"][k_] - _mad[k_]) < 1e-12 for k_ in (0, 1, 2)), "the integrations of the injection test use the adopted masses"
assert abs(_tv["best_peak_without_injection"][0] - _im["best_peak_without_injection"][0]) < 1e-9
# (the run stored an empty "star" block, because the star is set in the worker processes only; the depth of every injection shows that the adopted star was used)
_mapall = {x_["i"]: x_ for x_ in _im["runs"]}; assert all(abs(r_["depth_ppm"] - _mapall[r_["i"]]["depth_ppm"]) < 1e-9 and abs(r_["depth_ppm"] - 1e6 * (r_["Rp"] / (_im["star"]["R"] * 109.1)) ** 2 * _tv["share"]) < 1e-6 for r_ in _tr)
_tR = np.array([r_["Rp"] for r_ in _tr]); _tP = np.array([r_["P"] for r_ in _tr]); _tT = np.array([r_["ttv"]["recovered"] for r_ in _tr]); _tL = np.array([r_["periodic"]["recovered"] for r_ in _tr])
_mapcol = {x_["i"]: x_ for x_ in _im["runs"] if x_["cell"][1] == 0}
assert all(abs(_mapcol[r_["i"]]["P"] - r_["P"]) < 1e-12 and abs(_mapcol[r_["i"]]["Rp"] - r_["Rp"]) < 1e-12 and _mapcol[r_["i"]]["recovered"] == r_["map_recovered"] for r_ in _tr), "the 120 jobs are those of the first period column of the map"
assert all(r_["ttv"]["recovered"] == (r_["ttv"]["recovered_plain"] and not r_["ttv"]["own_peak"]) for r_ in _tr)
_big = _tR >= 8; assert int(_big.sum()) == int(MAC["nMapUaN"]) and _tT[_big].all() and _tL[_big].all(), "the text says: all planets larger than 8 Earth radii are recovered with the integrated times, as with periodic ones"
M("nFvTtvN", int(_big.sum())); M("nFvTtvLo", f(np.floor(100 * _cplo(int(_tT[_big].sum()), int(_big.sum()))) / 100, 2)); assert MAC["nFvTtvLo"] == MAC["nMapUaLo"]
_six = _tR < 8; M("nFvTtvSix", f"{int(_tT[_six].sum())}/{int(_six.sum())}"); M("nFvTtvSixLin", f"{int(_tL[_six].sum())}/{int(_six.sum())}"); assert int(_six.sum()) == 24
_rms = np.array([r_["ttv_rms_min"] for r_ in _tr]); _mx = np.array([r_["ttv_max_min"] for r_ in _tr]); _lg = _tP >= _tvs["split_period_d"]
M("nFvTtvSplit", f(_tvs["split_period_d"], 1)); M("nFvTtvRmsHi", int(np.ceil(_rms.max()))); M("nFvTtvMaxHi", int(np.ceil(_mx.max()))); M("nFvTtvMaxLow", int(np.ceil(_mx[~_lg].max())))
assert _rms.argmax() == _mx.argmax() or _lg[_mx.argmax()], "the largest deviations belong to the longer periods"
assert _mx[~_lg].max() < _mx[_lg].max()
M("nFvTtvEmax", f(np.ceil(100 * max(r_["e_max"] for r_ in _tr)) / 100, 2))
_pairs = [(r_["ttv"]["best"][1], r_["periodic"]["best"][1]) for r_ in _tr if r_["Rp"] >= 8]; assert all(a_ is not None for a_, _ in _pairs)
M("nFvTtvSdeLower", sum(a_ < b_ for a_, b_ in _pairs)); M("nFvTtvSdeMed", f(np.median([a_ for a_, _ in _pairs]), 1)); M("nFvTtvSdeMedLin", f(np.median([b_ for _, b_ in _pairs]), 1))
assert int(MAC["nFvTtvSdeLower"]) == _tvs["sde_pairs"]["n_lower_with_ttv"] and float(MAC["nFvTtvSdeMed"]) < float(MAC["nFvTtvSdeMedLin"])
_nedge = int(((_tP > 3.3) & _big).sum()); MW("nFvTtvNedge", _nedge); assert 3 <= _nedge <= 12

# ---- (3b) more of the test with integrated transit times, and Table B1 with its middle block (reader m16: no empty last row)
M("nFvTtvNall", _tv["n"])
_dropb = [d_ for d_, r_ in zip([r_["periodic"]["best"][1] - r_["ttv"]["best"][1] for r_ in _tr], _tr) if r_["Rp"] >= 8 and r_["P"] >= _tvs["split_period_d"]]
assert len(_dropb) == int((_big & _lg).sum()) and np.median(_dropb) > 0; M("nFvTtvSdeDrop", f(np.median(_dropb), 1)); M("nFvTtvSdeDropMax", f(np.ceil(10 * max(_dropb)) / 10, 1))
_tab = open(f"{OUT}/tab_injmap.tex", encoding="utf-8").read().rstrip("\n").split("\n")
_k = next(i_ for i_, l_ in enumerate(_tab) if "Single-event scan" in l_); assert _tab[_k - 1].strip() == "\\hline" and _tab[-1].rstrip().endswith("\\\\")
_cells = {}
for r_ in _tr:
    _cells.setdefault(r_["cell"][0], []).append(r_["ttv"]["recovered"])
assert sorted(_cells) == [0, 1, 2, 3, 4] and all(len(v_) == _im["n_per_cell"] for v_ in _cells.values())
_cellsL = {}
for r_ in _tr:
    _cellsL.setdefault(r_["cell"][0], []).append(r_["periodic"]["recovered"])
_mid = ["\\multicolumn{6}{c}{\\textit{The 1--3.5\\,d column with integrated transit times}} \\\\",
        "Radius ($\\rearth$) & " + " & ".join(_REd(_re[i_], _re[i_ + 1]) for i_ in (4, 3, 2, 1, 0)) + " \\\\", "\\hline",
        "Integrated & " + " & ".join(str(int(sum(_cells[i_]))) for i_ in (4, 3, 2, 1, 0)) + " \\\\",
        "Periodic twins & " + " & ".join(str(int(sum(_cellsL[i_]))) for i_ in (4, 3, 2, 1, 0)) + " \\\\", "\\hline"]
assert int(sum(_cellsL[0])) == int(_tL[_six].sum()) and int(sum(_cells[0])) == int(_tT[_six].sum())
_tab = _tab[:_k] + _mid + _tab[_k:]; _tab[-1] = _tab[-1].rstrip()[:-2].rstrip()            # the last row carries no row end: deluxetable adds one, and a second gives an empty row
open(f"{OUT}/tab_injmap.tex", "w", encoding="utf-8", newline="\n").write("\n".join(_tab) + "\n")

# ---- (4) small items of the sixth round
# reader m1: the strongest peak of the periodic search has two SDE values because two search grids were used (night3_sde_check.py)
_sd = R("dr4_night3_sde_check.json"); assert _sd["reproduces_carried"], "the SDE carried from the first search must be reproduced"
assert all(abs(_sd[f"stored/{g_}"]["sde"] - _sd[f"rebuilt/{g_}"]["sde"]) < 1e-6 and abs(_sd[f"stored/{g_}"]["P"] - _sd[f"rebuilt/{g_}"]["P"]) < 1e-9 for g_ in ("search", "inject")), "the rebuilt light curve must equal the stored one"
M("nFvSdeSearch", f(_sd["rebuilt/search"]["sde"], 1)); M("nFvSdeInj", f(_sd["rebuilt/inject"]["sde"], 1)); M("nFvBlsP", f(_sd["rebuilt/search"]["P"], 2)); M("nFvBlsNbins", th(_sd["rebuilt/search"]["n_bins"])); M("nFvBlsBase", f(_sd["rebuilt/search"]["base_d"], 1))
assert MAC["nFvSdeInj"] == MAC["nMapPeakSDE"] and _sd["rebuilt/search"]["sde"] >= 7 > _sd["rebuilt/inject"]["sde"] and _sd["rebuilt/search"]["n_transits"] == 3
# science m4, reader m8: shares of 200 with one decimal (Python rounds halves to the even digit)
for k_, nm_ in (("6", "Six"), ("8", "Eight"), ("10", "Ten"), ("12", "Twelve")):
    b_ = _sb[k_]; M(f"nFvSing{nm_}Pct", f"{1000 * b_['flagged'] // b_['n'] / 10:.1f}\\%"); assert (1000 * b_["flagged"]) % b_["n"] == 0
# science m9: around the pair the duration of a transit varies with the motion of the F star
_vF = float(MAC["nKfixPipe"]) / np.sin(np.radians(fit["inc_deg"][1])); _vp = lambda a_: 29.7847 * np.sqrt(_MinS / a_)
M("nFvSingDurLo", pc(_vF / _vp(sa["widest_stable_run"][0]), 0)); M("nFvSingDurHi", pc(_vF / _vp(sa["widest_stable_run"][1]), 0))
_dl_ = np.array([x_["dur_h"] for x_ in _is["runs"]]); M("nFvSingLongPct", pc(float((_dl_ > 10).mean()), 0)); M("nFvSingDurMed", f(np.median(_dl_), 1))
# the date of the catalogue queries of Appendix C (a recorded fact; the build date is not the query date)
M("nFvQueryDate", "2026 December 4")


# ---- (5) seventh referee round (the first review of v5)
# science m8: the range of the planet probability over the alternatives of the light-curve analysis, rescaled with the two factors of
# the measured recovery of the secondary-eclipse search (the rescaling of night3_secfactor_recovery.py, applied to every alternative)
_jv = R("joint_v32_317801367.json"); _fs5, _fv5 = _sf["ratio_SEB"], _sf["ratio_VLMS"]
def _resc(c_):
    s0_ = c_["GP"] + c_["BD"] + c_["VLMS"] + c_["SEB"]
    return c_["GP"] * s0_ / (c_["GP"] + c_["BD"] + c_["VLMS"] * _fv5 + c_["SEB"] * _fs5)
assert abs(_resc(_sf["prior_first_analysis"]) - _sf["prior_with_corrected_recovery"]["GP"]) < 1e-9, "the rescaling must reproduce the stored corrected prior"
_altc = [_jv["cases"][n_] for n_ in _jv["alt_cases"]]; _go = [c_["GP"] for c_ in _altc]; _gn = [_resc(c_) for c_ in _altc]
assert abs(min(_go) - _jv["range_alternatives"]["GP"][0]) < 1e-12 and abs(max(_go) - _jv["range_alternatives"]["GP"][1]) < 1e-12 and pc(min(_go), 0) == MAC["nOldPGPloPct"] and pc(max(_go), 0) == MAC["nOldPGPhiPct"]
M("nFvPGPaltLo", pc(min(_gn), 0)); M("nFvPGPaltHi", pc(max(_gn), 0)); assert min(_gn) < _sf["prior_with_corrected_recovery"]["GP"] < max(_gn)

# reader M2: the three inputs of the probability that the outer orbit is real
_pv2 = R("dr4_predictions_v2_nominal.json")["h1"]; assert E["assumptions"]["source"] == "dr4_predictions_v2_nominal.json" and _pv2["P_det"] == 1.0 and _pdr == 0.99
M("nFvPdetN", _pv2["n"])
_pcs5 = pr["outcomes"]; _tr5 = [v_ for k_, v_ in _pcs5.items() if k_.startswith("triple star")][0]; _bi5 = [v_ for k_, v_ in _pcs5.items() if k_.startswith("binary star")][0]
assert pc(_tr5 / (_tr5 + _bi5), 0) == MAC["nPriCompStar"]
_prs = _tr5 / (_tr5 + _bi5)                                      # prior of the companion, given that the inner body is a star
for a_, k_ in ((0.2, "nPostRealLo"), (0.01, "nPostRealHi")):     # the printed range belongs to the probability with the velocities
    assert abs(100 * _prs * _pdr / (_prs * _pdr + (1 - _prs) * a_) - float(MAC[k_].rstrip("\\%"))) < 0.15, (a_, k_)
assert float(MAC["nOldPc"]) - float(MAC["nOldPcLo"]) > float(MAC["nPoutYr"]), "the text says: the simulation favoured a longer period than the one observed"

# reader 7 m31 and science 8 M2, m3, m4: the noise term of the fixed statistic takes one of seven fixed values. The statistic with the noise
# term optimised, for the target and for ALL control stars (night3_ctl_noisegrid.py, v2: the orbit is refined from several starts; v1
# stopped at e = 0 for the target and printed 346.8). Rules N1-N5 for the text: log, 2026-12-05 07:59.
_ng = R("dr4_night3_ctl_noisegrid.json"); _ngs = _ng["summary"]; _ngc = _ng["controls"]; _ngt = _ng["target"]; _nga = _ngs["all600"]
assert _ngs["positive_control_passed"] and _ngs["positive_control_max_abs_diff"] < 1e-6 and abs(_ngt["grid7"]["dbic_kep"] - tl["dbic_kep"]) < 0.05, "the fixed-grid statistic of the script must reproduce the values of night3_control_gates.py and the target"
assert _ngs["refined_against_detection_run"]["n_lower"] == 0 and _ngs["smallest_change_of_the_38_against_v1"] > -0.2
assert len(_ngc) == int(MAC["nNctlAst"]) == _ngs["n_controls"] and _ngs["n_with_fixed_grid_rerun"] == int(MAC["nCtlNgt"]) and abs(max(c_["stored"] for c_ in _ngc) - ctl.max()) < 1e-6 and abs(np.median([c_["stored"] for c_ in _ngc]) - np.median(ctl)) < 1e-6
assert len(_ngs["noise_grid_fixed"]) == 7 and abs(_ngs["noise_grid_fixed"][1] / _ngs["noise_grid_fixed"][0] - 5.055) < 0.01
MW("nFvNgNval", 7); M("nFvNgStep", int(round(_ngs["noise_grid_fixed"][1] / _ngs["noise_grid_fixed"][0]))); M("nFvNgLo", "0.0003"); M("nFvNgHi", f(_ngs["noise_grid_fixed"][-1], 0))
_ngcont = np.array([c_["continuous"]["dbic_kep"] for c_ in _ngc]); _ngfix = np.array([c_["stored"] for c_ in _ngc]); _ngtc = _ngt["continuous"]["dbic_kep"]
assert abs(_ngt["grid31"]["dbic_kep"] - 349.34) < 0.1 and abs(_ngtc - 348.62) < 0.1 and _ngt["grid31"]["e"] > 0.03, "the two values that science referee 8 obtained with his own code; the refinement must leave e = 0"
M("nFvNgTarget", f(_ngtc, 1)); M("nFvNgCtlMax", f(_ngcont.max(), 1)); M("nFvNgAllAbove", int((_ngcont > 20).sum())); M("nFvNgAllAbovePct", pc(float((_ngcont > 20).mean()), 1)); M("nFvNgPnn", f(float(np.percentile(_ngcont, 99.7)), 1))
assert int((_ngcont >= _ngtc).sum()) == 0 == _nga["n_at_or_above_target_continuous"] and _ngcont.max() < _ngtc - 100 and int((_ngfix >= tl["dbic_kep"]).sum()) == 0, "N2: no control reaches the target in either form"
assert (_ngcont > 20).mean() > 0.05 and (_ngfix > 20).mean() > 0.05, "the text says: the check (at most 5 % above 20) fails in this form as well"
assert _ngtc > 20 and _ngtc > np.percentile(_ngcont, 99.7), "the text says: the detection holds in both forms"
_a38 = [c_ for c_ in _ngc if c_["grid7"] is not None]; assert len(_a38) == int(MAC["nCtlNgt"]) and all(c_["stored"] > 20 for c_ in _a38)
_c38 = np.array([c_["continuous"]["dbic_kep"] for c_ in _a38]); _f38 = np.array([c_["stored"] for c_ in _a38])
M("nFvNgFell", int((_c38 < _f38).sum())); M("nFvNgFallMed", f(np.median(_f38 - _c38), 0)); M("nFvNgAbove", int((_c38 > 20).sum())); M("nFvNgRose", len(_nga["below_20_fixed_that_rise_above"]))
assert int((_c38 > 20).sum()) + len(_nga["below_20_fixed_that_rise_above"]) == int((_ngcont > 20).sum())
_n5c = np.array([c_["continuous"]["noise_5p"] for c_ in _a38]); _gA, _gB = _ngs["noise_grid_fixed"][3], _ngs["noise_grid_fixed"][4]; M("nFvNgBetween", int(((_n5c > _gA) & (_n5c < _gB)).sum())); M("nFvNgGridA", f(_gA, 3)); M("nFvNgGridB", f(_gB, 3))
# N4: what the grid costs each model, from the likelihoods stored by the run (twice the difference of the negative log-likelihoods, the unit of Delta BIC)
_cs5 = np.array([2 * (c_["grid7"]["nll_5p"] - c_["continuous"]["nll_5p"]) for c_ in _a38]); _csk = np.array([2 * (c_["grid7"]["nll_kep"] - c_["continuous"]["nll_kep"]) for c_ in _a38])
assert _cs5.min() > -1e-6 and _csk.min() > -1e-6 and abs(np.median(_cs5) - _ngs["the38"]["cost_of_the_grid_single_star"]["median"]) < 1e-9
M("nFvNgCostSingle", f(np.median(_cs5), 0)); M("nFvNgCostOrbit", f(np.median(_csk), 0)); assert np.median(_cs5) > 5 * np.median(_csk)
# N5: the criterion in words
_pre5 = open(f"{PROJ}/research/05_DR4_PREREGISTRATION.md", encoding="utf-8").read(); _add5 = open(f"{PROJ}/research/05b_ADDENDUM1.md", encoding="utf-8").read()
assert "maximum-likelihood jitter per model" in _pre5 and "maximum-likelihood jitter" in _add5 and "JG = np.exp(np.linspace(np.log(3e-4), np.log(5.0), 7))" in open(f"{PROJ}/src/dr4/astrofit.py", encoding="utf-8").read()
_cl = [c_ for c_ in _a38 if 234 < c_["stored"] < 237]; MW("nFvNgClN", len(_cl)); assert len(_cl) == 4
M("nFvNgClLo", f(min(c_["stored"] for c_ in _cl), 1)); M("nFvNgClHi", f(max(c_["stored"] for c_ in _cl), 1)); M("nFvNgClNewLo", f(min(c_["continuous"]["dbic_kep"] for c_ in _cl), 0)); M("nFvNgClNewHi", f(max(c_["continuous"]["dbic_kep"] for c_ in _cl), 0))
assert float(MAC["nFvNgClLo"]) < float(MAC["nCtlPnn"]) < float(MAC["nFvNgClHi"]), "the text says: the 99.7th percentile lies inside the group"
# check 9 (both referees): the comparisons with the cubic trend and the scan-angle signal, noise term optimised, are in the same result file
_c3 = lambda r_, k_: min(r_[k_]["dbic_kep"], r_[k_]["kep_vs_cubic"], r_[k_]["kep_vs_scan"])
_g7r = [c_ for c_ in _ngc if c_["grid7"] is not None]; _gtc = {str(g_["source_id"]): g_ for g_ in R("dr4_night3_control_gates.json")["controls"]}
assert max(abs(c_["grid7"][k_] - _gtc[c_["source_id"]][k_]) for c_ in _g7r for k_ in ("kep_vs_cubic", "kep_vs_scan")) < 1e-6, "positive control: both comparisons on the fixed grid reproduce night3_control_gates.py"
assert sum(_c3(c_, "grid7") > 20 for c_ in _g7r) == int(MAC["nCtlPassAll"]), "the count of the fixed grid as printed"
_pc3 = [c_ for c_ in _ngc if _c3(c_, "continuous") > 20]; M("nFvNgPassAll", len(_pc3)); M("nFvNgTgtCubic", f(_ngt["continuous"]["kep_vs_cubic"], 0)); M("nFvNgTgtScan", f(_ngt["continuous"]["kep_vs_scan"], 0))
assert len(_pc3) >= int(MAC["nCtlPassAll"]) and min(_ngt["continuous"]["kep_vs_cubic"], _ngt["continuous"]["kep_vs_scan"]) > 20 and max(_c3(c_, "continuous") for c_ in _ngc) < _c3(_ngt, "continuous") - 100, "the text says: the target is also preferred to both alternatives"

# reader m29: the two-aperture ratios from the result file (they were typed in the source)
_tw = json.load(open(f"{PROJ}/results/twoap_317801367.json")); _twz = {}
for s_ in ("6", "33", "107", "108"):
    o_ = _tw[s_]; _twz[s_] = ((o_["ratio_obs"] - o_["ratio_if_A"]) / o_["ratio_obs_err"], (o_["ratio_obs"] - o_["ratio_if_B"]) / o_["ratio_obs_err"])
    nm_ = {"6": "Six", "33": "ThirtyThree", "107": "OneOhSeven", "108": "OneOhEight"}[s_]
    M(f"nFvTwoObs{nm_}", f(o_["ratio_obs"], 2)); M(f"nFvTwoErr{nm_}", f(o_["ratio_obs_err"], 2)); M(f"nFvTwoF{nm_}", f(o_["ratio_if_A"], 2)); M(f"nFvTwoM{nm_}", f(o_["ratio_if_B"], 2)); M(f"nFvTwoZ{nm_}", f(_twz[s_][1], 1))
assert [MAC[f"nFvTwoObs{n_}"] + "/" + MAC[f"nFvTwoErr{n_}"] for n_ in ("Six", "ThirtyThree", "OneOhSeven", "OneOhEight")] == ["2.32/0.38", "1.65/0.14", "1.19/0.11", "1.81/0.17"], "the values that the text carried"
assert [MAC[f"nFvTwoZ{n_}"] for n_ in ("Six", "ThirtyThree", "OneOhSeven", "OneOhEight")] == ["5.6", "9.3", "7.2", "8.7"]
assert all(abs(_twz[s_][0]) < 1.5 for s_ in ("6", "33", "108")) and _twz["107"][0] < -20, "the text says: three sectors agree with the F star within 1.5 errors; in Sector 107 the prediction for the F star fails"
M("nFvTwoFzMax", f(np.ceil(10 * max(abs(_twz[s_][0]) for s_ in ("6", "33", "108"))) / 10, 1)); M("nFvTwoFzBad", int(np.floor(abs(_twz["107"][0]))))

# reader m6: the recovery of an occultation in the two kinds of light curve
_o1 = _of["summary"]["r1.0"]; _occ2 = _o1["recovery_first_analysis"] * _o1["ratio_two_min_mean"]; _w2 = _of["weight_of_2min_sectors"]      # (_o1 is reused for another object further up)
assert abs(_w2 * _occ2 + (1 - _w2) * _o1["recovery_first_analysis"] - _o1["recovery_corrected"]) < 0.01, "the two recoveries and the weight must give the recovery over all sectors"
M("nFvOccTwoMin", f(_occ2, 2)); M("nFvOccFFI", f(_o1["recovery_first_analysis"], 2)); assert MAC["nFvOccFFI"] == MAC["nrecnom"]

# reader m21: the depth of Table 4 is k^2; the depth at mid-transit with limb darkening (batman, the fixed coefficients of the fit)
import batman as _bm
_tp = _bm.TransitParams(); _tp.t0 = 0.0; _tp.per = float(MAC["nPval"]); _tp.rp = fit["k"][1]; _tp.a = fit["aR"][1]; _tp.inc = float(np.degrees(np.arccos(fit["b"][1] / fit["aR"][1]))); _tp.ecc = 0.0; _tp.w = 90.0; _tp.u = [0.22, 0.31]; _tp.limb_dark = "quadratic"
_dmid = 1 - _bm.TransitModel(_tp, np.array([0.0])).light_curve(_tp)[0]; _ldf = _dmid / fit["k"][1] ** 2
assert abs(fit["depth_ppm"][1] - 1e6 * fit["k"][1] ** 2) < 0.01 and abs(_ldf - 1) < 0.01, "the text says: the depth of the table is k^2, and limb darkening changes the depth at mid-transit by less than 1%"
M("nFvLDfac", f(_ldf, 3)); M("nFvDepthMid", th(round(1e6 * _dmid, -1)))

# reader m30: the Gaia point near mid-transit with two decimals, so that the printed ratio can be recomputed
_g0 = D["G"]["in_transit"][0]; M("nFvGTGtwo", sg(_g0["dmag_mmag"], 2)); M("nFvGTsdTwo", f(D["G"]["oot_robust_sd_mmag"], 2))
assert abs(_g0["dmag_mmag"] / D["G"]["oot_robust_sd_mmag"] - float(MAC["nGTGz"])) < 0.05 and abs(float(MAC["nFvGTGtwo"].replace("\\ensuremath{+}", "")) / float(MAC["nFvGTsdTwo"]) - float(MAC["nGTGz"])) < 0.05

# reader m25, m36: the duration today in the integrations without a drift, and the lengthening that a drift predicts from now to 2030
_cyr = R("dr4_night3_cycle.json")["cases"]; _cr = {c_: [r_ for fam_ in _cyr[c_].values() for r_ in fam_] for c_ in _cyr}; assert sum(len(v_) for v_ in _cr.values()) == int(MAC["nNcycle"])
_q = lambda v_: np.percentile(v_, [16, 50, 84]); _tn = _q([r_["T14_now_h"] for r_ in _cr["nodrift"]]); _t30 = _q([r_["T14_2030_h"] for r_ in _cr["nodrift"]])
assert f(_t30[1], 2) == MAC["nTthirtyNd"] and abs(_tn[1] - _t30[1]) < 0.01, "the text says: without a drift the duration of 2030 is that of today"
M("nFvTnowNd", f(_tn[1], 2)); M("nFvTnowNdLo", f(_tn[0], 2)); M("nFvTnowNdHi", f(_tn[2], 2)); M("nFvTnowNdDiff", f((_tn[1] - fit["T14_h"][1]) * 60, 0))
_jcc = R("dr4_night3_joint_cov.json")["modes"]["harm"]["constant"]; M("nFvTconstHarm", f(_jcc["T14_h"], 2)); assert MAC["nFvTconstHarm"] == MAC["nGTdurConstHi"], "the constant-geometry fit of the first reduction, from which the draws without a drift start"
assert "m = jc[\"harm\"]; mean = np.array([m[\"constant\"][\"aR\"], m[\"constant\"][\"b0\"]])" in open(f"{PROJ}/src/dr4/night3_cycle.py", encoding="utf-8").read()
_dg = sorted(float(np.median([(r_["T14_2030_h"] - r_["T14_now_h"]) * 60 for r_ in _cr[c_]])) for c_ in ("joint_harm", "joint_pre")); M("nFvDTgroundLo", f(_dg[0], 0)); M("nFvDTgroundHi", f(_dg[1], 0)); assert 5 < _dg[0] <= _dg[1] < 15

# science m9, reader m27: the eight sectors cover a small part of the span of the TESS data
_cov = sum(float(_rawz[f"t{s_}"].max() - _rawz[f"t{s_}"].min()) for s_ in (6, 33, 87, 98, 107, 108, 109, 110)); M("nFvTessCovD", f(_cov, 0)); M("nFvTessCovPct", pc(_cov / (365.25 * _span), 0)); assert 0.05 < _cov / (365.25 * _span) < 0.10
M("nFvSecNinetyEight", f(float(_rawz["t98"].max() - _rawz["t98"].min()), 0)); assert 50 < float(MAC["nFvSecNinetyEight"]) < 60

# science m1, m3 and small points: the test planets
_tli = [t_ for r_ in ZS["rows"] for t_ in r_["t_lost"] if t_ is not None]; M("nFvLostInner", len(_tli)); M("nFvLostSixteen", len(_tl) + len(_tli))
assert int(MAC["nFvLostAll"]) == len(_tl) and sum(t_ <= 10.0 for t_ in _tl) / len(_tl) == float(sum(t_ == min(_tl) for t_ in _tl)) / len(_tl), "the text says: found at the first check, after 10 yr"
MW("nFvResNabove", sum(e_ > float(MAC["nFvResNeigh"]) for e_ in _res["e_max_survivors"])); assert len(_res["e_max_survivors"]) == NPH
# Holman & Wiegert: the ends of the ranges on which all survive (nFvHWpct), the outermost orbit with any survivor, and the step of the grid
_hwl = dict(Pin=hw["P_inner_pair_au"], Sin=hw["S_inner_pair_au"], St=hw["S_tertiary_au"], Ptr=hw["P_triple_au"], Sf=_pin["holman_wiegert_1999_S_au"])
_anyA = [a_ for a_, k_ in zip(ZA["a"], ZA["k"]) if k_ > 0]; _anyB = [a_ for a_, k_ in zip(ZB["a"], ZB["k"]) if k_ > 0]; _anyC = [a_ for a_, k_ in zip(ZC["a"], ZC["k"]) if k_ > 0]; _anyS = [a_ for a_, k_ in zip(ZS["a"], ZS["k"]) if k_ > 0]
_bey = dict(Pin=1 - min(_anyA) / _hwl["Pin"], Sin=max(_anyA) / _hwl["Sin"] - 1, St=max(_anyB) / _hwl["St"] - 1, Ptr=1 - min(_anyC) / _hwl["Ptr"], Sf=max(_anyS) / _hwl["Sf"] - 1)   # positive: a survivor on the unstable side of the limit
_wk = max(_bey, key=_bey.get); assert _wk == "St" and abs(max(_anyB) - 0.32) < 1e-9; M("nFvHWanyPct", pc(np.ceil(100 * _bey[_wk]) / 100, 0)); M("nFvHWanyA", f(max(_anyB), 2))
_stp = max((ZA["a"][ZA["i"][0]] - ZA["a"][ZA["i"][0] - 1]) / _hwl["Pin"], (ZA["a"][ZA["i"][1] + 1] - ZA["a"][ZA["i"][1]]) / _hwl["Sin"], (ZB["a"][ZB["i"][1] + 1] - ZB["a"][ZB["i"][1]]) / _hwl["St"], (ZC["a"][ZC["i"][0]] - ZC["a"][ZC["i"][0] - 1]) / _hwl["Ptr"], (ZS["a"][ZS["i"][1] + 1] - ZS["a"][ZS["i"][1]]) / _hwl["Sf"])
M("nFvHWstepPct", pc(np.ceil(100 * _stp) / 100, 0)); assert _stp < 0.11

# science m2, m4, m5 and reader m22: the test with integrated transit times
_pm = np.array([r_["P_mean"] for r_ in _tr]); _dpm = _pm / _tP - 1
M("nFvInPup", f(_pm.max(), 1)); assert _Pd1(ZS["run"][1]) < _pm.max() < float(MAC["nFvInPup"]) + 0.05 and _tP[_pm.argmax()] > 3.4, "the text says: periods up to about ... d (the mean transit period of the outermost orbits)"
M("nFvTtvDPlo", pc(abs(_dpm.min()), 1)); M("nFvTtvDPhi", pc(_dpm.max(), 1))
_tM = np.array([bool(r_["map_recovered"]) for r_ in _tr]); M("nFvTtvSixMap", f"{int(_tM[_six].sum())}/{int(_six.sum())}"); assert int(_tM[_six].sum()) == sum(1 for x_ in _im["runs"] if x_["cell"][1] == 0 and x_["Rp"] < 8 and x_["recovered"]), "the count of the map for the same 24 planets"
MW("nFvTtvSixDiff", int((_tM[_six] != _tL[_six]).sum())); M("nFvTtvSixDP", pc(np.ceil(1000 * np.abs(_dpm[_six]).max()) / 1000, 1));   # after "by up to": rounded up
assert int((_tM[_six] != _tL[_six]).sum()) == 4 and (_tT[_six] == _tL[_six]).all()
M("nFvTtvEreach", f(max(r_["e_max"] for r_ in _tr), 2)); _emx = max(r_["e_max"] for r_ in _tr); M("nFvTtvDurShort", pc(1 - np.sqrt((1 - _emx) / (1 + _emx)), 0)); M("nFvTtvDurLong", pc(np.sqrt((1 + _emx) / (1 - _emx)) - 1, 0))   # science 8 m8: T14 scales as sqrt(1 - e^2) / (1 +- e)
M("nFvTtvNlow", int((~_lg).sum())); M("nFvTtvNhigh", int(_lg.sum())); assert int((~_lg).sum()) + int(_lg.sum()) == _tv["n"]
_bb = np.array([r_["b"] for r_ in _tr]); assert 0 <= _bb.min() and _bb.max() <= 0.8
# science 7 m5 (status "partly" in round 8): the impact parameter that a planet coplanar with the inner orbit would have, b = (a / R*) cos i
_bcop = np.array([r_["a_au"] for r_ in _tr]) * 215.032 / float(MAC["nRstar"]) * np.cos(np.radians(float(MAC["nIncMed"])))
M("nFvTtvBcopLo", f(_bcop.min(), 2)); M("nFvTtvBcopHi", f(_bcop.max(), 2)); assert 0.10 < _bcop.min() < _bcop.max() < 0.40 and _bb.max() > _bcop.max(), "the text says: the map's impact parameters are not those of a coplanar orbit"

# small items of the text of the seventh round
M("nFvYoungPriUnif", pc((0.3 - 0.05) / (6.0 - 0.05), 1)); assert "return rng.uniform(0.05, 6.0, n)" in open(f"{PROJ}/src/dr4/night2_synthesis.py", encoding="utf-8").read()
assert MAC["nMvlms"] == MAC["nMbComb"], "the text says: a star of ... solar masses, the mass that Section 7.4 finds"
assert float(MAC["nHtwoLRtime"]) < float(MAC["nHoneLRtime"]) < 1, "the text says: the transit times disfavour H2 more strongly than H1"
_tds = [float(MAC[k_]) for k_ in ("nTdurMed", "nGTdurConstLo", "nGTdurConstHi", "nFvTnowNd", "nRefTHarm", "nRefTPre")]; M("nFvTessDurSpread", f((max(_tds) - min(_tds)) * 60, 0))   # the span of the six printed durations (no bound word in the text)
M("nFvTessDurMin", f(min(_tds), 2)); M("nFvTessDurMax", f(max(_tds), 2)); assert min(_tds) == float(MAC["nGTdurConstLo"]) and max(_tds) == max(float(MAC["nRefTHarm"]), float(MAC["nRefTPre"])), "the text says: from ... (Section 10.4) to ... (Section 5.1)"
assert (max(_tds) - min(_tds)) * 60 > float(MAC["nTdiffThirty"]), "the text says: the TESS durations differ among themselves by more than the two predictions for 2030"
assert abs(float(MAC["nKref"]) * ((float(MAC["nMstar"]) + 0.112) / (float(MAC["nMstarFrozen"]) + 0.112)) ** (2 / 3) - float(MAC["nKrefFrozen"])) < 0.06, "the amplitude of the criterion is that of 0.112 solar masses for the stellar mass assumed then"

# ---- eighth referee round
# reader 8 M1: pairs "in the two reductions" are printed in the order of Section 5.1: first the reduction that fits the modulation with
# the transit ("harm"), then the one that subtracts it beforehand ("pre"). The v4 macros of these pairs were sorted by size (Lo, Hi).
_dk8 = R("dr4_night3_depth_check.json"); _gt8 = R("dr4_night3_gaia_transit.json"); _g8 = _gt8["modes"]; assert _gt8["version"] == 4
_v8 = _gt8["variants"]["every epoch with the scatter of its band (version 3)"]
for _nm, _hv, _pv8, _lo, _hi, _n in (("nFvDepSecThree", _dk8["modes"]["harm"]["by_sector"]["33"]["corrected"], _dk8["modes"]["pre"]["by_sector"]["33"]["corrected"], "nDepSecThreeLo", "nDepSecThreeHi", 2),
                                     ("nFvGToddsTyp", _v8["harm"]["LR_averaged"], _v8["pre"]["LR_averaged"], "nGToddsTypLo", "nGToddsTypHi", 1),
                                     ("nFvGTdurConst", _g8["harm"]["T14_const_h"][1], _g8["pre"]["T14_const_h"][1], "nGTdurConstLo", "nGTdurConstHi", 2),
                                     ("nFvGTdurDrift", _g8["harm"]["T14_drift_2017_h"][1], _g8["pre"]["T14_drift_2017_h"][1], "nGTdurDriftLo", "nGTdurDriftHi", 2),
                                     ("nFvGToddsAvg", _g8["harm"]["LR_averaged"], _g8["pre"]["LR_averaged"], "nGToddsAvgLo", "nGToddsAvgHi", 1)):
    M(_nm + "Harm", f(_hv, _n)); M(_nm + "Pre", f(_pv8, _n)); assert sorted([MAC[_nm + "Harm"], MAC[_nm + "Pre"]], key=float) == [MAC[_lo], MAC[_hi]], _nm
assert MAC["nFvGTdurConstHarm"] == MAC["nFvTconstHarm"], "Section 10.5 names this value as that of the first reduction"
_pz8 = R("dr4_night3_rv_perm3.json")["size_under_null"]["schemes"]; M("nFvPermSizeTog", pc(_pz8["velocity and error together"]["frac_p_below_0p05"], 1)); M("nFvPermSizeRes", pc(_pz8["standardised residuals"]["frac_p_below_0p05"], 1))
assert sorted([MAC["nFvPermSizeTog"], MAC["nFvPermSizeRes"]]) == [MAC["nPermSizeLo"], MAC["nPermSizeHi"]]
# no sentence on "the two reductions" may join a Lo and a Hi macro with "and" (the only such pair that is defined in the order of the reductions is nDTlim)
for _fn in sorted(os.listdir(f"{PROJ}/paper/v5/src")):
    if _fn.endswith(".tex"):
        for _m in re.finditer(r"[^.]*\b(?:two|both|these) reductions[^.]*\.", open(f"{PROJ}/paper/v5/src/{_fn}", encoding="utf-8").read()):
            for _a, _b in re.findall(r"\\n(\w+?)Lo\\?[^\\]{0,12}\band\b[^\\]{0,6}\\n(\w+?)Hi\b", _m.group(0)):
                assert (_a, _b) == ("DTlim", "DTlim"), (_fn, _a, _b, "a pair in the two reductions is sorted by size, not by reduction")
assert abs(float(MAC["nDTlimLo"]) - dur["modes"]["harm"]["upper_limit"]["95"]["limit_min_per_yr"]) < 0.05 and abs(float(MAC["nDTlimHi"]) - dur["modes"]["pre"]["upper_limit"]["95"]["limit_min_per_yr"]) < 0.05
# reader 8 m5: the depth of Sector 107 after the dilution correction (its f_A comes from the scene model that fails for the aperture ratio there)
_d107 = [_dk8["modes"][m_]["by_sector"]["107"]["corrected"] for m_ in ("harm", "pre")]; _doth = [_dk8["modes"][m_]["by_sector"][s_]["corrected"] for m_ in ("harm", "pre") for s_ in ("6", "33", "108")]
M("nFvDepOneOhSevenHarm", f(_d107[0], 2)); M("nFvDepOneOhSevenPre", f(_d107[1], 2)); M("nFvDepOthLo", f(min(_doth), 2)); M("nFvDepOthHi", f(max(_doth), 2)); M("nFvFAOneOhSeven", f(_dk8["fracA"]["107"], 2))
assert float(MAC["nFvDepOthLo"]) - 0.03 < float(MAC["nFvDepOneOhSevenPre"]) < float(MAC["nFvDepOthLo"]) < float(MAC["nFvDepOneOhSevenHarm"]) < float(MAC["nFvDepOthHi"]), "the text says: one inside and one just below the range of the other three sectors"
assert set(_dk8["fracA"]) == {"6", "33", "107", "108"} and _dk8["fracA"]["107"] == min(_dk8["fracA"].values()) and "rr = [d_ / fracA[s] for s_, d_, _ in real if s_ == s]" in open(f"{PROJ}/src/dr4/night3_depth_check.py", encoding="utf-8").read()
assert min(min(_d107), min(_doth)) == _dk8["summary"]["sector_corrected_min"] and max(max(_d107), max(_doth)) == _dk8["summary"]["sector_corrected_max"]
# science 8 m5, reader 8 m2: what the simulated companions passed; reader 8 m3: the two priors with one decimal, so that the printed result can be recomputed
_pj = _pv2["P_det_vs_jerk"]; assert abs(_pj * _pv2["n"] - round(_pj * _pv2["n"])) < 1e-9 and 0.9 < _pj < 0.99
M("nFvPdetJerkN", int(round(_pj * _pv2["n"]))); M("nFvPdetJerkPct", pc(_pj, 0)); _pa8, _da8 = pr["P_real"], E["assumptions"]["P_det_artefact"]
_post = lambda p_, d_: p_ * d_ / (p_ * d_ + (1 - p_) * _da8)
assert pc(_post(_pa8, _pdr), 1) == MAC["nPostAstOnlyReal"] and pc(_post(_prs, _pdr), 1) == MAC["nPostReal"], "the two printed probabilities are the simple updates of the two priors"
M("nFvPostAstJerk", pc(_post(_pa8, _pj), 1)); M("nFvPostRealJerk", pc(_post(_prs, _pj), 1)); M("nFvPriCompStarOne", pc(_prs, 1)); M("nFvPriCompPlanetOne", pc(_gpo / (_gpo + _gpn), 1))
assert pc(_post(float(MAC["nFvPriCompStarOne"].rstrip("\\%")) / 100, _pdr), 1) == MAC["nPostReal"], "the printed prior must reproduce the printed probability"
# science 8 m6, reader 8 m4: the target in the refit of the velocity noise model (each star with its own noise term)
_rto = R("dr4_night3_rv_target_own.json"); assert _rto["control_reproduces_stored"] and _rto["controls_own"]["n_ge_target"] == 0 and f(_rto["common"]["z"], 1) == MAC["nRVCtargetZ"] and f(_rto["controls_own"]["max_abs"], 1) == MAC["nRVCmaxOwn"]
M("nFvRVCtargetOwn", f(_rto["own"]["z"], 1)); assert abs(float(MAC["nRVCsdOwn"]) - 1) <= 0.2 and abs(float(MAC["nCtlKsd"]) - 1) > 0.2, "the text says: the refit passes the check that the common noise term failed"
assert "refit it with a control-derived jitter before interpreting the target" in open(f"{PROJ}/research/05_DR4_PREREGISTRATION.md", encoding="utf-8").read()
# reader 8, task 3: the dimming at the two Gaia visits of 2017 was written down before the release
_prt = open(f"{PROJ}/research/05_DR4_PREREGISTRATION.md", encoding="utf-8").read()
assert re.search(r"2458068\.950 \| .0\.12 h \(flat bottom\) \| \*\*\+12\.6 mmag\*\*", _prt) and re.search(r"2458069\.024 \| \+1\.65 h \(egress\) \| \+4 to \+9 mmag", _prt)
M("nFvPreGmid", "12.6"); M("nFvPreGegLo", "4"); M("nFvPreGegHi", "9"); assert MAC["nGTexp"] == MAC["nFvPreGmid"] and MAC["nGTdt"] == "0.12" and abs(float(MAC["nGTdtLate"]) - 1.65) < 0.02    # the ephemeris has moved by less than a minute since
assert abs(float(MAC["nFvGTGtwo"].replace("\\ensuremath{+}", "")) - 12.6) < 2 * float(MAC["nFvGTsdTwo"]) and float(MAC["nGTGlate"].replace("\\ensuremath{-}", "-").replace("\\ensuremath{+}", "")) < 4 - float(MAC["nFvGTsdTwo"]), "the text says: the first expectation was met, the second was not"
# reader 8 m9: the events of Table 9 that are observable in full from SAAO
_yes = [l_ for l_ in open(f"{OUT}/tab_pred.tex", encoding="utf-8").read().split("\n") if re.search(r"&\s*yes\s*(\\\\)?\s*$", l_)]; MW("nFvSaaoList", len(_yes)); assert len(_yes) == int(MAC["nSaaoN"]) + 1 and _yes[-1].split("&")[1].strip().startswith("2031-02-")
M("nFvSaaoLast", "2031 February")
MW("nFvNinjPhase", int(MAC["nninjphase"])); M("nFvGTGlateTwo", sg(D["G"]["in_transit"][1]["dmag_mmag"], 2)); assert sg(D["G"]["in_transit"][1]["dmag_mmag"], 1) == MAC["nGTGlate"]

# reader m44: the last row of a table file carries no row end (deluxetable adds one, and a second gives an empty row above the rule)
for _tf in ("tab_pred.tex", "tab_ttimes.tex"):
    _tx = open(f"{OUT}/{_tf}", encoding="utf-8").read().rstrip("\n").split("\n"); assert _tx[-1].rstrip().endswith("\\\\"), _tf
    _tx[-1] = _tx[-1].rstrip()[:-2].rstrip(); open(f"{OUT}/{_tf}", "w", encoding="utf-8", newline="\n").write("\n".join(_tx) + "\n")

# =========================================================================================== write
with open(f"{OUT}/numbers.tex", "w", encoding="utf-8") as fh:
    fh.write("% written by paper/make_tables_v5.py on " + TODAY + "; do not edit\n")
    for k_, v_ in MAC.items():
        fh.write("\\newcommand{\\%s}{%s}\n" % (k_, v_))
with open(f"{OUT}/numbers_listing.txt", "w", encoding="utf-8") as fh:
    for k_, v_ in MAC.items():
        fh.write(f"{k_} = {v_}\n")
print(f"{len(MAC)} macros -> v5/numbers.tex ({N_V4} of them from the v4 code); tab_ttimes.tex; tab_pred.tex; tab_injmap.tex")
