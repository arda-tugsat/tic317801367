"""Figures of manuscript v4 (TIC 317801367 after Gaia DR4). Same style as v3 (STIX, 8 pt, vector PDF, no titles in plots).

Every number drawn is read from results/, from the frozen pre-registered report, or from the Gaia DR4 epoch data on disk,
or is refitted here with the analysis' own functions and checked against the stored result (asserts below).
The four TESS figures that did not change (pixel maps, PSF test, sectors, transit fit) are redrawn by the v3 functions.

Output: paper/figures_v4/*.pdf (+ .png previews)
Run:    env -u PYTHONPATH <venv312>/python.exe -I -W ignore paper/make_figs_v4.py [name ...]
"""
import csv, glob, json, os, sys, warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_figs_v3 as V3                      # style (rcParams), save(), plabel(), and the unchanged TESS figures

PROJ, FRESH = V3.PROJ, V3.FRESH
LIVE = "C:/Users/tugsat/AppData/Local/exo-hunt/dr4/live"
OUT = f"{PROJ}/paper/figures_v4"
os.makedirs(OUT, exist_ok=True)
V3.OUT = OUT
sys.path.insert(0, f"{PROJ}/src/dr4")
import run_day_one as R
import night2_rv as NR
import night2_system as S
import night2_precession as N
import night2_cycle as C
import night3_alternatives as A3
from astrofit import TL, base_columns, orbit_columns, wls, kepler_E

COL, FULL = V3.COL, V3.FULL
plabel = V3.plabel
MINPT = 7.5                                    # no lettering in any figure is smaller than this (referee, 2026-12-04)
plt.rcParams.update({"legend.fontsize": MINPT})
_v3save = V3.save


def save(fig, name):
    import matplotlib.text as mtext
    for t_ in fig.findobj(mtext.Text):
        if t_.get_text() and t_.get_fontsize() < MINPT:
            t_.set_fontsize(MINPT)
    if name == "fig_sectors":                  # the sector labels lay on the grey points (second reader referee)
        for ax_ in fig.axes:
            for t_ in ax_.texts:
                t_.set_bbox(dict(fc="white", ec="none", alpha=0.85, pad=1.2)); t_.set_zorder(8)
    if name == "fig_psf":                      # at 7.5 pt the v3 legend sat on the threshold line
        for ax_ in fig.axes:
            if ax_.get_legend() is not None:
                ax_.get_legend().set_loc("upper right")
    _v3save(fig, name)


V3.save = save                                 # the carried TESS figures are drawn by the v3 functions and saved through the same rule


def NUM(name):
    """A number exactly as the text prints it: read from the listing that make_tables_v4.py writes."""
    for l in open(f"{PROJ}/paper/v4/numbers_listing.txt", encoding="utf-8"):
        if l.startswith(name + " = "):
            return l.split(" = ", 1)[1].strip()
    raise KeyError(name)
RJ = 0.10276
J = lambda f: json.load(open(f"{PROJ}/results/{f}"))
rep = json.load(open(f"{LIVE}/report_run2_controls/report.json"))
KEP = rep["B"]["kep"]
RED, ORA, BLU, GRN = "#c0392b", "#e67e22", "#3a7bd5", "#27ae60"
J2017_5 = 2451545.0 + 17.5 * 365.25
PLX_CORR = J("dr4_night3_alternatives.json")["inputs"]["parallax_mas"]


# ======================================================================== 1. the system
def fig_system():
    sysj, pl = J("dr4_night2_system.json"), J("dr4_night2_planets.json")
    mj = J("dr4_night3_masses.json")              # one source for the masses and the orbit sizes (second referee round)
    d = sysj["host"]["corr"]["distance_pc"][2]; a_in = mj["a_in_au"][2]; ao = mj["branches"]["corr"]["a_out_au"]
    Rs = sysj["host"]["corr"]["R_star"][2]; mB = mj["branches"]["corr"]["M_B_dark"][2]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL, 2.2), gridspec_kw={"width_ratios": [1, 1.45]})
    ax1.set_xlim(0, 10); ax1.set_ylim(0, 4); ax1.axis("off")
    ax1.add_patch(Circle((0.6, 2.0), 0.28, fc=BLU, ec="k", lw=0.5)); ax1.text(0.6, 1.45, "Sun /\nTESS", ha="center", va="top", fontsize=7)
    ax1.add_patch(Circle((3.6, 2.75), 0.17, fc="#d9534f", ec="k", lw=0.5))
    ax1.text(3.6, 3.15, "red dwarf TIC 317801371\n%s pc (unrelated)" % NUM("nMdDist"), ha="center", va="bottom", fontsize=6.8)
    ax1.add_patch(Circle((9.0, 1.75), 0.33, fc="#f6d55c", ec="k", lw=0.5))
    assert abs(d - float(NUM("nDist"))) < 1.0
    ax1.text(8.3, 1.25, "triple star TIC 317801367\n%s pc, $G=%.1f$" % (NUM("nDist"), float(NUM("nGmag"))), ha="center", va="top", fontsize=6.8)
    ax1.plot([0.9, 3.42], [2.05, 2.72], color="0.4", lw=0.6, ls="--"); ax1.plot([0.9, 8.66], [1.98, 1.77], color="0.4", lw=0.6, ls="--")
    ax1.text(1.95, 1.9, r"$%s''$ apart on the sky" % NUM("nMdSep") + "\n" r"($\approx$1 TESS pixel)", fontsize=6.8, va="top")
    ax1.text(5.0, 0.15, "not to scale", fontsize=6.3, color="0.45", ha="center")
    plabel(ax1, "(a)", x=0.0, y=1.0)
    ax2.set_xscale("log"); ax2.set_xlim(3e-3, 40); ax2.set_ylim(-1.05, 1.3)
    ax2.set_yticks([]); ax2.spines[["left", "right", "top"]].set_visible(False)
    ax2.tick_params(which="both", top=False, right=False, left=False)
    ax2.set_xlabel("distance from the F star (au)")
    ax2.axhline(0, color="0.75", lw=0.6, zorder=0)
    ax2.plot([Rs * 0.0046505], [0], "o", ms=10, mfc="#f6d55c", mec="k", mew=0.5)
    ax2.text(Rs * 0.0046505, 0.28, "Aa: F star\n" r"$%.2f\,M_\odot$, $%.2f\,R_\odot$" % (sysj["host"]["corr"]["M_star"][2], Rs), ha="center", fontsize=6.8)
    ax2.plot([a_in], [0], "o", ms=4.5, color=RED)
    ax2.text(a_in * 0.72, 0.28, "Ab: star of $%.2f\\,M_\\odot$\n" % float(NUM("nMbPipe")) + r"$P=11.62$ d, $a=%.3f$ au" "\ntransits Aa" % a_in, ha="center", fontsize=6.8)
    ax2.plot([ao[2]], [0], "o", ms=5.5, mfc=ORA, mec="k", mew=0.4)
    assert abs(mB - float(NUM("nMB"))) < 0.0006 and abs(ao[2] - float(NUM("nAout"))) < 0.006 and abs(a_in - float(NUM("nAin"))) < 0.0006
    ax2.text(ao[2] * 1.9, 0.28, "B: star of $%s\\,M_\\odot$ (if faint)\n" % NUM("nMB")[:4] + r"$P=%.0f$ d, $a=%s$ au" % (float(NUM("nPout")), NUM("nAout")) + "\norbit tilted by $\\geq%.0f^\\circ$" % float(NUM("nImutMin")), ha="center", fontsize=6.8)
    A_, C_ = pl["summary"]["A"]["widest_stable_run"], pl["summary"]["C"]["widest_stable_run"]
    a_lo = min(pl["summary"]["A"]["lost_a"])                    # innermost orbit around the pair that was tested (lost)
    a_hi = max(pl["summary"]["C"]["survivors_a"] + pl["summary"]["C"]["lost_a"])          # outermost orbit that was tested
    # own check before the sixth referee round (night3_planets_masses.py): the result files are those made with the masses of Table 1;
    # the runs with the masses of the first solution are kept. A cell is green where the test planet survives in both runs, red where
    # it is lost in both, and amber where the outcome differs.
    plm = J("dr4_night2_planets_v1_first_solution_masses.json"); pim = J("dr4_night3_planets_inner_v1_first_solution_masses.json"); AMB = "#e0a000"
    assert "made_by" in pl and plm["T_END_yr"] == pl["T_END_yr"] and "made_by" not in plm and "made_by" not in pim
    cellcol = lambda a_, b_: GRN if (a_ and b_) else (RED if not (a_ or b_) else AMB)
    for zone in ("A", "C"):                          # one cell per test planet, so that survivors outside the unbroken runs show
        sv, ls_ = pl["summary"][zone]["survivors_a"], pl["summary"][zone]["lost_a"]; svm = plm["summary"][zone]["survivors_a"]
        aa = np.array(sorted(sv + ls_)); ok_ = np.array([x_ in sv for x_ in aa]); okm = np.array([x_ in svm for x_ in aa]); ed = np.r_[aa[0] ** 1.5 / aa[1] ** 0.5, np.sqrt(aa[:-1] * aa[1:]), aa[-1] ** 1.5 / aa[-2] ** 0.5]
        assert sorted(svm + plm["summary"][zone]["lost_a"]) == sorted(sv + ls_); namb = locals().get("namb", 0) + int(np.sum(ok_ != okm))
        for i_ in range(len(aa)):
            ax2.fill_between([ed[i_], ed[i_ + 1]], -0.52, -0.38, color=cellcol(ok_[i_], okm[i_]), alpha=0.35 if ok_[i_] == okm[i_] else 0.75, lw=0)
    # fifth referee round (reader M3): the second integration, of test planets around the F star inside the orbit of Ab (night3_planets_inner.py)
    pin = J("dr4_night3_planets_inner.json"); assert pin["complete"]
    aa = np.array([x_["a0"] for x_ in pin["particles"]]); ok_ = np.array([x_["t_lost"] is None for x_ in pin["particles"]]); assert np.all(np.diff(aa) > 0)
    okm = np.array([x_["t_lost"] is None for x_ in pim["particles"]]); assert [x_["a0"] for x_ in pim["particles"]] == list(aa)
    ed = np.r_[aa[0] ** 1.5 / aa[1] ** 0.5, np.sqrt(aa[:-1] * aa[1:]), aa[-1] ** 1.5 / aa[-2] ** 0.5]
    for i_ in range(len(aa)):
        ax2.fill_between([ed[i_], ed[i_ + 1]], -0.52, -0.38, color=cellcol(ok_[i_], okm[i_]), alpha=0.35 if ok_[i_] == okm[i_] else 0.75, lw=0)
    ax2.text(np.sqrt(aa[ok_ & okm].min() * aa[ok_ & okm].max()), -0.6, "survive", ha="center", va="top", fontsize=6.2, color="#1e7a44")
    assert namb + int(np.sum(ok_ != okm)) == 2 and pim["T_END_yr"] == pin["T_END_yr"], "the caption and the list of errors say: two test planets change their outcome with the masses"
    ax2.text(np.sqrt(A_[0] * A_[1]), -0.6, "test planets\nsurvive", ha="center", va="top", fontsize=6.2, color="#1e7a44")
    ax2.text(np.sqrt(A_[1] * C_[0]), -0.6, "mostly cleared", ha="center", va="top", fontsize=6.2, color="#a02c2c")
    ax2.text(np.sqrt(C_[0] * a_hi), -0.6, "survive", ha="center", va="top", fontsize=6.2, color="#1e7a44")
    plabel(ax2, "(b)", x=0.0, y=1.0)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_system")


# ======================================================================== 2. transit times and the light-travel term
def ltte_min(t, node_sign):
    a_ph = KEP["a0_mas"] / PLX_CORR
    M = KEP["M0"] + 2 * np.pi * (np.asarray(t, float) - J2017_5) / KEP["P_d"]; Ek = kepler_E(M, KEP["e"])
    X = np.cos(Ek) - KEP["e"]; Y = np.sqrt(1 - KEP["e"] ** 2) * np.sin(Ek); w, inc = np.radians(KEP["omega_deg"]), np.radians(KEP["i_deg"])
    return node_sign * a_ph * np.sin(inc) * (np.sin(w) * X + np.cos(w) * Y) * A3.C_AU_MIN


def fig_oc():
    alt = J("dr4_night3_alternatives.json"); T = alt["timing"]
    tt = list(csv.DictReader(open(f"{PROJ}/paper/data/transit_times.csv")))
    n = np.array([int(r["epoch"]) for r in tt], float); tc = np.array([float(r["tc_bjd_tdb"]) for r in tt])
    er = np.array([float(r["sigma_min_formal"]) for r in tt]) * A3.INFL; sc = np.array([int(r["sector"]) for r in tt])
    L = ltte_min(tc, T["node_sign"]); assert abs((L.max() - L.min()) / 2 - T["half_range_at_epochs_min"]) < 0.01
    # observed residuals from the linear ephemeris (weighted), and what each hypothesis predicts on top of it
    D0 = np.vstack([np.ones_like(n), n - n.mean()]).T
    lin = lambda y: y - D0 @ np.linalg.lstsq(D0 / er[:, None], y / er, rcond=None)[0]
    oc = lin((tc - tc.mean()) * 1440.0)
    Eg = np.linspace(-8, 262, 800); tg = tc[0] + (Eg - n[0]) * float(np.polyfit(n, tc, 1)[0]); Lg = ltte_min(tg, T["node_sign"])
    cL = np.linalg.lstsq(D0 / er[:, None], L / er, rcond=None)[0]
    Lg_res = Lg - (cL[0] + cL[1] * (Eg - n.mean()))
    fig, ax = plt.subplots(figsize=(COL, 2.45))
    hyp = list(T["hyp"].items())
    for (lab, v), ls, col, name in zip(hyp, ("-", "--", ":"), (RED, BLU, "0.25"), ("H0: faint companion", "H1: bright companion", "H2: eclipses on a companion pair")):
        ax.plot(Eg, v["s_pred"] * Lg_res, ls, color=col, lw=0.9, label=name)
    for grp, mk in (((6, 33, 107, 108), "o"), ((87, 98, 109, 110), "s")):
        mm = np.isin(sc, grp)
        ax.errorbar(n[mm], oc[mm], er[mm], fmt=mk, ms=3, color="k", lw=0.7, zorder=5)
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xlabel("transit epoch"); ax.set_ylabel(r"O $-$ C (min)"); ax.set_xlim(-8, 262); ax.set_ylim(-34, 19)
    ax.legend(loc="lower center", ncol=1, fontsize=6.3, handlelength=2.2, borderaxespad=0.3, labelspacing=0.25)
    print("O-C: rms %.2f min; template half-range at epochs %.2f min" % (np.std(oc), (L.max() - L.min()) / 2))
    save(fig, "fig_oc")


# ======================================================================== 3. forecast against outcome
def fig_forecast():
    from scipy.ndimage import gaussian_filter
    sysj = J("dr4_night2_system.json")
    SCS_ = [json.load(open(f)) for f in sorted(glob.glob(f"{PROJ}/results/scenario_v31_317801367_s*.json"))]
    pss = [S_["on_F"]["nbody"]["posterior_sample"] for S_ in SCS_]
    M = np.concatenate([np.array(ps["M"]) for ps in pss]); Pc = np.concatenate([np.array(ps["P_yr"]) for ps in pss]); dc = np.concatenate([np.array(ps["dchi2_nb"]) for ps in pss])
    w = np.where(dc >= 998, 0.0, np.exp(-0.5 * np.clip(dc, -50, 700)))
    xb = np.linspace(np.log10(0.3), np.log10(300), 90); yb = np.linspace(np.log10(0.01), np.log10(1.5), 90)
    H, _, _ = np.histogram2d(np.log10(Pc), np.log10(M), bins=[xb, yb], weights=w); H = gaussian_filter(H, 2.0)
    hs = np.sort(H.ravel())[::-1]; cs = np.cumsum(hs) / hs.sum(); lev = [hs[np.searchsorted(cs, q)] for q in (0.95, 0.68)]
    XC, YC = np.meshgrid(10 ** (0.5 * (xb[1:] + xb[:-1])), 10 ** (0.5 * (yb[1:] + yb[:-1])), indexing="ij")
    fig, ax = plt.subplots(figsize=(COL, 2.6))
    ax.contourf(XC, YC, H, levels=[lev[0], lev[1], H.max() * 1.01], colors=["#d6e2f5", "#9db9e8"], alpha=0.95)
    ax.contour(XC, YC, H, levels=lev, colors=[BLU, "#1f4e9c"], linewidths=0.6)
    mq = J("dr4_night3_masses.json")["branches"]["corr"]["M_B_dark"]; Py = KEP["P_d"] / 365.25
    ix = np.searchsorted(xb, np.log10(Py)) - 1; iy = np.searchsorted(yb, np.log10(mq[2])) - 1
    print("forecast: probability mass in cells denser than the measured point: %.3f (0.68 and 0.95 mark the two contours)" % (hs[hs > H[ix, iy]].sum() / hs.sum()))
    ax.errorbar([Py], [mq[2]], yerr=[[mq[2] - mq[0]], [mq[4] - mq[2]]], fmt="*", ms=11, color=RED, mec="k", mew=0.5, lw=0.8, zorder=6)
    ax.annotate("Gaia DR4\n(if B is faint)", xy=(Py, mq[2] * 0.86), xytext=(0.95, 0.028), fontsize=6.8, color="#a02c2c", ha="center", arrowprops=dict(arrowstyle="-", lw=0.5, color="#a02c2c"))
    ax.text(45, 0.022, "forecast before DR4\n(68% and 95% regions)", fontsize=6.8, color="#1f4e9c", ha="center")
    ax.axhline(0.075, color="k", ls=":", lw=0.6); ax.text(270, 0.087, "hydrogen-burning limit", fontsize=6.3, ha="right")
    for x_, t_ in ((1009 / 365.25, "DR3 time span"), (rep["C"]["span_d"] / 365.25, "DR4 time span")):
        ax.axvline(x_, color="0.5", ls="--", lw=0.5); ax.text(x_ * 1.07, 0.0112, t_, fontsize=6.0, color="0.35", rotation=90, va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.3, 300); ax.set_ylim(0.01, 1.5)
    ax.set_xlabel("orbital period of the outer companion (yr)"); ax.set_ylabel(r"companion mass ($M_\odot$)")
    save(fig, "fig_forecast")


# ======================================================================== 4. the astrometric orbit
def fig_astrom():
    ccd = R.load_epoch_astrometry(LIVE, "target"); t = TL(ccd); d = t.d; d["t_yr"] = d["t_yr"].astype(float)
    Db, _ = base_columns(d, "5p"); Do = orbit_columns(d, KEP["P_d"], KEP["e"], KEP["M0"]); D = np.hstack([Db, Do])
    best = None
    for j in np.exp(np.linspace(np.log(3e-4), np.log(1.0), 60)):
        s = np.sqrt(t.sig ** 2 + j ** 2); beta, cov, chi2, ld = wls(D, t.w, s); v = 0.5 * chi2 + np.sum(np.log(s))
        if best is None or v < best[0]:
            best = (v, j, beta)
    _, jit, beta = best
    TI = beta[5:9]                                          # A, B, F, G (mas)
    assert np.allclose(TI, KEP["TI"], atol=0.01), (TI, KEP["TI"])
    obs = t.w - Db @ beta[:5]; mod = Do @ TI; err = np.sqrt(t.sig ** 2 + jit ** 2)
    # 5-parameter fit alone, for the "before" scatter
    b5 = np.linalg.lstsq(Db / t.sig[:, None], t.w / t.sig, rcond=None)[0]; res5 = t.w - Db @ b5
    print("astrometric orbit refit: jitter %.3f mas; rms of single-star residuals %.3f mas, after the orbit %.3f mas; n = %d" % (jit, np.std(res5), np.std(obs - mod), len(d)))
    ctl = np.array([r_["dbic_kep"] for r_ in rep["B"]["controls"]["rows"]]); tgt = rep["B"]["transit_level"]["dbic_kep"]
    fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.45), gridspec_kw={"width_ratios": [1.05, 1, 1]})
    a = ax[0]
    a.hist(ctl, bins=np.arange(-40, 380, 10), color="0.6", lw=0)
    a.set_yscale("log"); a.set_ylim(0.6, 600); a.set_xlim(-45, 385)
    a.axvline(20, color="k", ls=":", lw=0.7); a.text(26, 60, "threshold\n(20)", fontsize=6.2, va="top")
    p997 = np.percentile(ctl, 99.7); a.axvline(p997, color=BLU, ls="--", lw=0.7); a.text(p997 - 6, 330, "99.7% of\ncontrols", fontsize=6.2, va="top", ha="right", color="#1f4e9c")
    a.annotate("target", xy=(tgt, 0.75), xytext=(tgt - 28, 14), ha="center", fontsize=6.8, color="#a02c2c", arrowprops=dict(arrowstyle="->", lw=0.7, color=RED))
    a.set_xlabel(r"$\Delta$BIC, orbit against single star"); a.set_ylabel("control stars per bin (of %d)" % len(ctl))
    plabel(a, "(a)", x=0.9, y=0.97)
    # (b) orbit of the photocentre on the sky
    a = ax[1]
    tg = np.linspace(0, KEP["P_d"], 400); Mg = KEP["M0"] + 2 * np.pi * tg / KEP["P_d"]; Eg = kepler_E(Mg, KEP["e"]); Xg = np.cos(Eg) - KEP["e"]; Yg = np.sqrt(1 - KEP["e"] ** 2) * np.sin(Eg)
    xg = TI[1] * Xg + TI[3] * Yg; yg = TI[0] * Xg + TI[2] * Yg                                  # d(alpha*) = B X + G Y, d(delta) = A X + F Y
    a.plot(xg, yg, "-", color="0.35", lw=0.8)
    td = d["t_yr"].values * 365.25; Md = KEP["M0"] + 2 * np.pi * td / KEP["P_d"]; Ed = kepler_E(Md, KEP["e"]); Xd = np.cos(Ed) - KEP["e"]; Yd = np.sqrt(1 - KEP["e"] ** 2) * np.sin(Ed)
    xm = TI[1] * Xd + TI[3] * Yd; ym = TI[0] * Xd + TI[2] * Yd; r1 = obs - mod; s_, c_ = d["sin_t"].values, d["cos_t"].values
    for k in range(len(d)):
        a.plot([xm[k], xm[k] + r1[k] * s_[k]], [ym[k], ym[k] + r1[k] * c_[k]], "-", color=BLU, lw=0.4, alpha=0.7)
    sc_ = a.scatter(xm + r1 * s_, ym + r1 * c_, s=3.5, c=d["t_yr"].values + 2017.5, cmap="viridis", lw=0, zorder=4)
    a.plot([0], [0], "+", color="k", ms=5, mew=0.7)
    a.annotate("", xy=(xg[30], yg[30]), xytext=(xg[10], yg[10]), arrowprops=dict(arrowstyle="->", lw=0.8, color="k"))
    a.set_aspect("equal"); a.invert_xaxis(); a.set_xlim(0.6, -0.6); a.set_ylim(-0.6, 0.6)
    a.set_xlabel(r"$\Delta\alpha\cos\delta$ (mas)"); a.set_ylabel(r"$\Delta\delta$ (mas)", labelpad=1)
    cb = fig.colorbar(sc_, ax=a, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=6); cb.set_label("year", fontsize=6.5, labelpad=1)
    plabel(a, "(b)", x=0.04, y=0.97)
    # (c) observed against predicted along-scan displacement
    a = ax[2]
    a.errorbar(mod, obs, err, fmt="o", ms=1.8, color="k", lw=0.4, alpha=0.8)
    a.plot([-0.6, 0.6], [-0.6, 0.6], "-", color=RED, lw=0.8)
    a.set_xlim(-0.62, 0.62); a.set_ylim(-0.75, 0.75)
    a.set_xlabel("orbit model, along scan (mas)"); a.set_ylabel("observed minus single-star model (mas)", labelpad=1)
    plabel(a, "(c)", x=0.04, y=0.97)
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig_astrom")


# ======================================================================== 5. velocities
def rv_sets():
    from astropy.table import Table
    nss = Table.read(LIVE + "/tab_nss_two_body_orbit.ecsv"); orb = nss[[str(x) == "Orbital" for x in nss["solution_type"]]][0]
    el = dict(P_d=float(orb["period"]), e=float(orb["eccentricity"]), tperi_d=float(orb["t_periastron"]), omega_deg=float(orb["arg_periastron"]),
              i_deg=float(orb["inclination"]), a0_mas=float(orb["semi_major_axis"]), plx_mas=float(orb["parallax"]))
    df = R.load_epoch_rv(LIVE, "target"); g = df[df.good].sort_values("bjd_tdb")
    sets = {"gaia_pipeline": (g["bjd_tdb"].values.astype(float), g["v"].values.astype(float), g["ev"].values.astype(float))}
    ep = J("dr4_night2_rvs_spectra.json")["epochs"]
    ok = [e for e in ep if np.isfinite(e["vB"]) and np.isfinite(e["eB"]) and e["eB"] < 40]
    sets["spectra_CaT_template"] = (np.array([e["bjd"] for e in ok]), np.array([e["vB"] for e in ok]), np.array([e["eB"] for e in ok]))
    return el, sets


def fig_rv():
    chk = J("dr4_night2_advisor_checks.json")["A_K_outer_fixed"]
    el, sets = rv_sets(); plx = el["plx_mas"] + 0.0651
    fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.4))
    keep = {}; ext = []
    for a, (lab, name, pl_) in zip(ax[:2], (("gaia_pipeline", "Gaia pipeline velocities", "(a)"), ("spectra_CaT_template", "velocities re-extracted\nfrom the epoch spectra", "(b)"))):
        t, v, e = sets[lab]; vo = NR.v_outer(t, el, plx=plx)[0]
        fx = NR.fit_model(t, v + vo, e, inner="fixed"); K, sK = NR.par(fx, "K_b"); gam = NR.par(fx, "gamma")[0]
        K0, sK0 = chk[lab]["corr_1.349"]["K_fixed"]; assert abs(K - K0) < 0.02 and abs(sK - sK0) < 0.02, (lab, K, K0)
        ph = ((t - NR.T0_B) / NR.P_B + 0.5) % 1.0 - 0.5; y = v + vo - gam; s = np.sqrt(e ** 2 + fx["jitter"] ** 2)
        a.errorbar(ph, y, s, fmt="o", ms=1.8, color="0.6", lw=0.4, zorder=1)
        edges = np.linspace(-0.5, 0.5, 9)
        for i in range(8):
            m = (ph >= edges[i]) & (ph < edges[i + 1])
            if m.sum() >= 3:
                wgt = 1 / s[m] ** 2; a.errorbar([np.average(ph[m], weights=wgt)], [np.average(y[m], weights=wgt)], [1 / np.sqrt(wgt.sum())], fmt="s", ms=3.6, color="k", lw=0.9, zorder=4)
        pg = np.linspace(-0.5, 0.5, 300); a.plot(pg, -K * np.sin(2 * np.pi * pg), "-", color=RED, lw=1.0, zorder=3)
        a.axhline(0, color="0.7", lw=0.5, zorder=0); a.set_xlim(-0.5, 0.5); ext.append((float((y - s).min()), float((y + s).max())))
        a.set_xlabel("phase of the 11.62-d orbit (0 = transit)")
        a.text(0.97, 0.04, name + "\n" + r"$K=%.1f\pm%.1f$ km s$^{-1}$" % (K, sK), transform=a.transAxes, ha="right", va="bottom", fontsize=7.5, zorder=7, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
        plabel(a, pl_)
        keep[lab] = (t, v, e, vo, K, gam, fx["jitter"])
    ax[0].set_ylabel(r"velocity (km s$^{-1}$)")
    # (c) what is left after the 11.62-d orbit, folded on the outer orbit
    a = ax[2]; t, v, e, vo, K, gam, jit = keep["gaia_pipeline"]
    res = v - gam + K * np.sin(2 * np.pi * (t - NR.T0_B) / NR.P_B); s = np.sqrt(e ** 2 + jit ** 2)
    t0 = NR.J2017_5_TCB + el["tperi_d"]; ph = ((t - t0) / el["P_d"]) % 1.0
    a.errorbar(ph, res, s, fmt="o", ms=1.8, color="0.6", lw=0.4, zorder=1)
    edges = np.linspace(0, 1, 7)
    for i in range(6):
        m = (ph >= edges[i]) & (ph < edges[i + 1])
        if m.sum() >= 3:
            wgt = 1 / s[m] ** 2; a.errorbar([np.average(ph[m], weights=wgt)], [np.average(res[m], weights=wgt)], [1 / np.sqrt(wgt.sum())], fmt="s", ms=3.6, color="k", lw=0.9, zorder=4)
    tg = t0 + np.linspace(0, 1, 300) * el["P_d"]; vg = NR.v_outer(tg, el, plx=plx)[0]
    a.plot(np.linspace(0, 1, 300), -vg, "-", color=RED, lw=1.0, label="outer orbit from astrometry", zorder=3)
    a.plot(np.linspace(0, 1, 300), vg, "--", color=BLU, lw=0.9, label="same, other node (rejected)", zorder=3)
    ext.append((float((res - s).min()), float((res + s).max())))
    lo_, hi_ = min(e_[0] for e_ in ext), max(e_[1] for e_ in ext); span = hi_ - lo_; ylim = (lo_ - 0.24 * span, hi_ + 0.03 * span)       # room below for the annotations
    print("fig_rv: data with error bars span %.1f to %.1f km/s; axis %.1f to %.1f" % (lo_, hi_, *ylim))
    for a_ in ax:
        a_.set_ylim(*ylim)
    a.axhline(0, color="0.7", lw=0.5, zorder=0); a.set_xlim(0, 1); a.set_xlabel("phase of the 790-d orbit (0 = periastron)")
    a.legend(loc="lower right", fontsize=7.5, handlelength=2.0, borderaxespad=0.4).set_zorder(7); plabel(a, "(c)")
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_rv")


# ======================================================================== 6. mass and radius of Ab
def fig_mr():
    sysj, chk = J("dr4_night2_system.json"), J("dr4_night2_advisor_checks.json")["A_K_outer_fixed"]
    eb = [r_ for r_ in csv.DictReader(l for l in open(f"{PROJ}/paper/data/eblm19_table4.csv") if not l.startswith("#"))]
    em = np.array([[float(r_[k]) for k in ("M2", "M2_lo", "M2_up", "R2", "R2_lo", "R2_up")] for r_ in eb])
    fig, ax = plt.subplots(figsize=(COL, 3.25))
    for age, ls in ((0.2, ":"), (1.0, "--"), (3.0, "-")):
        tb = S.bhac15("BHAC15_iso.2mass", age); k = (tb[:, 0] >= 0.03) & (tb[:, 0] <= 0.32)
        ax.plot(tb[k, 0], tb[k, 4], ls, color="0.3", lw=1.0, label="models, %g Gyr" % age)
    assert max(float(r_["R2"]) + float(r_["R2_up"]) for r_ in eb if float(r_["M2"]) < 0.30) < 0.46, "an object below 0.30 Msun would fall outside the plotted range"
    ax.errorbar(em[:, 0], em[:, 3], xerr=[em[:, 1], em[:, 2]], yerr=[em[:, 4], em[:, 5]], fmt="s", ms=2.3, color=BLU, lw=0.5, alpha=0.85, label="eclipsing M dwarfs")
    Rq = sysj["inner"]["joint"]["R_b_Rsun[corr]"]
    for lab, key, col, mk in (("Ab, pipeline velocities", "gaia_pipeline", RED, "o"), ("Ab, re-extracted", "spectra_CaT_template", ORA, "D")):
        K0, sK = chk[key]["corr_1.349"]["K_fixed"]
        m = [float(S.mass_from_K(np.array([K0 + dd]), np.array([1.25]), np.array([87.65]))[0]) for dd in (-sK, 0.0, sK)]
        ax.errorbar([m[1]], [Rq[2]], xerr=[[m[1] - m[0]], [m[2] - m[1]]], yerr=[[Rq[2] - Rq[1]], [Rq[3] - Rq[2]]], fmt=mk, color=col, ms=4.5, mec="k", mew=0.4, capsize=2, lw=0.9, label=lab, zorder=6)
    ax.axvline(0.075, color="k", lw=0.6, ls=":"); ax.text(0.0725, 0.452, "hydrogen-burning limit", rotation=90, fontsize=6.0, va="top", ha="right")
    ax.axvline(13 * S.MJ, color="k", lw=0.6, ls=":"); ax.text(13 * S.MJ + 0.003, 0.452, r"13 $M_{\rm J}$", rotation=90, fontsize=6.0, va="top")
    ax.axvspan(0.0, 13 * S.MJ, color=GRN, alpha=0.10, lw=0); ax.axvspan(13 * S.MJ, 0.075, color="#8c564b", alpha=0.10, lw=0)
    ax.text(0.006, 0.066, "planets", fontsize=6.0, rotation=90, va="bottom", ha="center", color="#1e7a44"); ax.text(0.044, 0.066, "brown dwarfs", fontsize=6.0, rotation=90, ha="center", va="bottom", color="#6d4c41"); ax.text(0.115, 0.066, "stars", fontsize=6.0, ha="center", va="bottom", color="0.3")
    ax.set_xlim(0.0, 0.30); ax.set_ylim(0.06, 0.46); ax.set_xlabel(r"mass ($M_\odot$)"); ax.set_ylabel(r"radius ($R_\odot$)")
    a2 = ax.twinx(); a2.set_ylim(0.06 / RJ, 0.46 / RJ); a2.set_ylabel(r"radius ($R_{\rm J}$)"); a2.tick_params(axis="y", direction="in")
    ax.tick_params(axis="y", which="both", right=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0.255, 1.0), fontsize=7.5, handletextpad=0.4, borderaxespad=0.4, labelspacing=0.3)
    save(fig, "fig_mr")


# ======================================================================== 7. transit duration and the eclipse season
def fig_tdv():
    """(a) single-transit durations; (b) and (c) from the 480 integrations of night3_cycle.py (night3_cycle_tracks.py), so that the figure shows what the
    text quotes. Until the third referee round (b) and (c) were single integrations at the geometry of the transit table (a/R* = 18.85)."""
    uni = J("dr4_night2_tdv_uniform.json"); U = uni["modes"]["harm"]; trk = J("dr4_night3_cycle_tracks.json")
    sd = U["single"]["sector_bias_sd_min"]
    yr = np.array([r["year"] for r in U["rows"]]); T = np.array([r["T14_h"] - sd[str(r["sector"])][0] / 60 for r in U["rows"]]); e = np.array([max(sd[str(r["sector"])][2], 3.0) / 60 for r in U["rows"]])
    sl = U["single"]["slope_min_per_yr"]
    wgt = 1 / e ** 2; x0 = np.average(yr, weights=wgt); cf = np.polyfit(yr - x0, T, 1, w=1 / e)
    assert abs(cf[0] * 60 - sl) < 0.6, (cf[0] * 60, sl)
    fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.4))
    a = ax[0]
    a.errorbar(yr, T, e, fmt="o", color="k", ms=2.6, lw=0.7)
    xx = np.array([2018.4, 2027.4]); a.plot(xx, np.polyval(cf, xx - x0), "-", color=RED, lw=0.9)
    a.set_xlim(2018.3, 2027.5); a.set_ylim(2.95, 4.75); a.set_xlabel("year"); a.set_ylabel("transit duration (h)")
    plabel(a, "(a)")
    a = ax[1]; yy = np.array(trk["years"]); YLO = 1.9
    for case, col, ls, lab in (("joint_harm", RED, "-", "with the drift"), ("nodrift", BLU, "--", "no drift")):
        bnd = trk["bands"][case]; p16, p50, p84 = (np.array(bnd[k_]) for k_ in ("p16", "p50", "p84"))
        a.fill_between(yy, np.where(p16 > 0, p16, YLO), np.where(p84 > 0, p84, YLO), color=col, alpha=0.20, lw=0)        # a duration of zero means no transit in that year
        a.plot(yy, np.where(p50 > 0, p50, np.nan), ls, color=col, lw=1.0, label=lab)
    j30 = int(np.argmin(np.abs(yy - 2030.0)))
    for case in ("joint_harm", "nodrift"):           # the band must give the forecast for 2030 that the text quotes (median of the stored integrations)
        med30 = float(np.median([r["T14_2030_h"] for rr in J("dr4_night3_cycle.json")["cases"][case].values() for r in rr]))
        assert abs(trk["bands"][case]["p50"][j30] - med30) < 0.02, (case, trk["bands"][case]["p50"][j30], med30)
    a.errorbar(yr, T, e, fmt="o", color="k", ms=1.8, lw=0.5, zorder=5)
    a.axvline(2030, color="0.6", lw=0.5, ls=":")
    a.set_xlim(1996, 2040); a.set_ylim(YLO, 5.0); a.set_xlabel("year"); a.set_ylabel("transit duration (h)", labelpad=1); a.legend(loc="lower right", fontsize=6.3, handlelength=2.0); plabel(a, "(b)")
    a = ax[2]
    a.fill_between([1325, 2925], 0, 1 + N.K_RR, color="#f6d55c", alpha=0.35, lw=0)
    for case, col, ls in (("joint_harm", RED, "-"), ("nodrift", BLU, "--")):
        a.plot(trk["tracks"][case]["year"], trk["tracks"][case]["b"], ls, color=col, lw=0.9)
    a.axvline(2026.9, color="k", lw=0.5, ls=":"); a.text(2040, 5.5, "today", fontsize=6.2, rotation=90, va="top")
    a.text(1365, 0.5, "transits visible", fontsize=6.2, va="center", color="#8a6d00")
    a.set_xlim(1325, 2925); a.set_ylim(0, 6); a.set_xlabel("year"); a.set_ylabel("impact parameter $|b|$", labelpad=1); plabel(a, "(c)", x=0.56)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_tdv")


# ======================================================================== 8. limits on a fourth body; where planets survive
def fig_limits():
    syn, pl, acc, wid = J("dr4_night2_synthesis.json"), J("dr4_night2_planets.json"), J("dr4_night2_accel.json"), J("dr4_night2_gaia_width.json")
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.5))
    a = ax[0]
    r1 = np.array(acc["mass_limit_95"]["r_au"]); m1 = np.array(acc["mass_limit_95"]["m4_Msun"]); k1 = (r1 >= 8) & (m1 < 1.3)
    a.plot(r1[k1], m1[k1], "-", color=BLU, lw=1.2, label="no acceleration (95%)")
    isoG = S.bhac15("BHAC15_iso.GAIA", 3.0); MG = isoG[:, -3]; Mm = isoG[:, 0]; o = np.argsort(MG); MGF = syn["abs_G_of_F_star"]
    r2 = np.array(wid["limit"]["sep_au"]); dg2 = np.array(wid["limit"]["delta_G"]); m2 = np.interp(MGF + dg2, MG[o], Mm[o]); k2 = dg2 > 1.5
    a.plot(r2[k2], np.clip(m2[k2], 0, 1.3), "-", color="#8e44ad", lw=1.2, label="image not elongated (99.7%)")
    L = syn["fourth_star_image_limits"]; r3 = np.array([x["sep_au"] for x in L]); m3 = np.array([x["mass_limit_Msun"] for x in L]); o3 = np.argsort(r3)
    a.plot(r3[o3], m3[o3], "-", color="k", lw=1.2, label=r"no second image (5$\sigma$)")
    a.axvspan(20, 200, color="0.85", lw=0, zorder=0); a.text(63, 0.04, "blind spot for\n$<0.3\\,M_\\odot$", fontsize=6.2, ha="center", va="bottom", color="0.3")
    a.set_xscale("log"); a.set_xlim(5, 2000); a.set_ylim(0, 1.25)
    a.set_xlabel("projected separation from the triple (au)"); a.set_ylabel(r"largest mass not excluded ($M_\odot$)")
    a.legend(loc="upper right", fontsize=6.3, handlelength=1.8); plabel(a, "(a)")
    a = ax[1]
    T_END = pl["T_END_yr"]
    for zone, col, name in (("A", RED, "around Aa+Ab"), ("B", ORA, "around B"), ("C", BLU, "around all three")):
        p = [x for x in pl["particles"] if x["zone"] == zone]
        lost = [(x["a0"], x["t_lost"]) for x in p if x["t_lost"] is not None]; surv = [x["a0"] for x in p if x["t_lost"] is None]
        if lost:
            a.plot(*zip(*lost), "x", color=col, ms=3, mew=0.7)
        a.plot(surv, [T_END * 2.2] * len(surv), "o", color=col, ms=2.8, mew=0, label=name)
    a.axhline(T_END, color="0.5", lw=0.5, ls="--"); a.text(0.045, T_END * 0.78, "end of the integration", fontsize=6.0, va="top", color="0.35")
    a.axvline(pl["a_in_au"], color="k", lw=0.5, ls=":"); a.axvline(pl["a_out_au"], color="k", lw=0.5, ls=":")
    a.text(pl["a_in_au"] * 0.8, 3.2, "Ab", fontsize=6.2, ha="right"); a.text(pl["a_out_au"] * 1.1, 3.2, "B", fontsize=6.2, ha="left")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(0.04, 14); a.set_ylim(2.5, T_END * 5)
    a.set_xlabel("initial orbit of the test planet (au)"); a.set_ylabel("time until lost (yr); circles: survived", labelpad=1)
    a.legend(loc="center left", fontsize=6.3, handletextpad=0.2, bbox_to_anchor=(0.02, 0.47), title="test planets on orbits", title_fontsize=7.5); plabel(a, "(b)", x=0.9, y=0.12)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_limits")


# ======================================================================== 9. Gaia's own photometry of one transit
def fig_gaiaphot():
    import pandas as pd
    import batman
    fit = json.load(open(f"{PROJ}/paper/data/fitF_317801367.json"))
    fs = R.dl_files(LIVE, "target", "EPOCH_PHOTOMETRY")
    df = pd.concat([R.as_df(R.read_any(f)) for f in fs], ignore_index=True)
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    Dj = rep["D"]
    for band, tc, mc, col, mk in (("G", "g_obs_time", "g_mag", "k", "o"), ("BP", "bp_obs_time", "bp_mag", BLU, "^"), ("RP", "rp_obs_time", "rp_mag", RED, "v")):
        t = R.tcb2tdb(pd.to_numeric(df[tc], errors="coerce").values + R.JD_OFF); m = pd.to_numeric(df[mc], errors="coerce").values
        ok = np.isfinite(t) & np.isfinite(m); t, m = t[ok], m[ok]
        n = np.round((t - R.P_B * 0 - R.T0_B) / R.P_B); dt = (t - (R.T0_B + n * R.P_B)) * 24
        med = Dj[band]["oot_median"]; sd = Dj[band]["oot_robust_sd_mmag"]
        assert len(m) == Dj[band]["n"], (band, len(m), Dj[band]["n"])
        k = np.abs(dt) < 9
        ax.errorbar(dt[k], 1e3 * (m[k] - med), sd, fmt=mk, ms=3, color=col, lw=0.6, label="%s (%d epochs in all)" % (band, len(m)))
    pm = batman.TransitParams(); pm.t0, pm.per, pm.rp, pm.a, pm.ecc, pm.w = 0.0, R.P_B, fit["k"][1], fit["aR"][1], 0.0, 90.0
    pm.inc = fit["inc_deg"][1]; pm.u, pm.limb_dark = [N.U1, N.U2], "quadratic"
    tg = np.linspace(-9, 9, 600) / 24; fl = batman.TransitModel(pm, tg).light_curve(pm)
    ax.plot(tg * 24, -2.5e3 * np.log10(fl), "-", color="0.45", lw=0.9, zorder=0, label="TESS transit model")
    ax.invert_yaxis(); ax.set_xlim(-9, 9); ax.set_ylim(19, -8)
    ax.set_xlabel("time from predicted mid-transit (h)"); ax.set_ylabel("dimming (mmag)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.5, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.2, frameon=False)
    save(fig, "fig_gaiaphot")


def fig_pixel():
    """The v3 pixel maps, redrawn with labelled colour bars and spacing for 7.5-pt numbers. Same inputs, same quantities."""
    from matplotlib.ticker import MaxNLocator
    z = np.load(f"{PROJ}/results/pixel_maps_317801371.npz"); RM = np.load(f"{PROJ}/results/rotation_maps_317801371.npz")
    secs = [6, 33, 107, 108]
    fig, axs = plt.subplots(2, 4, figsize=(FULL, 3.55))
    for j, sec in enumerate(secs):
        fs, md, cR, cT = z[f"pos_{sec}"]; Sn = z[f"S_{sec}"]; Cmap = RM[f"C_{sec}"]
        for i, (img, cm, lab) in enumerate(((Cmap / np.nanmax(Cmap), "magma", "rotation signal (normalised)"), (Sn, "viridis", "transit S/N"))):
            ax = axs[i, j]
            im = ax.imshow(img, origin="lower", cmap=cm, interpolation="nearest")
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=7.5, width=0.4, length=2)
            cb.locator = MaxNLocator(nbins=4, integer=(i == 1)); cb.update_ticks()
            ax.plot(*md, "x", color="#ff4040", ms=7, mew=1.5); ax.plot(*fs, "+", color="white", ms=9, mew=1.5)
            if i == 1:
                ax.plot(*cT, "s", mfc="none", mec="#ff3df5", ms=7, mew=1.1)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(2.5, 8.5); ax.set_ylim(2.5, 8.5)
            if j == 0:
                ax.set_ylabel(lab, fontsize=8)
            if i == 0:
                ax.set_title(f"Sector {sec}", fontsize=8, pad=3)
    fig.tight_layout(w_pad=1.3, h_pad=0.2)
    save(fig, "fig_pixel")


def fig_carried():
    fig_pixel(); V3.fig_psf(); V3.fig_sectors(); V3.fig_fit()


if __name__ == "__main__":
    todo = sys.argv[1:] or ["system", "oc", "forecast", "astrom", "rv", "mr", "tdv", "limits", "gaiaphot", "carried"]
    for name in todo:
        globals()[f"fig_{name}"]()
