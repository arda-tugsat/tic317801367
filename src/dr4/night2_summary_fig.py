"""Summary figure for the night-2 report (reads results/*.json only; no new measurement is made here, except three
illustrative three-body tracks of the impact parameter, which use night2_cycle.py's own functions).
Output: figures/dr4/night2_system_summary.png
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N
import night2_cycle as C
import night2_system as S

PROJ = N.PROJ
RJ = 0.10276          # IAU nominal equatorial radius, as in the paper


def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    R = lambda f: json.load(open(f"{PROJ}/results/{f}"))
    syn, pl, acc, wid, uni, sysj, chk = (R("dr4_night2_synthesis.json"), R("dr4_night2_planets.json"), R("dr4_night2_accel.json"), R("dr4_night2_gaia_width.json"),
                                         R("dr4_night2_tdv_uniform.json"), R("dr4_night2_system.json"), R("dr4_night2_advisor_checks.json"))
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.4))

    # ---------------- A: map of the system on a logarithmic distance axis
    a = ax[0]
    a.set_xscale("log"); a.set_xlim(0.03, 2500); a.set_ylim(0, 1.25)
    A, B, Cz = pl["summary"]["A"], pl["summary"]["B"], pl["summary"]["C"]
    a.axvspan(A["widest_stable_run"][0], A["widest_stable_run"][1], ymin=0.0, ymax=0.16, color="tab:green", alpha=0.35)
    a.axvspan(Cz["widest_stable_run"][0], 2500, ymin=0.0, ymax=0.16, color="tab:green", alpha=0.35)
    a.axvspan(A["widest_stable_run"][1], Cz["widest_stable_run"][0], ymin=0.0, ymax=0.16, color="tab:red", alpha=0.18)
    a.text(0.40, 0.215, "planets\nsurvive", ha="center", fontsize=7, color="darkgreen"); a.text(40, 0.215, "planets survive (around all three stars)", ha="center", fontsize=7, color="darkgreen")
    a.text(1.7, 0.215, "cleared", ha="center", fontsize=7, color="firebrick")
    for x, lab, col, yt in ((pl["a_in_au"], "b  (0.11 M$_\\odot$ star)\n0.111 au, 11.62 d", "tab:orange", 0.50), (pl["a_out_au"], "outer M dwarf\n(0.27 M$_\\odot$)\n1.97 au, 790 d", "tab:red", 0.36)):
        a.plot([x], [0.08], "o", color=col, ms=9, zorder=5); a.annotate(lab, (x, 0.08), (x, yt), ha="center", fontsize=7.5, arrowprops=dict(arrowstyle="-", lw=0.6))
    a.plot([0.036], [0.08], "*", color="gold", mec="k", ms=17, zorder=5); a.text(0.0315, 0.215, "F star\n(at 0)", fontsize=7.5, ha="left")
    # what could still hide: upper limit on the mass of a fourth body
    r1 = np.array(acc["mass_limit_95"]["r_au"]); m1 = np.array(acc["mass_limit_95"]["m4_Msun"]); k1 = (r1 >= 8) & (m1 < 1.3)
    a.plot(r1[k1], m1[k1], "-", color="tab:blue", lw=1.8, label="no acceleration of the system (95 %)")
    isoG = S.bhac15("BHAC15_iso.GAIA", 3.0); MG = isoG[:, -3]; Mm = isoG[:, 0]; o = np.argsort(MG); MGF = syn["abs_G_of_F_star"]
    r2 = np.array(wid["limit"]["sep_au"]); dg2 = np.array(wid["limit"]["delta_G"]); m2 = np.interp(MGF + dg2, MG[o], Mm[o]); k2 = (dg2 > 1.5)
    a.plot(r2[k2], np.clip(m2[k2], 0, 1.3), "-", color="tab:purple", lw=1.8, label="image not elongated (99.7 %)")
    L = syn["fourth_star_image_limits"]; r3 = np.array([x["sep_au"] for x in L]); m3 = np.array([x["mass_limit_Msun"] for x in L]); o3 = np.argsort(r3)
    a.plot(r3[o3], m3[o3], "-", color="k", lw=1.8, label="no second star in Gaia's raw images (5$\\sigma$)")
    a.set_ylabel("heaviest fourth body that could still hide (M$_\\odot$)"); a.set_xlabel("distance from the F star (au)")
    a.legend(fontsize=7, loc="upper left", title="a fourth body ABOVE a curve is excluded", title_fontsize=7); a.set_title("Map of the system and limits on a fourth body", fontsize=10)

    # ---------------- B: mass-radius
    a = ax[1]
    for age, ls in ((0.2, ":"), (1.0, "--"), (3.0, "-")):
        t = S.bhac15("BHAC15_iso.2mass", age); k = (t[:, 0] >= 0.04) & (t[:, 0] <= 0.22)
        a.plot(t[k, 0], t[k, 4], ls, color="0.35", lw=1.2, label=f"model stars / brown dwarfs, {age:g} Gyr (BHAC15)")
    eblm = np.array([[0.1077, 0.1381], [0.1018, 0.1318], [0.0995, 0.1283], [0.159, 0.1913]])
    a.errorbar(eblm[:, 0], eblm[:, 1], xerr=[0.0094, 0.0026, 0.0091, 0.0145], yerr=[0.0060, 0.0012, 0.0057, 0.0085], fmt="s", color="tab:blue", ms=4, lw=0.8, capsize=2,
               label="measured eclipsing M dwarfs (EBLM XIX, arXiv:2610.18338, Table 4)")
    Rq = sysj["inner"]["joint"]["R_b_Rsun[corr]"]
    Kf = chk["A_K_outer_fixed"]
    for lab, key, col, dy in (("Gaia pipeline velocities", "gaia_pipeline", "tab:red", 0.0), ("my re-extraction (Ca II template)", "spectra_CaT_template", "tab:orange", 0.0012)):
        K0, sK = Kf[key]["corr_1.349"]["K_fixed"]
        m = [float(S.mass_from_K(np.array([K0 + d]), np.array([1.25]), np.array([87.65]))[0]) for d in (-sK, 0.0, sK)]
        a.errorbar([m[1]], [Rq[2] + dy], xerr=[[m[1] - m[0]], [m[2] - m[1]]], yerr=[[Rq[2] - Rq[1]], [Rq[3] - Rq[2]]], fmt="o", color=col, ms=6, capsize=3, label=f"b: mass from {lab}")
    a.axvline(0.075, color="tab:brown", lw=0.8, ls="-."); a.text(0.0755, 0.205, "hydrogen-burning limit", rotation=90, fontsize=7, color="tab:brown", va="top")
    a.axvline(13 * S.MJ, color="tab:green", lw=0.8, ls="-."); a.text(13 * S.MJ + 0.0008, 0.205, "13 M$_{Jup}$", rotation=90, fontsize=7, color="tab:green", va="top")
    a.set_xlim(0.0, 0.2); a.set_ylim(0.05, 0.21); a.set_xlabel("mass (M$_\\odot$)"); a.set_ylabel("radius (R$_\\odot$)")
    a2 = a.twinx(); a2.set_ylim(0.05 / RJ, 0.21 / RJ); a2.set_ylabel("radius (R$_{Jup}$)")
    a.legend(fontsize=6.3, loc="lower right"); a.set_title("What is the 11.62-day companion? A small star", fontsize=10)

    # ---------------- C: transit duration, past and future
    a = ax[2]
    el = N.system_elements(); aR = 18.85
    def track(dOm, i_in):
        tf, cf, _ = C.track(C.build(dOm, i_in, el, aR), +60.0, step=0.5); tb, cb, _ = C.track(C.build(dOm, i_in, el, aR), -60.0, step=0.5)
        t = np.r_[tb[::-1][:-1], tf]; c = np.r_[cb[::-1][:-1], cf]; b = aR * np.abs(C.smooth(c)); T = N.t14_of(np.clip(b, 0, 1.2), aR); T[b > 1 + N.K_RR] = np.nan
        return C.T_NOW + t, T
    mode = "harm" if "harm" in uni["modes"] else list(uni["modes"])[0]
    U = uni["modes"][mode]; bd = U["bdot_calibrated"][0]
    for dOm, i_in, col, lab in ((C.solve_dOm(bd, 87.65, el, aR, "prograde"), 87.65, "tab:red", f"three-body track, drift as fitted ({bd:+.4f} per yr)"),
                                (C.solve_dOm(bd, 92.35, el, aR, "prograde"), 92.35, "tab:red", None), (0.0, 87.65, "tab:blue", "three-body track, no drift (planes 14° apart, nodes aligned)")):
        if dOm is None:
            continue
        x, T = track(dOm, i_in); a.plot(x, T, "-" if i_in < 90 else "--", color=col, lw=1.3, label=lab)
    sd = U["single"]["sector_bias_sd_min"]
    yr = np.array([r["year"] for r in U["rows"]]); T = np.array([r["T14_h"] - sd[str(r["sector"])][0] / 60 for r in U["rows"]]); e = np.array([max(sd[str(r["sector"])][2], 3.0) / 60 for r in U["rows"]])
    a.errorbar(yr, T, e, fmt="o", color="k", ms=3.5, lw=0.8, label="18 TESS transits (raw pixels, one reduction; errors from fake transits)")
    a.set_xlim(1996, 2046); a.set_ylim(2.0, 5.0); a.set_xlabel("year"); a.set_ylabel("transit duration (h)")
    a.legend(fontsize=6.8, loc="lower right"); a.set_title("Is the transit getting longer? Prediction to test", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{PROJ}/figures/dr4/night2_system_summary.png", dpi=150); plt.close(fig)
    print("written figures/dr4/night2_system_summary.png")


if __name__ == "__main__":
    main()
