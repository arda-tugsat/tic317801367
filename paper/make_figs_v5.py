"""Figures of manuscript v5 (TIC 317801367 is a triple star; final version).

The figures of v5 are those of v4 without the forecast figure; two are redrawn here, because the test planets are now given as the
share of eight starting positions that survive (night3_planets_phases.py): the band of Figure 1b and panel (b) of the limits
figure. This script runs the code of make_figs_v4.py unchanged (same inputs, same asserts) with the output directory and the
listing of numbers replaced, and then replaces the two functions. make_figs_v4.py and paper/figures_v4/ are not modified.

Output: paper/figures_v5/*.pdf (+ .png previews)
Run:    env -u PYTHONPATH <venv312>/python.exe -I -W ignore paper/make_figs_v5.py [name ...]
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
_src = open(f"{HERE}/make_figs_v4.py", encoding="utf-8").read()
for _a, _b in (('OUT = f"{PROJ}/paper/figures_v4"', 'OUT = f"{PROJ}/paper/figures_v5"'), ('{PROJ}/paper/v4/numbers_listing.txt', '{PROJ}/paper/v5/numbers_listing.txt'),
               # two labels moved off the data (the label "brown dwarfs" was crossed by two model lines; the box of panel (b) covered a point)
               ('ax.text(0.044, 0.066, "brown dwarfs"', 'ax.text(0.030, 0.066, "brown dwarfs"'),
               ('("spectra_CaT_template", "velocities re-extracted\\nfrom the epoch spectra", "(b)")', '("spectra_CaT_template", "re-extracted velocities", "(b)")')):
    assert _src.count(_a) == 1, _a
    _src = _src.replace(_a, _b)
_cut = 'if __name__ == "__main__":'
assert _src.count(_cut) == 1
exec(compile(_src[:_src.index(_cut)], f"{HERE}/make_figs_v4.py", "exec"), globals())
assert OUT.endswith("figures_v5")
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap, BoundaryNorm

AMB = "#e0a000"


def _phases():
    ph = J("dr4_night3_planets_phases.json"); assert ph["complete"], "the phase runs are not complete"
    n = {z: ph["zones"][z]["n_phases"] for z in ph["zones"]}; assert len(set(n.values())) == 1 and str(list(n.values())[0]) == {"eight": "8"}[NUM("nFvPhN")]
    return ph, list(n.values())[0]


def _edges(aa):
    return np.r_[aa[0] ** 1.5 / aa[1] ** 0.5, np.sqrt(aa[:-1] * aa[1:]), aa[-1] ** 1.5 / aa[-2] ** 0.5]


# ======================================================================== 1. the system
def fig_system():
    sysj = J("dr4_night2_system.json"); mj = J("dr4_night3_masses.json"); ph, NPH = _phases()
    d = sysj["host"]["corr"]["distance_pc"][2]; a_in = mj["a_in_au"][2]; ao = mj["branches"]["corr"]["a_out_au"]
    Rs = sysj["host"]["corr"]["R_star"][2]; mB = mj["branches"]["corr"]["M_B_dark"][2]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL, 2.55), gridspec_kw={"width_ratios": [1, 1.45]})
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
    ax2.set_xscale("log"); ax2.set_xlim(3e-3, 40); ax2.set_ylim(-1.85, 1.3)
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
    # the band: one cell per test planet, coloured by the number of starting positions from which it survives
    for zone in ("S", "A", "C"):
        rows = ph["zones"][zone]["rows"]; aa = np.array([r_["a0"] for r_ in rows]); ed = _edges(aa); assert np.all(np.diff(aa) > 0)
        for i_, r_ in enumerate(rows):
            k_ = r_["n_survive"]; col = GRN if k_ == NPH else (RED if k_ == 0 else AMB)
            ax2.fill_between([ed[i_], ed[i_ + 1]], -0.52, -0.36, color=col, alpha=0.45 if col != AMB else 1.0, lw=0)
        ax2.text(np.sqrt(ed[0] * ed[-1]), -0.60, {"S": "around Aa", "A": "around Aa+Ab", "C": "around all three"}[zone], ha="center", va="top", fontsize=MINPT, color="0.25")
    ax2.legend(handles=[Patch(fc=GRN, alpha=0.45, label="all"), Patch(fc=AMB, label="some"), Patch(fc=RED, alpha=0.45, label="none")], title="test planets survive from %s starting positions:" % NUM("nFvPhN"),
               loc="lower center", bbox_to_anchor=(0.5, 0.05), ncol=3, frameon=False, fontsize=MINPT, title_fontsize=MINPT, handlelength=1.2, columnspacing=1.2, handletextpad=0.4, borderaxespad=0.0)
    plabel(ax2, "(b)", x=0.0, y=1.0)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_system")


# ======================================================================== 8. limits on a fourth body; where planets survive
def fig_limits():
    syn, acc, wid = J("dr4_night2_synthesis.json"), J("dr4_night2_accel.json"), J("dr4_night2_gaia_width.json"); pl = J("dr4_night2_planets.json"); ph, NPH = _phases()
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.5), gridspec_kw={"width_ratios": [1, 1.12]})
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
    # (b) one row per family of orbits, one cell per test planet, coloured by the number of starting positions from which it survives
    a = ax[1]
    cols = [RED] + [plt.cm.YlOrBr(x_) for x_ in np.linspace(0.75, 0.25, NPH - 1)] + [GRN]; cmap = ListedColormap(cols); norm = BoundaryNorm(np.arange(-0.5, NPH + 1), cmap.N)
    fam = (("S", "around Aa,\ninside Ab"), ("A", "around\nAa+Ab"), ("B", "around B"), ("C", "around\nall three"))
    for j_, (zone, name) in enumerate(fam):
        rows = ph["zones"][zone]["rows"]; aa = np.array([r_["a0"] for r_ in rows]); ed = _edges(aa); y_ = len(fam) - 1 - j_
        for i_, r_ in enumerate(rows):
            a.fill_between([ed[i_], ed[i_ + 1]], y_ - 0.33, y_ + 0.33, color=cmap(norm(r_["n_survive"])), lw=0)
    a.set_yticks(range(len(fam))); a.set_yticklabels([n_ for _, n_ in fam][::-1]); a.set_ylim(-0.62, len(fam) + 0.08); a.tick_params(axis="y", which="both", length=0)
    for x_, t_ in ((pl["a_in_au"], "Ab"), (pl["a_out_au"], "B")):
        for y0_, y1_ in ((-0.62, 0.55), (1.45, len(fam) - 0.45)):
            a.plot([x_, x_], [y0_, y1_], color="k", lw=0.5, ls=":")
        a.text(x_, len(fam) - 0.40, t_, fontsize=MINPT, ha="center", va="bottom")
    assert fam[2][0] == "B"; a.text(0.70, 1.0, "(distance from B)", fontsize=MINPT, ha="left", va="center", color="0.25")
    a.set_xscale("log"); a.set_xlim(0.015, 14); a.set_xlabel("initial orbit of the test planet (au)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); cb = fig.colorbar(sm, ax=a, pad=0.02, fraction=0.05, ticks=range(0, NPH + 1, 2)); cb.set_label("starting positions that survive (of %d)" % NPH, fontsize=MINPT); cb.ax.tick_params(labelsize=MINPT, length=2)
    plabel(a, "(b)", x=0.03, y=0.12)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_limits")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["system", "oc", "astrom", "rv", "mr", "tdv", "limits", "gaiaphot", "carried"]
    for name in todo:
        globals()[f"fig_{name}"]()
