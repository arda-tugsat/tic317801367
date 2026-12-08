"""EXPLORATORY (2026-12-05, eighth referee round, science M1, m1, m7; NOT pre-registered): the class probabilities of Ab
(night2_synthesis.py) by numerical integration, without random numbers.

At a fixed companion mass m the model separates: the velocity likelihood depends on (m, M1, i), the radius likelihood on
(m, age). The weight of a class is therefore

    w_c = p0_c / ln(hi/lo) * integral over ln m of  A(m) * B(m),
    A(m) = E[L_K]  over M1 ~ N(1.25, 0.08) and i ~ N(87.65, 0.45) deg      (Gauss-Hermite)
    B(m) = E[L_R]  over the age prior                                        (Gauss-Legendre between the tabulated ages)

and the integral over ln m is taken by Gauss-Legendre inside every cell of the radius grid of the model.
Constants, priors, K_of and the isochrone reader are imported from the model code (night2_synthesis.py, night2_system.py).
The radius function is written again here, because it is a closure inside the model; control (a) compares it with the
radii that every model run prints.

Variants: radii linear in mass (the model) or in log mass (night3_class_mc_interp.py); radii linear in log age (the model)
or in age. Also a test that leaves one isochrone out and predicts it from its two neighbours.

Design and rules for print: research/08_DR4_NIGHT2_LOG.md, entry of 2026-12-05 "eighth referee round received", Design 2.
usage:  night3_class_quad.py        -> results/dr4_night3_class_quad.json
"""
import glob, importlib, json, os, re, sys, time

import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE)).replace("\\", "/")
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
FLAGSETS = {"_prior_corr": ("prior_corr",), "_radius_sys_prior_corr": ("radius_sys", "prior_corr"), "_radius_shift_prior_corr": ("radius_shift", "prior_corr")}
AGES_TAB = [0.05, 0.08, 0.1, 0.12, 0.2, 0.3, 0.4, 0.5, 0.625, 0.8, 1.0, 2.0, 3.0, 4.0, 5.0, 8.0]      # night2_synthesis.py line 73
CLASSES = ("planet", "brown dwarf", "star")
KEY0 = "K=outer_fixed/gaia_pipeline | R=corr (741 pc) | gauss"


def model(flags):
    """the model module with the given flags (it reads them from sys.argv when it is imported)"""
    sys.argv = ["night2_synthesis.py", *flags]
    import night2_synthesis as M
    return importlib.reload(M)


def gl(a, b, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (a + b), 0.5 * (b - a) * w


class Radii:
    """the radius function of the model: isochrones put on 240 masses, then bilinear in (index of the age, index of log m)"""

    def __init__(self, S, mass="lin", age="log"):
        self.mgrid = np.exp(np.linspace(np.log(0.012), np.log(0.30), 240)); self.lm = np.log(self.mgrid); self.age = age
        iso = [S.bhac15("BHAC15_iso.2mass", a) for a in AGES_TAB]
        if mass == "lin":
            self.Rg = np.array([np.interp(self.mgrid, t[:, 0], t[:, 4]) for t in iso])
        else:
            self.Rg = np.array([np.interp(self.lm, np.log(t[:, 0]), t[:, 4]) for t in iso])
        self.la = np.log(AGES_TAB); self.a = np.array(AGES_TAB)

    def __call__(self, m, age):
        """m and age are arrays that broadcast against each other"""
        m, age = np.broadcast_arrays(np.asarray(m, float), np.asarray(age, float))
        x = np.interp(np.log(age), self.la, np.arange(len(self.a))) if self.age == "log" else np.interp(age, self.a, np.arange(len(self.a)))
        i = np.clip(np.floor(x).astype(int), 0, len(self.a) - 2); fx = x - i
        y = np.interp(np.log(m), self.lm, np.arange(len(self.mgrid))); j = np.clip(np.floor(y).astype(int), 0, len(self.mgrid) - 2); fy = y - j
        Rg = self.Rg
        return Rg[i, j] * (1 - fx) * (1 - fy) + Rg[i + 1, j] * fx * (1 - fy) + Rg[i, j + 1] * (1 - fx) * fy + Rg[i + 1, j + 1] * fx * fy


def age_measure(kind, n):
    """nodes (ages) and weights of the age prior; the weights sum to 1"""
    A, W = [], []
    if kind in ("uniform", "log_uniform"):
        lo, hi = 0.05, 6.0; br = sorted({lo, hi} | {a for a in AGES_TAB if lo < a < hi})
        for a, b in zip(br[:-1], br[1:]):
            u, w = gl(np.log(a), np.log(b), n)
            A.append(np.exp(u)); W.append(w * (np.exp(u) / (hi - lo) if kind == "uniform" else 1.0 / np.log(hi / lo)))
    else:                                                          # split normal in ln(age), clipped to 0.05-8 Gyr (night2_synthesis.py line 86)
        mu, sl, sh, lo, hi = np.log(2.95), 0.690, 0.522, 0.05, 8.0
        br = sorted({np.log(lo), np.log(hi), mu} | {np.log(a) for a in AGES_TAB if lo < a < hi})
        for a, b in zip(br[:-1], br[1:]):
            u, w = gl(a, b, n); s = sl if b <= mu + 1e-12 else sh
            A.append(np.exp(u)); W.append(w * norm.pdf((u - mu) / s) / s)
        A += [np.array([lo]), np.array([hi])]; W += [np.array([norm.cdf((np.log(lo) - mu) / sl)]), np.array([norm.sf((np.log(hi) - mu) / sh)])]
    A, W = np.concatenate(A), np.concatenate(W)
    return A, W


def mass_nodes(lo, hi, lm_grid, n):
    """Gauss-Legendre in ln m inside every cell of the radius grid between lo and hi (below the grid: 200 equal cells)"""
    a, b = np.log(lo), np.log(hi); inner = [x for x in lm_grid if a < x < b]
    br = [a] + inner + [b] if inner else list(np.linspace(a, b, 201))
    if inner and inner[0] - a > 2 * (lm_grid[1] - lm_grid[0]):     # part of the class lies below the grid
        br = list(np.linspace(a, inner[0], 201)) + inner[1:] + [b]
    U, W = [], []
    for x0, x1 in zip(br[:-1], br[1:]):
        u, w = gl(x0, x1, n); U.append(u); W.append(w)
    U, W = np.concatenate(U), np.concatenate(W)
    return np.exp(U), W / (b - a)


def A_of(M, m, K0, sK, like, nh):
    """E[L_K] over the stellar mass and the inclination, for every mass in m"""
    x1, w1 = np.polynomial.hermite.hermgauss(nh[0]); x2, w2 = np.polynomial.hermite.hermgauss(nh[1])
    M1 = 1.25 + np.sqrt(2) * 0.08 * x1; inc = np.radians(87.65 + np.sqrt(2) * 0.45 * x2); assert M1.min() > 0
    z = (K0 - M.K_of(m[:, None, None], M1[None, :, None], inc[None, None, :])) / sK
    LK = np.exp(-0.5 * z ** 2) if like == "gauss" else (1 + z ** 2 / 4) ** (-2.5)
    return np.einsum("mij,i,j->m", LK, w1, w2) / np.pi


def compute(M, stored, rad, res):
    """all 36 rows for three age priors, and the velocity-only probabilities"""
    nm, na, nh = (4, 8, (30, 16)) if res == 1 else (8, 16, (40, 20))
    Ks = stored["K_inputs"]; Rs = stored["R_b_inputs"]; out = dict(age={k: {} for k in ("gaia_flame", "uniform", "log_uniform")}, K_only={})
    nodes = {c: mass_nodes(M.PRIOR_R1[c][0], M.PRIOR_R1[c][1], rad.lm, nm) for c in CLASSES}
    meas = {k: age_measure(k, na) for k in out["age"]}
    for k, (a_, w_) in meas.items():
        assert abs(w_.sum() - 1) < 1e-9, (k, w_.sum())
    # B(m) for every radius input and age prior
    B = {}
    for rlab, rq in Rs.items():
        R0 = rq["median"] * (1.0 + M.R_SHIFT); sR = float(np.hypot(rq["sigma"], M.R_SYS * rq["median"]))
        for c in CLASSES:
            m, _ = nodes[c]
            if c == "planet":
                sig = np.hypot(sR, 0.20 * M.RJ); val = np.exp(-0.5 * ((R0 - 1.15 * M.RJ) / sig) ** 2) / sig
                for k in meas:
                    B[rlab, c, k] = np.full(len(m), val)
            else:
                for k, (ages, wa) in meas.items():
                    Rm = 1.03 * rad(m[:, None], ages[None, :]); sig = np.hypot(sR, 0.05 * Rm)
                    B[rlab, c, k] = (np.exp(-0.5 * ((R0 - Rm) / sig) ** 2) / sig) @ wa
    for klab, (K0, sK) in Ks.items():
        for like in ("gauss", "student_t4"):
            A = {c: A_of(M, nodes[c][0], K0, sK, like, nh) for c in CLASSES}
            for rlab in Rs:
                key = f"K={klab} | R={rlab} | {like}"
                wK = {c: M.PRIOR_R1[c][2] * float(nodes[c][1] @ A[c]) for c in CLASSES}; t = sum(wK.values()); out["K_only"][key] = {c: wK[c] / t for c in CLASSES}
                for k in meas:
                    w = {c: M.PRIOR_R1[c][2] * float(nodes[c][1] @ (A[c] * B[rlab, c, k])) for c in CLASSES}; t = sum(w.values()); out["age"][k][key] = {c: w[c] / t for c in CLASSES}
    return out


def extremes(rows):
    return dict(star_min=min(v["star"] for v in rows.values()), planet_max=max(v["planet"] for v in rows.values()), bd_max=max(v["brown dwarf"] for v in rows.values()),
                star_min_row=min(rows, key=lambda k: rows[k]["star"]))


def leave_one_out(S):
    """each interior isochrone predicted from its two neighbours, linear in log age and linear in age;
    masses of 0.05-0.20 Msun that are tabulated in all three isochrones"""
    iso = [S.bhac15("BHAC15_iso.2mass", a) for a in AGES_TAB]; rows = []
    for i in range(1, len(AGES_TAB) - 1):
        a0, a1, a2 = AGES_TAB[i - 1], AGES_TAB[i], AGES_TAB[i + 1]
        common = set(np.round(iso[i - 1][:, 0], 4)) & set(np.round(iso[i][:, 0], 4)) & set(np.round(iso[i + 1][:, 0], 4))
        ms = np.array(sorted(m for m in common if 0.05 - 1e-9 <= m <= 0.20 + 1e-9)); assert len(ms) >= 8, (a1, ms)
        R0, R1, R2 = (np.array([t[np.argmin(abs(t[:, 0] - m)), 4] for m in ms]) for t in (iso[i - 1], iso[i], iso[i + 1]))
        plog = R0 + (R2 - R0) * (np.log(a1) - np.log(a0)) / (np.log(a2) - np.log(a0)); plin = R0 + (R2 - R0) * (a1 - a0) / (a2 - a0)
        elog, elin = plog / R1 - 1, plin / R1 - 1; bd = ms < 0.0751
        rows.append(dict(age=a1, masses=ms.tolist(), n_brown_dwarf_masses=int(bd.sum()), log_age_mean=float(elog.mean()), lin_age_mean=float(elin.mean()),
                         log_age_bd_mean=float(elog[bd].mean()) if bd.any() else None, lin_age_bd_mean=float(elin[bd].mean()) if bd.any() else None,
                         log_age_min=float(elog.min()), log_age_max=float(elog.max()), lin_age_min=float(elin.min()), lin_age_max=float(elin.max())))
    return dict(mass_range=[0.05, 0.20], rows=rows)


if __name__ == "__main__":
    t0 = time.time(); out = dict(note="class probabilities of Ab by numerical integration (no random numbers); see night3_class_quad.py", sets={}, controls={})
    worst_res = 0.0
    for tag, flags in FLAGSETS.items():
        M = model(flags); S = M.S
        stored = json.load(open(f"{PROJ}/results/dr4_night2_synthesis{tag}.json")); assert sorted(stored["flags"]) == sorted(flags)
        assert all(abs(stored["prior_radius_divided_out"][c] - M.PRIOR_R1[c][2]) < 1e-12 for c in CLASSES)
        ent = {}
        for mass in ("lin", "log"):
            for age in ("log", "lin"):
                rad = Radii(S, mass, age); hi = compute(M, stored, rad, 2)
                if mass == "lin" and age == "log" or tag == "_prior_corr":
                    lo = compute(M, stored, rad, 1)
                    dres = max(abs(hi["age"][k][r][c] - lo["age"][k][r][c]) for k in hi["age"] for r in hi["age"][k] for c in CLASSES)
                    dres = max(dres, max(abs(hi["K_only"][r][c] - lo["K_only"][r][c]) for r in hi["K_only"] for c in CLASSES)); worst_res = max(worst_res, dres)
                ent[f"mass_{mass}__age_{age}"] = dict(rows=hi["age"], K_only=hi["K_only"], extremes={k: extremes(v) for k, v in hi["age"].items()})
                e = ent[f"mass_{mass}__age_{age}"]["extremes"]
                print(f"{tag:26s} radii {mass} in mass, {age} in age: " + "; ".join(f"{k} star >= {100 * v['star_min']:.4f}, planet <= {100 * v['planet_max']:.4f}, bd <= {100 * v['bd_max']:.4f}" for k, v in e.items()), flush=True)
        out["sets"][tag] = ent
        if tag == "_prior_corr":
            # control (a): the radius function against the radii that the model run printed
            log = sorted(glob.glob(f"{PROJ}/results/class_mc/logs/dr4_night3_synthesis_prior_corr_seed21_N2000000.txt"))[0]; rad = Radii(S, "lin", "log"); n_cmp = 0; worst = 0.0
            for line in open(log, encoding="utf-8", errors="replace"):
                mm = re.match(r"\s+([0-9.]+) Gyr: ([0-9.]+) / ([0-9.]+) / ([0-9.]+) / ([0-9.]+)", line)
                if mm:
                    a = float(mm.group(1)); mine = rad(np.array([0.060, 0.075, 0.090, 0.115]), np.full(4, a)); theirs = np.array([float(mm.group(i)) for i in range(2, 6)])
                    worst = max(worst, float(abs(mine - theirs).max())); n_cmp += 4
            out["controls"]["radius_function"] = dict(n_compared=n_cmp, max_abs_diff_Rsun=worst, passed=bool(n_cmp == 20 and worst <= 0.00051))
            print(f"control (a): {n_cmp} radii of the model log compared, largest difference {worst:.5f} Rsun (printed with 3 decimals)")
            out["leave_one_isochrone_out"] = leave_one_out(S)
    # control (b): the Monte Carlo means against the integrals, in units of the standard error
    zs = {}
    for tag in FLAGSETS:
        mean = json.load(open(f"{PROJ}/results/class_mc/dr4_night3_synthesis{tag}_mean.json")); se = json.load(open(f"{PROJ}/results/class_mc/dr4_night3_synthesis{tag}_se.json"))
        q = out["sets"][tag]["mass_lin__age_log"]; z = []
        for k in q["rows"]:
            for r in q["rows"][k]:
                for c in CLASSES:
                    s_ = se["age_sensitivity"][k]["rows"][r][c]
                    if s_ > 0: z.append((mean["age_sensitivity"][k]["rows"][r][c] - q["rows"][k][r][c]) / s_)
        zk = [(mean["classes"][r]["K_only_radius_free_prior"][c] - q["K_only"][r][c]) / se["classes"][r]["K_only_radius_free_prior"][c] for r in q["K_only"] for c in CLASSES if se["classes"][r]["K_only_radius_free_prior"][c] > 0]
        runs = [json.load(open(f)) for f in sorted(glob.glob(f"{PROJ}/results/class_mc_loginterp/dr4_night3_synthesis{tag}_log_seed*_N2000000.json"))]; ql = out["sets"][tag]["mass_log__age_log"]; zl = []
        for k in ql["rows"]:
            for r in ql["rows"][k]:
                for c in CLASSES:
                    v = np.array([x["age_sensitivity"][k]["rows"][r][c] for x in runs]); s_ = v.std(ddof=1) / np.sqrt(len(v))
                    if s_ > 0: zl.append((v.mean() - ql["rows"][k][r][c]) / s_)
        zs[tag] = dict(n=len(z), mean=float(np.mean(z)), sd=float(np.std(z)), max_abs=float(np.max(np.abs(z))), K_only_n=len(zk), K_only_mean=float(np.mean(zk)), K_only_sd=float(np.std(zk)), K_only_max_abs=float(np.max(np.abs(zk))),
                       log_mass_n=len(zl), log_mass_seeds=len(runs), log_mass_mean=float(np.mean(zl)), log_mass_sd=float(np.std(zl)), log_mass_max_abs=float(np.max(np.abs(zl))))
        print(f"control (b) {tag:26s}: (Monte Carlo mean - integral) / se: n {len(z)}, mean {np.mean(z):+.2f}, sd {np.std(z):.2f}, largest {np.max(np.abs(z)):.1f} | velocity only: n {len(zk)}, mean {np.mean(zk):+.2f}, sd {np.std(zk):.2f}, largest {np.max(np.abs(zk)):.1f}"
              f" | log mass ({len(runs)} seeds): mean {np.mean(zl):+.2f}, sd {np.std(zl):.2f}, largest {np.max(np.abs(zl)):.1f}")
    out["controls"]["monte_carlo_against_integral"] = zs; out["controls"]["two_resolutions_max_abs_diff"] = worst_res
    print(f"control (c): two resolutions differ by at most {worst_res:.2e} (probability)")
    q = out["sets"]["_prior_corr"]
    for name in ("mass_lin__age_log", "mass_log__age_log"):
        b = [v["brown dwarf"] for v in q[name]["K_only"].values()]
        print(f"velocity only, brown dwarf, {name}: adopted {100 * q[name]['K_only'][KEY0]['brown dwarf']:.4f} %, range {100 * min(b):.4f}-{100 * max(b):.4f} %")
    for r in out["leave_one_isochrone_out"]["rows"]:
        print(f"leave out {r['age']:5.3f} Gyr ({len(r['masses'])} masses from {min(r['masses'])}, {r['n_brown_dwarf_masses']} below 0.075): log age {100 * r['log_age_mean']:+.2f} % ({100 * r['log_age_min']:+.2f} to {100 * r['log_age_max']:+.2f}; brown dwarfs {100 * (r['log_age_bd_mean'] or 0):+.2f}), linear age {100 * r['lin_age_mean']:+.2f} % (to {100 * r['lin_age_max']:+.2f}; brown dwarfs {100 * (r['lin_age_bd_mean'] or 0):+.2f})")
    json.dump(out, open(f"{PROJ}/results/dr4_night3_class_quad.json", "w"), indent=1)
    print(f"written results/dr4_night3_class_quad.json, {time.time() - t0:.0f} s")
