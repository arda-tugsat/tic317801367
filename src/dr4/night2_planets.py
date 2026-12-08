"""EXPLORATORY (2026-12-04; NOT pre-registered): where could a PLANET survive in the TIC 317801367 triple?

Direct integration (REBOUND, IAS15, three massive bodies + massless test particles on initially circular orbits):
  zone A  around the inner pair (F star + b), coplanar with the inner orbit:      a = 0.18 ... 1.30 au
  zone B  around the outer M dwarf, coplanar with the outer orbit:                a = 0.06 ... 0.60 au
  zone C  around all three stars, coplanar with the outer orbit:                  a = 2.6  ... 12  au
The inner orbit is tilted against the outer one as in the prograde solution of night2_cycle.py (i_mut ~ 17 deg).
A test particle counts as lost when its osculating semi-major axis (about its own centre) has changed by more than 25 %
or its eccentricity exceeds 0.5; lost particles are removed. Survival for the whole run is NOT proof of stability over
gigayears - the run covers T_END years (~ T_END/2.16 outer orbits); the boundaries are compared with the empirical
limits of Holman & Wiegert (1999) as an outside check.
Output: results/dr4_night2_planets.json, figures/dr4/night2_planets.png
"""
import json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night2_precession as N

PROJ = N.PROJ
YEAR = 365.25
T_END = float(sys.argv[1]) if len(sys.argv) > 1 else 20000.0
STEP = 10.0
L_STAR = 3.0                      # Lsun (night2_system.py, 741 pc)


def hw99_p(mu, e):
    """Holman & Wiegert 1999, eq. 3: smallest stable circumbinary orbit / binary separation (mu = m2/(m1+m2))"""
    return 1.60 + 5.10 * e - 2.22 * e ** 2 + 4.12 * mu - 4.27 * e * mu - 5.09 * mu ** 2 + 4.61 * e ** 2 * mu ** 2


def hw99_s(mu, e):
    """Holman & Wiegert 1999, eq. 1: largest stable orbit around one star / binary separation (mu = perturber/(total))"""
    return 0.464 - 0.380 * mu - 0.631 * e + 0.586 * mu * e + 0.150 * e ** 2 - 0.198 * mu * e ** 2


def elements(r, v, mu):
    """osculating a, e for arrays of relative position/velocity (au, au/yr), mu = G M"""
    rn = np.linalg.norm(r, axis=1); v2 = np.sum(v * v, axis=1)
    a = 1.0 / (2.0 / rn - v2 / mu)
    h = np.cross(r, v); ev = np.cross(v, h) / mu - r / rn[:, None]
    return a, np.linalg.norm(ev, axis=1), h / np.linalg.norm(h, axis=1, keepdims=True)


def main():
    import rebound
    el = N.system_elements()
    rng = np.random.default_rng(12)
    i_in, dOm = 87.65, 9.8
    sim = rebound.Simulation(); sim.G = 4 * np.pi ** 2
    sim.integrator = "ias15"
    sim.add(m=el["m1"], name="F")
    sim.add(m=el["m2"], P=N.P_B / YEAR, e=0.0, inc=np.radians(i_in), Omega=np.radians(dOm), omega=0.0, M=0.3, name="b")
    sim.add(m=el["m3"], P=el["P_out"] / YEAR, e=el["e_out"], inc=np.radians(el["i_out"]), Omega=0.0, omega=np.radians(el["w_out"]), M=el["M0"], name="C")
    sim.N_active = 3
    p = sim.particles
    a_in = p[1].orbit(primary=p[0]).a
    com_in = rebound.Particle(m=p[0].m + p[1].m,
                                                    x=(p[0].m * p[0].x + p[1].m * p[1].x) / (p[0].m + p[1].m), y=(p[0].m * p[0].y + p[1].m * p[1].y) / (p[0].m + p[1].m), z=(p[0].m * p[0].z + p[1].m * p[1].z) / (p[0].m + p[1].m),
                                                    vx=(p[0].m * p[0].vx + p[1].m * p[1].vx) / (p[0].m + p[1].m), vy=(p[0].m * p[0].vy + p[1].m * p[1].vy) / (p[0].m + p[1].m), vz=(p[0].m * p[0].vz + p[1].m * p[1].vz) / (p[0].m + p[1].m))
    o3 = p[2].orbit(primary=com_in); a_out = o3.a
    mt = p[0].m + p[1].m + p[2].m
    com_all = rebound.Particle(m=mt, x=(com_in.m * com_in.x + p[2].m * p[2].x) / mt, y=(com_in.m * com_in.y + p[2].m * p[2].y) / mt, z=(com_in.m * com_in.z + p[2].m * p[2].z) / mt,
                               vx=(com_in.m * com_in.vx + p[2].m * p[2].vx) / mt, vy=(com_in.m * com_in.vy + p[2].m * p[2].vy) / mt, vz=(com_in.m * com_in.vz + p[2].m * p[2].vz) / mt)
    zones = {"A": (np.arange(0.18, 1.301, 0.02), com_in, dict(inc=np.radians(i_in), Omega=np.radians(dOm))),
             "B": (np.arange(0.06, 0.601, 0.02), p[2], dict(inc=np.radians(el["i_out"]), Omega=0.0)),
             "C": (np.arange(2.6, 12.01, 0.2), com_all, dict(inc=np.radians(el["i_out"]), Omega=0.0))}
    tp = []
    for z, (grid, prim, plane) in zones.items():
        for k, a in enumerate(grid):
            h = f"{z}{k}"
            sim.add(m=0.0, a=float(a), e=0.0, M=float(rng.uniform(0, 2 * np.pi)), omega=0.0, primary=prim, name=h, **plane)
            tp.append(dict(zone=z, hash=h, a0=float(a), t_lost=None, e_max=0.0, a_min=float(a), a_max=float(a), why=None))
    sim.move_to_com()
    # No collision search (it doubled the run time in a 300-yr test and changed no outcome): a particle on its way into a
    # star is caught by the eccentricity criterion at the next 10-yr check.
    alive = {d["hash"]: d for d in tp}
    t0 = time.time(); t = 0.0
    print(f"a_in {a_in:.4f} au, a_out {a_out:.4f} au, e_out {o3.e:.3f}; {len(tp)} test particles; T_END {T_END:.0f} yr", flush=True)
    while t < T_END - 1e-9:
        t = min(t + STEP, T_END)
        sim.integrate(t)
        P_ = sim.particles
        F, B, C = P_["F"], P_["b"], P_["C"]
        m_in = F.m + B.m
        ci = np.array([(F.m * F.x + B.m * B.x) / m_in, (F.m * F.y + B.m * B.y) / m_in, (F.m * F.z + B.m * B.z) / m_in])
        vi = np.array([(F.m * F.vx + B.m * B.vx) / m_in, (F.m * F.vy + B.m * B.vy) / m_in, (F.m * F.vz + B.m * B.vz) / m_in])
        c3 = np.array([C.x, C.y, C.z]); v3 = np.array([C.vx, C.vy, C.vz])
        ca = (m_in * ci + C.m * c3) / mt; va = (m_in * vi + C.m * v3) / mt
        ref = {"A": (ci, vi, sim.G * m_in), "B": (c3, v3, sim.G * C.m), "C": (ca, va, sim.G * mt)}
        lost = []
        for h, d in alive.items():
            try:
                q = P_[h]
            except Exception:
                d["t_lost"] = t; d["why"] = "hit a star"; lost.append(h); continue
            c, v, mu = ref[d["zone"]]
            a, e, _ = elements(np.array([[q.x, q.y, q.z]]) - c, np.array([[q.vx, q.vy, q.vz]]) - v, mu)
            a, e = float(a[0]), float(e[0])
            bad = (not np.isfinite(a)) or a <= 0 or abs(a / d["a0"] - 1) > 0.25 or e > 0.5
            if not bad:
                d["e_max"] = max(d["e_max"], e); d["a_min"] = min(d["a_min"], a); d["a_max"] = max(d["a_max"], a)
            else:
                d["t_lost"] = t; d["why"] = "a" if (not np.isfinite(a) or a <= 0 or abs(a / d["a0"] - 1) > 0.25) else "e"; lost.append(h)
        for h in lost:
            if alive[h]["why"] != "hit a star":
                sim.remove(h)
            del alive[h]
        if int(round(t / STEP)) % 200 == 0 or t >= T_END:
            print(f"  t = {t:8.0f} yr: alive A {sum(d['zone'] == 'A' for d in alive.values())}, B {sum(d['zone'] == 'B' for d in alive.values())}, "
                  f"C {sum(d['zone'] == 'C' for d in alive.values())}  [{time.time() - t0:.0f}s, dt {sim.dt:.2e}]", flush=True)

    mu_in = el["m2"] / (el["m1"] + el["m2"]); mu_out = el["m3"] / mt
    hw = dict(P_inner_pair_au=float(hw99_p(mu_in, 0.0) * a_in), S_inner_pair_au=float(hw99_s(mu_out, o3.e) * a_out),
              S_tertiary_au=float(hw99_s(1 - mu_out, o3.e) * a_out), P_triple_au=float(hw99_p(mu_out, o3.e) * a_out))
    out = dict(T_END_yr=T_END, n_outer_orbits=T_END / (el["P_out"] / YEAR), a_in_au=float(a_in), a_out_au=float(a_out), e_out=float(o3.e), i_mut_deg=17.0,
               holman_wiegert_1999=hw, particles=tp, L_star=L_STAR)
    summ = {}
    for z in "ABC":
        S = sorted([d for d in tp if d["zone"] == z], key=lambda d: d["a0"])
        ok = np.array([d["t_lost"] is None for d in S]); a0 = np.array([d["a0"] for d in S])
        # widest contiguous run of survivors
        best = (0, None, None); i = 0
        while i < len(S):
            if ok[i]:
                j = i
                while j + 1 < len(S) and ok[j + 1]:
                    j += 1
                if j - i + 1 > best[0]:
                    best = (j - i + 1, float(a0[i]), float(a0[j]))
                i = j + 1
            else:
                i += 1
        summ[z] = dict(n=len(S), n_survive=int(ok.sum()), survivors_a=[float(x) for x in a0[ok]], widest_stable_run=best[1:], lost_a=[float(x) for x in a0[~ok]],
                       median_t_lost=float(np.median([d["t_lost"] for d in S if d["t_lost"] is not None])) if (~ok).any() else None,
                       e_max_survivors=[float(d["e_max"]) for d in S if d["t_lost"] is None])
    out["summary"] = summ
    teq = lambda a: 278.5 * L_STAR ** 0.25 / np.sqrt(a)
    out["T_eq_K"] = {f"{a:.2f}": float(teq(a)) for a in (0.3, 0.5, 0.8, 1.0, 2.0, 6.0, 8.0, 12.0)}
    json.dump(out, open(f"{PROJ}/results/dr4_night2_planets.json", "w"), indent=1, default=float)
    print("Holman-Wiegert 1999:", json.dumps(hw))
    for z, lab in (("A", "around the inner pair"), ("B", "around the outer M dwarf"), ("C", "around all three")):
        s = summ[z]
        print(f"zone {z} ({lab}): {s['n_survive']}/{s['n']} survive {T_END:.0f} yr; widest unbroken stable range {s['widest_stable_run']}; survivors {np.round(s['survivors_a'], 2).tolist()}; "
              f"max e of survivors {max(s['e_max_survivors']) if s['e_max_survivors'] else float('nan'):.3f}")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for k, (z, lab, hwv) in enumerate((("A", "around the inner pair (F star + b)", (hw["P_inner_pair_au"], hw["S_inner_pair_au"])), ("B", "around the outer M dwarf", (None, hw["S_tertiary_au"])),
                                       ("C", "around all three stars", (hw["P_triple_au"], None)))):
        S = [d for d in tp if d["zone"] == z]
        a0 = np.array([d["a0"] for d in S]); tl = np.array([d["t_lost"] if d["t_lost"] is not None else T_END for d in S]); ok = np.array([d["t_lost"] is None for d in S])
        ax[k].semilogy(a0[~ok], tl[~ok], "rx", label="lost"); ax[k].semilogy(a0[ok], tl[ok], "g^", label=f"still there after {T_END:.0f} yr")
        for v in hwv:
            if v is not None:
                ax[k].axvline(v, color="b", ls="--", lw=0.8)
        ax[k].set_xlabel("initial orbital radius (au)"); ax[k].set_ylabel("time until lost (yr)"); ax[k].set_title(f"Test planets {lab}", fontsize=10); ax[k].legend(fontsize=7)
        ax[k].set_ylim(10, T_END * 2)
    fig.tight_layout(); fig.savefig(f"{PROJ}/figures/dr4/night2_planets.png", dpi=140); plt.close(fig)
    print("written")


if __name__ == "__main__":
    main()
