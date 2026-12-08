"""Single-event scan: every individual transit-like dip in all SPOC 2-min sectors of a star.

python single_events.py <TIC> [min_snr=6]
Pipeline preprocessing (rotation filter, biweight 0.5 d, flare clip), then a sliding box of 1-6 h on 10-min bins;
reports local maxima of box SNR (red-noise aware: SNR uses the scatter of 30-min-binned flux).
"""
import sys
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import lightkurve as lk

sys.path.insert(0, r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/src")
import search  # noqa: E402

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
CACHE = r"C:/Users/tugsat/AppData/Local/exo-hunt/lk_cache"
tic = int(sys.argv[1]); thr = float(sys.argv[2]) if len(sys.argv) > 2 else 6.0
sr = lk.search_lightcurve(f"TIC {tic}", mission="TESS", author="SPOC", exptime=120)
files = [lc.meta["FILENAME"] for lc in sr.download_all(download_dir=CACHE)]
t, f, e, s = search.load_star(files)
f, rot = search.remove_rotation(t, f)
t, f, e, s, mad = search.detrend(t, f, e, s)
tb, fb, eb, sb = search.bin_lc(t, f, e, s, minutes=10)
# red-noise-aware scatter: std of 30-min means
k = np.floor((tb - tb[0]) / (30 / 1440)).astype(int)
cnt = np.bincount(k); m30 = np.bincount(k, fb)[cnt > 2] / cnt[cnt > 2]
sig30 = 1.4826 * np.median(np.abs(m30 - np.median(m30)))
events = []
for dur_h in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
    w = dur_h / 24
    for i in range(len(tb)):
        m = np.abs(tb - tb[i]) < 0.5 * w
        if m.sum() < 0.6 * dur_h * 6:
            continue
        o = (np.abs(tb - tb[i]) > 0.75 * w) & (np.abs(tb - tb[i]) < 0.75 * w + 0.3)
        if o.sum() < 10:
            continue
        d = np.median(fb[o]) - np.mean(fb[m])
        snr = d / (sig30 * np.sqrt(30 / 60 / dur_h))
        events.append((snr, tb[i], dur_h, d))
events.sort(reverse=True)
picked = []
for snr, tc, dh, d in events:
    if snr < thr:
        break
    if all(abs(tc - p[1]) > 0.3 for p in picked):
        picked.append((snr, tc, dh, d))
picked.sort(key=lambda x: x[1])
print(f"TIC {tic} sectors {sorted(set(int(x) for x in sb))}  sigma30={sig30*1e6:.0f} ppm  rot={rot[:2]}")
for snr, tc, dh, d in picked:
    sec = int(sb[np.argmin(np.abs(tb - tc))])
    print(f"  t={tc:10.4f}  S{sec:<4d} dur~{dh:.1f}h  depth={d*1e6:6.0f} ppm  SNR={snr:5.1f}")
fig, axs = plt.subplots(1, min(len(picked), 8), figsize=(3 * min(len(picked), 8), 3), squeeze=False)
for a, (snr, tc, dh, d) in zip(axs[0], picked[:8]):
    m = np.abs(tb - tc) < 0.5
    a.plot((tb[m] - tc) * 24, fb[m], ".k", ms=3); a.set_title(f"{tc:.2f} {d*1e6:.0f}ppm {snr:.0f}sig", fontsize=8)
fig.tight_layout(); fig.savefig(f"{PROJ}/figures/single_{tic}.png", dpi=90)
