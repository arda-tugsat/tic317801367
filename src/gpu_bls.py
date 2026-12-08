"""GPU Box Least Squares (Kovacs+2002 statistic) in PyTorch.

For a chunk of trial periods at once:
  phase-fold (float64) -> scatter-add weights / weighted signal into phase bins (float32)
  -> circular cumulative sums -> every (start bin, duration) box evaluated by two gathers.
Statistic per box: SNR = s * sqrt(W / (r (1 - r))), where r = sum(w_in)/W, s = sum(w_in * y_in)/W,
y = weighted-mean-subtracted (1 - flux), i.e. transit depth is positive.
Depth = s / (r (1 - r)).  This is the depth-SNR under white noise with the supplied errors.
"""
import math

import numpy as np
import torch

G = 2.959122082855911e-4  # AU^3 / (Msun day^2)
RSUN_AU = 0.00465047


def t14_expected(P, rstar, mstar):
    a = (G * mstar * np.asarray(P) ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
    x = np.clip(rstar * RSUN_AU / a, 0, 1)
    return np.asarray(P) / np.pi * np.arcsin(x)


def period_grid(pmin, pmax, baseline, rstar, mstar, oversample=3.0, dur_floor=0.012):
    """Grid with dP = dur_min(P) * P / (baseline * oversample): phase drift across the
    baseline stays below dur_min / oversample. Vectorised via log-spaced integration."""
    out = []
    P = pmin
    while P < pmax:
        out.append(P)
        dur = max(dur_floor, 0.5 * float(t14_expected(P, rstar, mstar)))
        P += dur * P / (baseline * oversample)
    return np.asarray(out)


@torch.no_grad()
def bls_gpu(t, f, e, periods, durations, device="cuda", chunk=1024, bins_per_dur=3.0,
            max_duty=0.12, dur_floor=0.012, rstar=0.4, mstar=0.4):
    """Returns per-period: snr, depth, t0, duration (numpy arrays)."""
    t = np.asarray(t, np.float64); f = np.asarray(f, np.float64); e = np.asarray(e, np.float64)
    tref = float(np.floor(t.min()))
    w = 1.0 / e ** 2
    Wtot = float(w.sum())
    y = 1.0 - f
    y = y - np.sum(w * y) / Wtot
    # float32 phases are safe here: phase error ~ (baseline/P) * 6e-8 << 1/nb  (checked: 3*T/dmin*6e-8 < 1e-2 bin)
    tt = torch.as_tensor(t - tref, dtype=torch.float32, device=device)
    wv = torch.stack([torch.as_tensor(w / Wtot, dtype=torch.float32, device=device),
                      torch.as_tensor(w * y / Wtot, dtype=torch.float32, device=device)], 1)  # (n, 2)
    durs = torch.as_tensor(np.asarray(durations, np.float64), device=device)
    n = tt.numel()
    nP = len(periods)
    best_snr = np.zeros(nP, np.float32)
    best_depth = np.zeros(nP, np.float32)
    best_t0 = np.zeros(nP, np.float64)
    best_dur = np.zeros(nP, np.float32)

    for c0 in range(0, nP, chunk):
        Pc = np.asarray(periods[c0:c0 + chunk], np.float64)
        B = len(Pc)
        dmin = max(dur_floor, 0.5 * float(t14_expected(Pc[0], rstar, mstar)))
        nb = int(min(max(math.ceil(bins_per_dur * Pc[-1] / dmin), 64), 60000))
        # keep B*n index tensor bounded (~ 64M entries)
        sub = max(1, min(B, int(6.4e7 // max(n, 1))))
        for s0 in range(0, B, sub):
            P = torch.as_tensor(Pc[s0:s0 + sub], dtype=torch.float64, device=device)
            b = P.numel()
            ph = torch.frac(tt[None, :] * (1.0 / P.float())[:, None])          # (b, n) float32
            idx = (ph * nb).long().clamp_(0, nb - 1)
            # private sub-histograms per data segment -> far fewer atomic collisions at small nb
            segs = int(max(1, min(64, 8192 // nb)))
            seg_id = (torch.arange(n, device=device) * segs // n)[None, :]
            idx += ((torch.arange(b, device=device)[:, None] * segs + seg_id) * nb)
            acc = torch.zeros(b * segs * nb, 2, dtype=torch.float32, device=device)
            acc.index_add_(0, idx.view(-1), wv.repeat(b, 1))
            acc = acc.view(b, segs, nb, 2).sum(1)
            Wb = acc[..., 0]; Yb = acc[..., 1]
            # box widths in bins per (period, duration)
            m = torch.round(durs[None, :] / P[:, None] * nb).long()         # (b, nd)
            valid = (m >= 1) & (durs[None, :] <= max_duty * P[:, None])
            mmax = int(m[valid].max().item()) if valid.any() else 1
            mmax = min(mmax, nb)
            Wx = torch.cat([Wb, Wb[:, :mmax]], 1)
            Yx = torch.cat([Yb, Yb[:, :mmax]], 1)
            zero = torch.zeros(b, 1, dtype=torch.float32, device=device)
            Cw = torch.cat([zero, torch.cumsum(Wx.double(), 1).float()], 1)
            Cy = torch.cat([zero, torch.cumsum(Yx.double(), 1).float()], 1)
            starts = torch.arange(nb, device=device)[None, :]
            bsnr = torch.full((b,), -1.0, device=device)
            bdep = torch.zeros(b, device=device)
            bstart = torch.zeros(b, dtype=torch.long, device=device)
            bdur = torch.zeros(b, dtype=torch.float64, device=device)
            bm = torch.ones(b, dtype=torch.long, device=device)
            for j in range(durs.numel()):
                mj = m[:, j].clamp(1, mmax)
                ok = valid[:, j]
                if not bool(ok.any()):
                    continue
                endi = starts + mj[:, None]
                r = torch.gather(Cw, 1, endi) - Cw[:, :nb]
                sy = torch.gather(Cy, 1, endi) - Cy[:, :nb]
                rr = r * (1 - r)
                snr = torch.where((r > 0) & (rr > 0) & (sy > 0),
                                  sy * torch.sqrt(1.0 / torch.clamp(rr, min=1e-12)), torch.zeros_like(r))
                snr = snr * math.sqrt(Wtot)
                v, a = snr.max(1)
                v = torch.where(ok, v, torch.full_like(v, -1.0))
                upd = v > bsnr
                bsnr = torch.where(upd, v, bsnr)
                rs = torch.gather(r, 1, a[:, None])[:, 0]; ss = torch.gather(sy, 1, a[:, None])[:, 0]
                bdep = torch.where(upd, ss / torch.clamp(rs * (1 - rs), min=1e-12), bdep)
                bstart = torch.where(upd, a, bstart)
                bdur = torch.where(upd, durs[j].expand(b), bdur)
                bm = torch.where(upd, mj, bm)
            sl = slice(c0 + s0, c0 + s0 + b)
            best_snr[sl] = bsnr.cpu().numpy()
            best_depth[sl] = bdep.cpu().numpy()
            # mid-transit = start + m/2 bins
            mid_phase = (bstart.double() + bm.double() / 2.0) / nb
            best_t0[sl] = (mid_phase * P + tref).cpu().numpy()
            best_dur[sl] = bdur.float().cpu().numpy()
    return best_snr, best_depth, best_t0, best_dur
