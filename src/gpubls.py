"""GPU Box Least Squares (Kovacs+2002 statistic) in PyTorch — vectorised over durations.

For a chunk of trial periods at once:
  phase-fold -> scatter-add weights / weighted signal into phase bins
  -> circular cumulative sums -> every (start bin, duration) box evaluated by vectorised gathers.
Statistic per box: SNR = s * sqrt(W / (r (1 - r))), r = sum(w_in)/W, s = sum(w_in * y_in)/W,
y = weighted-mean-subtracted (1 - flux) so a transit is positive. Depth = s / (r (1 - r)).
This is the depth SNR under white noise with the supplied (inflated) errors.
"""
import math

import numpy as np
import torch

G = 2.959122082855911e-4  # AU^3 / (Msun day^2)
RSUN_AU = 0.00465047


def t14_expected(P, rstar, mstar):
    a = (G * mstar * np.asarray(P, float) ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
    x = np.clip(rstar * RSUN_AU / a, 0, 1)
    return np.asarray(P, float) / np.pi * np.arcsin(x)


def period_grid(pmin, pmax, baseline, rstar, mstar, oversample=3.0, dur_floor=0.012):
    """dP = dur_min(P) * P / (baseline * oversample): phase drift across the baseline
    stays below dur_min / oversample."""
    # vectorised: n(P) = integral dP / dP_step(P); sample P at integer n
    Pf = np.geomspace(pmin, pmax, 400000)
    dur = np.maximum(dur_floor, 0.5 * t14_expected(Pf, rstar, mstar))
    step = dur * Pf / (baseline * oversample)
    dn = np.diff(Pf) * 0.5 * (1 / step[1:] + 1 / step[:-1])
    N = np.concatenate([[0.0], np.cumsum(dn)])
    return np.interp(np.arange(0, N[-1]), N, Pf)


@torch.no_grad()
def bls_gpu(t, f, e, periods, durations, device="cuda", bins_per_dur=3.0, max_duty=0.12,
            dur_floor=0.012, rstar=0.4, mstar=0.4, mem_elems=1.2e8):
    """Returns per-period arrays: snr, depth, t0, duration."""
    t = np.asarray(t, np.float64); f = np.asarray(f, np.float64); e = np.asarray(e, np.float64)
    periods = np.asarray(periods, np.float64)
    tref = float(np.floor(t.min()))
    w = 1.0 / e ** 2
    Wtot = float(w.sum())
    y = 1.0 - f
    y = y - np.sum(w * y) / Wtot
    # float32 phases are safe: phase error ~ (baseline/P)*6e-8, << 1/nb for baselines < ~1000 d
    tt = torch.as_tensor(t - tref, dtype=torch.float32, device=device)
    wv = torch.stack([torch.as_tensor(w / Wtot, dtype=torch.float32, device=device),
                      torch.as_tensor(w * y / Wtot, dtype=torch.float32, device=device)], 1)
    durs = torch.as_tensor(np.asarray(durations, np.float64), dtype=torch.float32, device=device)
    nd = durs.numel()
    n = tt.numel()
    nP = len(periods)
    sqW = math.sqrt(Wtot)
    out_snr, out_dep, out_t0, out_dur = [], [], [], []

    c0 = 0
    while c0 < nP:
        dmin = max(dur_floor, 0.5 * float(t14_expected(periods[c0], rstar, mstar)))
        b_guess = int(min(16384, mem_elems // max(n, 1)))
        c1 = min(nP, c0 + max(1, b_guess))
        nb = int(min(max(math.ceil(bins_per_dur * periods[c1 - 1] / dmin), 32), 60000))
        while c1 - c0 > 1 and (c1 - c0) * nd * nb > mem_elems:
            c1 = c0 + max(1, (c1 - c0) // 2)
            nb = int(min(max(math.ceil(bins_per_dur * periods[c1 - 1] / dmin), 32), 60000))
        P64 = torch.as_tensor(periods[c0:c1], dtype=torch.float64, device=device)
        P = P64.float()
        b = P.numel()
        ph = torch.frac(tt[None, :] * (1.0 / P)[:, None])
        idx = (ph * nb).long().clamp_(0, nb - 1)
        idx += (torch.arange(b, device=device) * nb)[:, None]
        acc = torch.zeros(b * nb, 2, dtype=torch.float32, device=device)
        acc.index_add_(0, idx.view(-1), wv.repeat(b, 1))
        del idx, ph
        acc = acc.view(b, nb, 2)
        m = torch.round(durs[None, :] / P[:, None] * nb).long()                 # (b, nd)
        valid = (m >= 1) & (durs[None, :] <= max_duty * P[:, None])
        mmax = int(min(max(int(m.max().item()), 1), nb))
        m = m.clamp(1, mmax)
        ext = torch.cat([acc, acc[:, :mmax]], 1)                                # (b, nb+mmax, 2)
        C = torch.cat([torch.zeros(b, 1, 2, device=device),
                       torch.cumsum(ext.double(), 1).float()], 1)               # (b, nb+mmax+1, 2)
        Cw = C[..., 0].contiguous(); Cy = C[..., 1].contiguous()
        starts = torch.arange(nb, device=device)
        endi = (starts[None, None, :] + m[:, :, None]).view(b, -1)              # (b, nd*nb)
        r = torch.gather(Cw, 1, endi).view(b, nd, nb) - Cw[:, None, :nb]
        sy = torch.gather(Cy, 1, endi).view(b, nd, nb) - Cy[:, None, :nb]
        del endi, C, ext, acc
        rr = r * (1 - r)
        snr = torch.where((rr > 1e-12) & (sy > 0), sy * torch.rsqrt(rr.clamp_min(1e-12)),
                          torch.zeros_like(r)) * sqW
        snr = torch.where(valid[:, :, None], snr, torch.full_like(snr, -1.0))
        v, a = snr.view(b, -1).max(1)
        jd = a // nb; st = a % nb
        rs = r.view(b, -1).gather(1, a[:, None])[:, 0]
        ss = sy.view(b, -1).gather(1, a[:, None])[:, 0]
        mj = m.gather(1, jd[:, None])[:, 0]
        mid = (st.double() + mj.double() / 2.0) / nb
        out_snr.append(v)
        out_dep.append(ss / (rs * (1 - rs)).clamp_min(1e-12))
        out_t0.append(mid * P64 + tref)
        out_dur.append(durs[jd])
        del r, sy, rr, snr
        c0 = c1
    snr = torch.cat(out_snr).cpu().numpy()
    dep = torch.cat(out_dep).cpu().numpy()
    t0 = torch.cat(out_t0).cpu().numpy()
    dur = torch.cat(out_dur).cpu().numpy()
    return snr, dep, t0, dur
