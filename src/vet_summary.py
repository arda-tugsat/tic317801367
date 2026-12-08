"""One-line-per-candidate summary of vet_<TIC>.json files.  python vet_summary.py <TIC> [...]"""
import json
import sys

PROJ = r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt"
for tic in sys.argv[1:]:
    try:
        d = json.load(open(f"{PROJ}/results/vet_{tic}.json"))
    except FileNotFoundError:
        print(tic, "no vet file"); continue
    t = d.get("tls", {})
    ps = d.get("per_sector", {})
    secs = " ".join(f"S{k}:{(v['depth_ppm'] or 0):.0f}/{(v['snr'] or 0):.1f}" for k, v in ps.items())
    pix = d.get("pixel", {})
    pixs = " ".join(f"S{k}:pk{v['diff_snr_peak']:.1f}@{v['peak_offset_pix']:.1f}px,tgt{(v['diff_snr_at_target'] or 0):.1f}" for k, v in pix.items())
    tr = d.get("triceratops", {})
    print(f"TIC {tic}: sectors {d.get('all_sectors')}  R*={d.get('star', {}).get('R')}")
    print(f"  TLS P={t.get('P'):.6f}±{t.get('P_err', 0):.6f} T0={t.get('T0'):.4f} depth={t.get('depth_ppm', 0):.0f}ppm dur={t.get('dur_h', 0):.2f}h "
          f"SNR={t.get('SNR', 0):.1f} Rp={t.get('Rp_earth', float('nan')):.2f}Re ntr={t.get('n_transits')}")
    print(f"  per-sector depth/SNR: {secs}")
    print(f"  odd/even {d['odd_even']['sigma']:.1f}sig  secondary {d['secondary']['depth_ppm']:.0f}ppm ({d['secondary']['snr']:.1f}sig)")
    print(f"  pixel: {pixs or d.get('pixel_err')}")
    print(f"  TRICERATOPS: FPP={tr.get('FPP')} NFPP={tr.get('NFPP')} top={tr.get('top_scenarios', [])[:3]} {d.get('triceratops_err', '')[:200]}")
