# Analysis code

The command lines of the discovery-stage runs (2026-11-30), as recorded at the time. Two Python environments were used:
Python 3.14 with PyTorch (CUDA) for the GPU search, and Python 3.12 with TRICERATOPS, batman and emcee for the steps marked `.venv312`.
Every script was run as `env -u PYTHONPATH <python> -I <script>`.

```bash
src/download3.py                                   # frontier sample, S97-S108 2-min LCs
src/search_gpu.py results/gpu_pass3.jsonl targets/frontier_targets.csv targets/lc_index_87_108.csv 10
src/triage.py results/gpu_pass3.jsonl results/p3_v2
src/focus.py 317801371 11.621764 4265.701844       # all-sector refit, old vs new sectors
src/pixel_test.py 317801371 11.624551 1475.80409 0.102 0.4518 317801367
src/two_aperture.py 317801371 317801367 317801371 11.624551 1475.80409 0.149
src/fit_fstar.py 317801367 11.624551 1475.80409 0.22 0.31 1.30 0.07 1.29        # .venv312
src/tric_apA.py 317801367 11.624551 1475.80409 0.149 3                           # .venv312
src/discovery_fig.py                                                              # .venv312
src/novelty.py / src/novelty_vizier.py <ra> <dec>
```

The search over 24,013 light curves of 7,398 stars (`results/gpu_pass3.jsonl`, the target lists in `targets/`) is not included:
the light curves are public at MAST. The Gaia DR4 analysis is in `dr4/`, the checks computed for the paper in `final/`; how the
paper and its numbers are built is described in `paper/final/README.md`. Scripts that hard-code the original project folder are
run through `final/copyenv.py`.
