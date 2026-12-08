"""Numbers of the final (condensed) paper: the v5 numbers, recomputed with one correction.

Runs paper/make_tables_v5.py unchanged except for two replacements made in memory:
  (1) the output goes to paper/final instead of paper/v5;
  (2) the alternatives (H1/H2/H3) are read from results/final_alternatives_qfix.json, the copy of
      results/dr4_night3_alternatives.json in which the density term of the H1/H0 likelihood includes the mass of the
      transiting body (src/final/density_q_fix.py, src/final/alternatives_qfix.py);
  (3) the date from which Table 7 lists the coming transits is the release date of the paper, 2026-12-08 (it only sets
      that table, \nToday and the first-page date).
Run through the path redirector:  python -I -B src/final/copyenv.py paper/final/make_numbers_final.py
Output: paper/final/numbers.tex, numbers_listing.txt, tab_ttimes.tex, tab_pred.tex, tab_injmap.tex
"""
PROJ = "C:/Users/tugsat/Documents/Claude/projects/exoplanet-hunt"
src = open(f"{PROJ}/paper/make_tables_v5.py", encoding="utf-8").read()
reps = [('TODAY5 = "2026-12-05"', 'TODAY5 = "2026-12-08"'),     # (3) Table 7 lists the transits after the release date
        ("'OUT = f\"{PROJ}/paper/v5\"'", "'OUT = f\"{PROJ}/paper/final\"'"),
        ('assert OUT.endswith("/paper/v5")', 'assert OUT.endswith("/paper/final")'),
        ("_cut = 'with open(f\"{OUT}/numbers.tex\"",
         "_src = _src.replace('R(\"dr4_night3_alternatives.json\")', 'R(\"final_alternatives_qfix.json\")', 1); "
         "assert 'final_alternatives_qfix.json' in _src\n_cut = 'with open(f\"{OUT}/numbers.tex\"")]
for a, b in reps:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
exec(compile(src, f"{PROJ}/paper/make_tables_v5.py", "exec"), globals())
