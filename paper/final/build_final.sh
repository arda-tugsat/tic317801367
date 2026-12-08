#!/usr/bin/env bash
# Build chain of the final paper: numbers -> new numbers -> assemble (with its checks) -> tectonic -> render every page and scan.
# Stops at the first failure, so that no later step describes an older PDF.   Usage: bash paper/final/build_final.sh [--draft]
cd "C:/Users/tugsat/Documents/Claude/projects/exoplanet-hunt" || exit 1
PY="env -u PYTHONPATH /c/Users/tugsat/AppData/Local/exo-hunt/.venv312/Scripts/python.exe -I -B -W ignore"
L="paper/final/logs"; mkdir -p "$L"
$PY src/final/copyenv.py paper/final/make_numbers_final.py > "$L/numbers.txt" 2>&1; R=$?; echo "NUM $R"; if [ $R -ne 0 ]; then tail -n 5 "$L/numbers.txt"; echo "BUILD STOPPED"; exit 1; fi
$PY paper/final/make_numbers_new.py "$@" > "$L/numbers_new.txt" 2>&1; R=$?; echo "NEW $R"; tail -n 1 "$L/numbers_new.txt"; if [ $R -ne 0 ]; then tail -n 5 "$L/numbers_new.txt"; echo "BUILD STOPPED"; exit 1; fi
$PY paper/final/assemble_final.py > "$L/asm.txt" 2>&1; R=$?; echo "ASM $R"; cut -c1-300 "$L/asm.txt" | head -n 40; if [ $R -ne 0 ]; then echo "BUILD STOPPED"; exit 1; fi
cd paper || exit 1
/c/Users/tugsat/AppData/Local/hermes/tools/tectonic-0.17.0/tectonic.exe --keep-logs tic317801367_final.tex > "final/logs/tectonic.txt" 2>&1; R=$?; echo "TEC $R"; if [ $R -ne 0 ]; then grep -iE "^error" final/logs/tectonic.txt | cut -c1-300 | head -n 8; echo "BUILD STOPPED"; exit 1; fi
N=$(grep -ciE "Citation .* undefined|Reference .* undefined|There were undefined|multiply defined|Overfull" tic317801367_final.log)
echo "LOG WARNINGS: $N"
grep -iE "Citation .* undefined|Reference .* undefined|multiply defined|Overfull" tic317801367_final.log | cut -c1-200 | head -12
echo "UNDERFULL PARAGRAPH LINES (badness > 1000): $(grep -E "Underfull .hbox .badness [0-9]+. in paragraph" tic317801367_final.log | sed -E 's/.*badness ([0-9]+).*/\1/' | awk '$1 > 1000' | wc -l)"
cd .. && $PY /c/Users/tugsat/AppData/Local/hermes/skills/research/scientific-paper-writing/scripts/check_render.py paper/tic317801367_final.pdf paper/final/pages 2>&1 | tail -n 25 | cut -c1-260
$PY src/final/copyenv.py paper/scans/overhang_scan.py paper/tic317801367_final.pdf 2>&1 | tail -n 1 | sed 's/^/OVERHANG SCAN: /'
