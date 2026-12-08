"""Build the arXiv upload of the final paper and test it.

python -I paper/final/make_arxiv_upload.py
Reads paper/tic317801367_final.tex (written by assemble_final.py; run build_final.sh first) and writes, in
publication/3-arxiv/:
  upload-contents/ms.tex        the paper as one file: every \\input inlined, TeX comments removed (arXiv publishes the
                                source), \\today fixed to the build date, figure paths changed to figures/<name>, ASCII only
  upload-contents/figures/      the figures the paper includes, and nothing else
  upload-contents/aastex631.cls the class file the paper was built and checked with
  upload-contents/00README.json asks arXiv to compile ms.tex with xelatex, the engine of the checked build
  UPLOAD-THIS-FILE.zip          the same files at the root of a zip archive: the one file to upload
  A Star Disguised as a Planet.pdf  the zip, unpacked into an empty folder and compiled with tectonic (XeTeX); compare
                                arXiv's preview with it, and attach it to endorsement requests
  copy-into-arxiv-form.txt      title, author, abstract (plain text), comments, categories, licence
The text of the test build is compared with paper/tic317801367_final.pdf; the script stops on any difference.
"""
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import pymupdf

ROOT = Path("C:/Users/tugsat/Documents/Claude/projects/exoplanet-hunt")
PAPER = ROOT / "paper"
OUT = ROOT / "publication" / "3-arxiv"
REL = json.loads((ROOT / "src" / "final" / "release" / "release.json").read_text(encoding="utf-8"))
CONTENTS = OUT / "upload-contents"
PREVIEW = OUT / "A Star Disguised as a Planet.pdf"
TEC = "C:/Users/tugsat/AppData/Local/hermes/tools/tectonic-0.17.0/tectonic.exe"
CLS = Path("C:/Users/tugsat/AppData/Local/TectonicProject/Tectonic/cache/bundles/data/"
           "6ffe055852f8faf66c0acbe1a7fb27f87b869a90bad1204f3bf4d9683f597c7c/aastex631.cls")
ACCENTS = {"ğ": "\\u{g}", "š": "\\v{s}", "é": "\\'{e}", "á": "\\'{a}", "ó": "\\'{o}", "í": "\\'{i}", "ö": '\\"{o}',
           "ü": '\\"{u}', "ä": '\\"{a}', "ç": "\\c{c}", "ş": "\\c{s}", "Á": "\\'{A}", "É": "\\'{E}", "ñ": "\\~{n}",
           "è": "\\`{e}", "à": "\\`{a}", "–": "--", "—": "---", "’": "'", "‘": "`", "“": "``", "”": "''", "\u00a0": "~"}

src = (PAPER / "tic317801367_final.tex").read_text(encoding="utf-8")


# ---- 1. inline every \input (paths are relative to paper/, where the paper is compiled)
def inline(tex, depth=0):
    assert depth < 5

    def rep(m):
        name = m.group(1)
        p = PAPER / (name if name.endswith(".tex") else name + ".tex")
        return inline(p.read_text(encoding="utf-8").rstrip("\n"), depth + 1)

    return re.sub(r"\\input\{([^}]+)\}", rep, tex)


tex = inline(src)
assert "\\input" not in tex and "\\include{" not in tex

# ---- 2. remove comments: drop whole-line comments; on other lines keep the % (it can matter at a line end) and drop the rest
assert not re.search(r"\\(?:href|url)\{[^}]*%", tex), "a URL contains %: comment stripping would break it"
lines = []
for line in tex.split("\n"):
    m = re.search(r"(?<!\\)(?:\\\\)*%", line)
    if m is None:
        lines.append(line)
        continue
    cut = m.end()                       # position just after the comment's %
    if line[:cut - 1].strip() == "":
        continue                        # the whole line is a comment
    lines.append(line[:cut])
tex = "\n".join(lines)
tex = re.sub(r"\n{3,}", "\n\n", tex)

# ---- 3. a fixed date instead of \today in the "Draft version" header (arXiv advises against \today: its rebuilds change it)
#      (assemble_final.py already fixes it to the date of Table 7; check that it is there)
pin = re.search(r"\\documentclass(?:\[[^\]]*\])?\{aastex631\}\n\\renewcommand\{\\today\}\{([^}]+)\}\n", tex)
assert pin, "the paper does not fix \\today: rebuild with build_final.sh"
date_str = pin.group(1)

# ---- 4. figures: copy those the paper includes, point the paper at figures/<name>
if CONTENTS.exists():
    shutil.rmtree(CONTENTS)
(CONTENTS / "figures").mkdir(parents=True)
figs = []


def fig(m):
    path = m.group(2)
    srcp = PAPER / path
    assert srcp.exists(), path
    shutil.copy2(srcp, CONTENTS / "figures" / srcp.name)
    figs.append(srcp.name)
    return m.group(1) + "{figures/" + srcp.name + "}"


tex = re.sub(r"(\\includegraphics(?:\[[^\]]*\])?)\{([^}]+)\}", fig, tex)
assert len(figs) == len(set(figs))

# ---- 5. ASCII only (pdflatex-safe as well), accents as TeX commands
bad = sorted({ch for ch in tex if ord(ch) > 127 and ch not in ACCENTS})
assert not bad, f"characters without a TeX replacement: {bad}"
for ch, rep in ACCENTS.items():
    tex = tex.replace(ch, rep)
assert all(ord(ch) < 128 for ch in tex)

(CONTENTS / "ms.tex").write_text(tex, encoding="ascii", newline="\n")
shutil.copy2(CLS, CONTENTS / "aastex631.cls")
readme = {"spec_version": 1, "process": {"compiler": "xelatex"}, "sources": [{"filename": "ms.tex", "usage": "toplevel"}]}
(CONTENTS / "00README.json").write_text(json.dumps(readme, indent=2) + "\n", encoding="ascii", newline="\n")

# ---- 6. the zip: the files at its root
zpath = OUT / "UPLOAD-THIS-FILE.zip"
zpath.unlink(missing_ok=True)
members = ["ms.tex", "aastex631.cls", "00README.json"] + [f"figures/{f}" for f in sorted(figs)]
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for mbr in members:
        z.write(CONTENTS / mbr, mbr)

# ---- 7. test: unpack into an empty folder, compile, compare with the checked PDF
with tempfile.TemporaryDirectory() as td:
    with zipfile.ZipFile(zpath) as z:
        z.extractall(td)
        listed = sorted(z.namelist())
    r = subprocess.run([TEC, "--keep-logs", "ms.tex"], cwd=td, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    log = (Path(td) / "ms.log").read_text(encoding="utf-8", errors="replace")
    warn = [l_ for l_ in log.split("\n") if re.search(r"LaTeX Warning|Overfull|undefined", l_)]
    used_cls = re.findall(r"\(\./aastex631\.cls|aastex631\.cls", log)
    shutil.copy2(Path(td) / "ms.pdf", PREVIEW)


def words(pdf):
    d = pymupdf.open(pdf)
    return len(d), " ".join(" ".join(pg.get_text() for pg in d).split())


n_new, t_new = words(PREVIEW)
n_ref, t_ref = words(PAPER / "tic317801367_final.pdf")
same = t_new == t_ref
if not same:
    i = next(k for k in range(min(len(t_new), len(t_ref))) if t_new[k] != t_ref[k])
    print("FIRST DIFFERENCE:\n new:", t_new[max(0, i - 120):i + 120], "\n ref:", t_ref[max(0, i - 120):i + 120])

# ---- 8. the form fields (plain text, with TeX only inside $...$, which arXiv renders)
num = {}
for fn in ("numbers.tex", "numbers_new.tex"):
    num.update(dict(re.findall(r"\\newcommand\{\\(n[A-Za-z]+)\}\{(.*)\}\s*$", (PAPER / "final" / fn).read_text(encoding="utf-8"), flags=re.M)))


def plain(s):
    for _ in range(3):
        s = re.sub(r"\\(n[A-Za-z]+)(?![A-Za-z])(\\ )?", lambda m: num[m.group(1)] + (" " if m.group(2) else ""), s)
    s = s.replace("\\target", "TIC 317801367").replace("\\gaia\\ ", "Gaia ").replace("\\gaia", "Gaia")
    s = s.replace("\\tess\\ ", "TESS ").replace("\\tess", "TESS").replace("\\,\\kms", " km/s").replace("\\kms", "km/s")
    s = re.sub(r"(\d)\\,(\d)", r"\1\2", s)                 # thousands separators: 1\,130 -> 1130
    parts = s.split("$")
    for i in range(0, len(parts), 2):                       # text, outside math
        t = parts[i].replace("\\%", "%").replace("~", " ").replace("--", "-").replace("\\,", " ").replace("\\ ", " ")
        assert "\\" not in t, t
        parts[i] = t
    for i in range(1, len(parts), 2):                       # math
        parts[i] = parts[i].replace("\\msun", "M_\\odot").replace("\\rjup", "R_\\mathrm{J}").replace("\\,", "\\,")
    return " ".join("$".join(parts).split())


title = plain(re.search(r"\\title\{(.*?)\}\n", src).group(1))
abstract = plain(re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", src, flags=re.S).group(1))
n_fig = len(re.findall(r"\\begin\{figure\*?\}", src))
n_tab = len(re.findall(r"\\begin\{deluxetable\*?\}", src))
assert len(abstract) <= 1920
comments = f"{n_new} pages, {n_fig} figures, {n_tab} tables"
if REL["zenodo_doi"]:
    comments += f". Data and code: https://doi.org/{REL['zenodo_doi']}"
comments += f". Interactive 3D model: https://{REL['github_user']}.github.io/{REL['github_repo']}/"
form = f"""Fields of the arXiv submission form (copy each value exactly; nothing else is needed)

License:            Creative Commons Attribution 4.0 (CC BY 4.0)   [AAS journals accept CC BY or the arXiv licence]
Primary category:   astro-ph.SR  (Solar and Stellar Astrophysics)
Cross-list:         astro-ph.EP  (Earth and Planetary Astrophysics)
Upload:             UPLOAD-THIS-FILE.zip   (processor, if arXiv asks: xelatex)

Title:
{title}

Authors:
Arda Tuğsat

Abstract ({len(abstract)} characters; arXiv allows 1920):
{abstract}

Comments:
{comments}

Report number:      (leave empty)
Journal reference:  (leave empty)
DOI:                (leave empty)
MSC class / ACM class: (leave empty)
"""
(OUT / "copy-into-arxiv-form.txt").write_text(form, encoding="utf-8", newline="\n")

print(f"upload files: {listed}")
print(f"zip {zpath.stat().st_size / 1e6:.2f} MB; figures {len(figs)}; ms.tex {len(tex)} characters; date in header: {date_str}")
print(f"test build: {n_new} pages (checked paper: {n_ref}); LaTeX warnings: {len(warn)}; class from the upload: {bool(used_cls)}")
print(f"text identical to the checked paper: {same}")
print(f"abstract {len(abstract)} characters")
# the checked build has the same LaTeX warnings (a float waiting while \headroom breaks a column; every float is placed, which
# the page-by-page check of the checked build confirmed): require the same set of messages, line numbers aside
strip_ln = lambda ws: sorted(re.sub(r"on input line \d+", "", w_).strip() for w_ in ws)
ref_log = (PAPER / "tic317801367_final.log").read_text(encoding="utf-8", errors="replace").split("\n")
ref_warn = [l_ for l_ in ref_log if re.search(r"LaTeX Warning|Overfull|undefined", l_)]
print(f"warnings equal to those of the checked build: {strip_ln(warn) == strip_ln(ref_warn)} ({len(ref_warn)} there)")
assert same and n_new == n_ref and strip_ln(warn) == strip_ln(ref_warn)
assert not [w_ for w_ in warn if re.search(r"Overfull|undefined", w_)]
