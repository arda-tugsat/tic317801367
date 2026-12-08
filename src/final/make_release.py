"""Build the public release of the project: the GitHub repository and the Zenodo upload.

python -I -B src/final/make_release.py          (run paper/final/build_final.sh and paper/final/make_arxiv_upload.py first)

Reads src/final/release/release.json (version, GitHub user and repository, Zenodo DOI and arXiv ID once known) and writes
  publication/2-github/<repo>/          the repository: the project layout (so the scripts find their inputs), plus
                                        paper/arxiv-source/ (the arXiv upload), docs/ (the 3D model, served by GitHub Pages),
                                        README.md, LICENSE, LICENSE-DATA.md, CITATION.cff, .gitattributes, .gitignore and
                                        MANIFEST-SHA256.txt
  publication/1-zenodo/upload/          <repo>-v<version>.zip (the repository as one archive) and tic317801367.pdf
  publication/1-zenodo/zenodo-form.md   what to type into the Zenodo form
Copies, never moves. Leaves out renders, caches, third-party repositories, other authors' papers, the Gaia data-model
documentation and the internal review rounds (research/referee_reports). Replaces every Gmail address in a copied text file
by your.email@example.org, except in the copies of the paper, which keep the contact address printed under the author's
name (and may hold no other). Stops if any check fails.
"""
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

import pymupdf

ROOT = Path("C:/Users/tugsat/Documents/Claude/projects/exoplanet-hunt")
DR4 = Path("C:/Users/tugsat/AppData/Local/exo-hunt/dr4")
REL_DIR = ROOT / "src" / "final" / "release"
REL = json.loads((REL_DIR / "release.json").read_text(encoding="utf-8"))
USER, REPO, VER = REL["github_user"], REL["github_repo"], REL["version"]
GH_URL = f"https://github.com/{USER}/{REPO}"
PAGES_URL = f"https://{USER}.github.io/{REPO}/"
OUT = ROOT / "publication" / "2-github" / REPO
ZEN = ROOT / "publication" / "1-zenodo"
ARXIV = ROOT / "publication" / "3-arxiv" / "upload-contents"
APP = ROOT / "app"
PAPER_PDF = ROOT / "paper" / "tic317801367_final.pdf"

SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints", "pages", "repos", "datamodel", ".git", "dl", "referee_reports"}
GMAIL = re.compile(rb"[A-Za-z0-9._%+-]+@gmail\.com", re.I)
TEXT_EXT = {".py", ".tex", ".md", ".txt", ".json", ".jsonl", ".log", ".csv", ".ecsv", ".sh", ".html", ".xml", ".yml",
            ".yaml", ".ipynb", ".js", ".css", ".cff"}
# The paper prints a contact address under the author's name (his decision, 2026-12-06): its copies keep it, so that they
# match the arXiv version, and may hold no other Gmail address.
PAPER_COPIES = {"paper/final/src/f01_front.tex", "paper/tic317801367_final.tex", "paper/tic317801367_final.pdf",
                "paper/arxiv-source/ms.tex", "docs/tic317801367.pdf"}
PRINTED = {m.lower() for m in re.findall(rb"\\email\{([^}]*)\}", (ROOT / "paper/final/src/f01_front.tex").read_bytes())}

# The dated record of the detection criteria: the pre-registration, its two addenda, the hash lists of the frozen code and the
# OpenTimestamps proof. The other files of research/ (working logs, plans, briefs, summaries) are internal and stay out.
RESEARCH_KEEP = ["05_DR4_PREREGISTRATION.md", "05b_ADDENDUM1.md", "05c_ADDENDUM2_DR4_SCORECARD.md", "ADDENDUM1_SHA256.txt",
                 "ADDENDUM1_SHA256_first.txt", "ADDENDUM1_SHA256_second.txt", "ADDENDUM1_final.ots"]
# the figures printed in the paper (the figure script also writes PNG previews and one figure the paper does not use)
FIGS = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{figures_v5/([^}]+)\}", (ROOT / "paper/tic317801367_final.tex").read_text(encoding="utf-8"))
assert len(FIGS) == 7, FIGS

ITEMS = [  # (source, destination inside the repository)
    (ROOT / "src", "src"),
    (ROOT / "results", "results"),
    *[(ROOT / "research" / n, f"research/{n}") for n in RESEARCH_KEEP],
    (ROOT / "data", "data"),
    (ROOT / "catalogs" / "toi_snapshot_20261130_0125.csv", "catalogs/toi_snapshot_20261130_0125.csv"),
    (ROOT / "paper" / "final", "paper/final"),
    (ROOT / "paper" / "v5" / "bib.tex", "paper/v5/bib.tex"),                          # read by paper/final/assemble_final.py
    (ROOT / "paper" / "v5" / "numbers_listing.txt", "paper/v5/numbers_listing.txt"),  # read by paper/make_figs_v5.py
    *[(ROOT / "paper" / "figures_v5" / n, f"paper/figures_v5/{n}") for n in FIGS],
    (ROOT / "paper" / "scans" / "overhang_scan.py", "paper/scans/overhang_scan.py"),  # the last step of build_final.sh
    (ROOT / "paper" / "make_figs_v5.py", "paper/make_figs_v5.py"),
    (ROOT / "paper" / "make_figs_v4.py", "paper/make_figs_v4.py"),                    # run by make_figs_v5.py
    (ROOT / "paper" / "make_tables_v5.py", "paper/make_tables_v5.py"),
    (ROOT / "paper" / "make_tables_v4.py", "paper/make_tables_v4.py"),
    (ROOT / "paper" / "verify_crossref.py", "paper/verify_crossref.py"),
    (ROOT / "paper" / "tic317801367_final.tex", "paper/tic317801367_final.tex"),
    (PAPER_PDF, "paper/tic317801367_final.pdf"),
    (ARXIV, "paper/arxiv-source"),
    (DR4, "gaia-dr4-data"),
]
SKIP_REL = ("paper/final/logs/",                 # build logs, rewritten by every build
            "src/final/release/zenodo-form.template.md",   # the author's upload instructions (publication/1-zenodo/)
            "gaia-dr4-data/rehearsal_watch/", "gaia-dr4-data/rehearsal_cronshim/", "gaia-dr4-data/rehearsal_dr3/")  # rehearsals of the release watcher
APP_FILES = ["index.html", "README.md", "css/style.css", "js/data.js", "js/physics.js", "js/gl.js", "js/app.js"]

assert ARXIV.is_dir(), "run paper/final/make_arxiv_upload.py first"
OUT.mkdir(parents=True, exist_ok=True)
for child in OUT.iterdir():            # empty the folder in place (it may be open in a shell or file manager)
    if child.name == ".git":           # the local git repository of the GitHub remote stays; git sees the rebuild as changes
        continue
    shutil.rmtree(child) if child.is_dir() else child.unlink()
redacted, copied = [], 0


def tree():
    """every path of the release, without the .git folder"""
    return (p for p in OUT.rglob("*") if p.relative_to(OUT).parts[0] != ".git")


def rel(p):
    return p.relative_to(OUT).as_posix()


def put(dst, data, stat_src=None):
    """Write bytes to dst after the Gmail rule; returns nothing."""
    global copied
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = rel(dst)
    if r in PAPER_COPIES:
        extra = {m.lower() for m in GMAIL.findall(data)} - PRINTED
        assert not extra, f"{r} holds a Gmail address that the paper does not print"
    elif dst.suffix.lower() in TEXT_EXT and GMAIL.search(data):
        data = GMAIL.sub(b"your.email@example.org", data)
        redacted.append(r)
    dst.write_bytes(data)
    if stat_src is not None:
        shutil.copystat(stat_src, dst)
    copied += 1


for src, dest in ITEMS:
    assert src.exists(), src
    dst = OUT / dest
    if src.is_file():
        put(dst, src.read_bytes(), src)
        continue
    for p in src.rglob("*"):
        if p.is_dir() or any(part in SKIP_DIRS for part in p.relative_to(src).parts):
            continue
        if rel(dst / p.relative_to(src)).startswith(SKIP_REL):
            continue
        put(dst / p.relative_to(src), p.read_bytes(), p)

# Superseded copies: an earlier version of a script or result kept beside the current one under a suffixed name
# (a script night3_x_v2_<reason>.py beside night3_x.py, a result <name>_v1_<reason>.json beside <name>.json). Left out only when no
# kept file names it (code that reads it, a docstring that points to it, the dated record), so that every pointer still resolves.
SUPERSEDED = re.compile(r"^(?P<base>.+?)_(?:v\d+(?:_[A-Za-z0-9].*)?|run\d+_broken_\w+|smoke_\w+)$")
SELF = OUT / "src" / "final" / "make_release.py"
dropped = []
while True:
    text = {p: p.read_text(encoding="utf-8", errors="replace") for p in tree()
            if p.is_file() and p.suffix in (".py", ".sh", ".md", ".tex") and p != SELF}
    new = []
    for p in sorted(list((OUT / "src").rglob("*")) + list((OUT / "results").rglob("*"))):
        m = SUPERSEDED.match(p.stem) if p.is_file() else None
        if not m:
            continue
        if not (p.with_name(m.group("base") + p.suffix).exists() or p.suffix == ".json" and "smoke" in p.stem):
            continue                       # no current version beside it: not a superseded copy
        names = (p.name, p.stem) if p.suffix == ".py" else (p.name,)
        if any(re.search(re.escape(n_) + r"(?![A-Za-z0-9_])", t) for q, t in text.items() if q != p for n_ in names):
            continue
        new.append(p)
    if not new:
        break
    for p in new:
        dropped.append(rel(p))
        p.unlink()
for h in RESEARCH_KEEP:                    # nothing that a kept hash list names may be left out
    if h.endswith(".txt"):
        named = (OUT / "research" / h).read_text(encoding="utf-8")
        assert not [d for d in dropped if d in named], h

# the 3D model, with the paper next to it (its "Read the paper" link) and two images for the README
for f in APP_FILES:
    put(OUT / "docs" / f, (APP / f).read_bytes(), APP / f)
put(OUT / "docs" / "tic317801367.pdf", PAPER_PDF.read_bytes(), PAPER_PDF)
put(OUT / "docs" / "media" / "model.jpg", (REL_DIR / "media" / "model.jpg").read_bytes())
fig = pymupdf.open(ARXIV / "figures" / "fig_sectors.pdf")
pix = fig[0].get_pixmap(dpi=170, alpha=False)
put(OUT / "docs" / "media" / "figure1.png", pix.tobytes("png"))
(OUT / "docs" / ".nojekyll").write_bytes(b"")   # serve the files as they are

# root files
if REL["zenodo_doi"]:
    doi = REL["zenodo_doi"]
    doi_badge = f"[![DOI](https://zenodo.org/badge/DOI/{doi}.svg)](https://doi.org/{doi})"
else:
    doi_badge = ""
links = []
if REL["arxiv_id"]:
    links.append(f"[arXiv:{REL['arxiv_id']}](https://arxiv.org/abs/{REL['arxiv_id']})")
links.append("[PDF](paper/tic317801367_final.pdf)")
if REL["zenodo_doi"]:
    links.append(f"Data: [doi:{REL['zenodo_doi']}](https://doi.org/{REL['zenodo_doi']})")
readme = (REL_DIR / "README.template.md").read_text(encoding="utf-8")
readme = readme.replace("{PAPER_LINKS}", " · ".join(links)).replace("{DOI_BADGE}", doi_badge).replace("{PAGES_URL}", PAGES_URL)
readme = re.sub(r"\n{3,}", "\n\n", readme)
assert "{" not in re.sub(r"\$[^$]*\$", "", readme), "unfilled placeholder in README"
put(OUT / "README.md", readme.encode("utf-8"))
for name, dest in (("LICENSE", "LICENSE"), ("LICENSE-DATA.md", "LICENSE-DATA.md"), ("gitattributes", ".gitattributes"),
                   ("gitignore", ".gitignore")):
    put(OUT / dest, (REL_DIR / name).read_bytes())

author = ["  - family-names: \"Tuğsat\"", "    given-names: \"Arda\"", "    orcid: \"https://orcid.org/0009-0006-8631-2727\"",
          "    affiliation: \"Independent researcher, Istanbul, Türkiye\""]
cff = ["cff-version: 1.2.0", "message: \"If you use these data, this code or the model, please cite the paper.\"",
       "title: \"TIC 317801367: data, code, dated records and 3D model\"", "type: dataset", "authors:", *author,
       f"version: \"{VER}\"", f"date-released: \"{REL['date']}\"", "license:", "  - Apache-2.0", "  - CC-BY-4.0",
       f"repository-code: \"{GH_URL}\"", f"url: \"{PAGES_URL}\""]
if REL["zenodo_doi"]:
    cff += ["identifiers:", "  - type: doi", f"    value: \"{REL['zenodo_doi']}\"", "    description: \"Zenodo archive of this repository\""]
cff += ["keywords:", "  - TESS", "  - Gaia DR4", "  - triple star", "  - eclipsing binary", "  - low-mass star", "  - transit",
        "preferred-citation:", "  type: article",
        "  title: \"A Star Disguised as a Planet: Gaia DR4 Weighs the Jupiter-sized Transiting Companion of the Triple TIC 317801367\"",
        "  authors:", *["  " + a for a in author], "  year: 2026"]
if REL["arxiv_id"]:
    cff += ["  journal: \"arXiv e-prints\"", f"  url: \"https://arxiv.org/abs/{REL['arxiv_id']}\"",
            "  identifiers:", "    - type: other", f"      value: \"arXiv:{REL['arxiv_id']}\""]
put(OUT / "CITATION.cff", ("\n".join(cff) + "\n").encode("utf-8"))

# ---- checks
left = [rel(p) for p in tree() if p.is_file() and rel(p) not in PAPER_COPIES and GMAIL.search(p.read_bytes())]
assert not left, f"Gmail address still present in: {left}"
big = [(rel(p), p.stat().st_size) for p in tree() if p.is_file() and p.stat().st_size > 50e6]
assert not big, f"files over 50 MB (GitHub warns at 50 MB and refuses 100 MB): {big}"
frozen_hit = []
for h in (OUT / "research").glob("*SHA256*.txt"):
    txt = h.read_text(encoding="utf-8", errors="replace")
    frozen_hit += [f"{h.name}: {Path(r).name}" for r in redacted if Path(r).name in txt]

files = sorted(p for p in tree() if p.is_file())
lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.stat().st_size:>11d}  {rel(p)}" for p in files]
(OUT / "MANIFEST-SHA256.txt").write_text("sha256  bytes  path\n" + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
total = sum(p.stat().st_size for p in files)

# ---- Zenodo: the repository as one archive, and the paper
up = ZEN / "upload"
up.mkdir(parents=True, exist_ok=True)
for child in up.iterdir():
    child.unlink()
zip_name = f"{REPO}-v{VER}.zip"
zpath = up / zip_name
prefix = f"{REPO}-v{VER}/"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for p in sorted(tree()):
        if p.is_file():
            z.write(p, prefix + rel(p))
with zipfile.ZipFile(zpath) as z:
    bad = z.testzip()
    names = [n for n in z.namelist() if not n.endswith("/")]
    assert bad is None, f"corrupt member in the zip: {bad}"
    man = {ln.split()[2]: ln.split()[0] for ln in (OUT / "MANIFEST-SHA256.txt").read_text(encoding="utf-8").splitlines()[1:]}
    for n in names:                    # every archived file matches the manifest
        r = n[len(prefix):]
        if r != "MANIFEST-SHA256.txt":
            assert hashlib.sha256(z.read(n)).hexdigest() == man[r], r
assert len(names) == len(files) + 1
shutil.copy2(PAPER_PDF, up / "tic317801367.pdf")
form = (REL_DIR / "zenodo-form.template.md").read_text(encoding="utf-8")
form = (form.replace("{DATE}", REL["date"]).replace("{ZIP_NAME}", zip_name).replace("{ZIP_MB}", f"{zpath.stat().st_size / 1e6:.0f}")
        .replace("{PDF_MB}", f"{PAPER_PDF.stat().st_size / 1e6:.1f}").replace("{VERSION}", VER).replace("{GITHUB_URL}", GH_URL)
        .replace("{DOI_LINE}", f"already reserved: {REL['zenodo_doi']}. Leave it as it is; the paper and the files cite it."
                 if REL["zenodo_doi"] else "No, I need one → **Get a DOI now!**. Send the DOI to Claude before you upload or publish."))
assert not re.search(r"\{[A-Z_]+\}", form)
(ZEN / "zenodo-form.md").write_text(form, encoding="utf-8", newline="\n")

print(f"repository: {OUT}  ({len(files) + 1} files, {total / 1e6:.0f} MB)")
sizes = {}
for p in files:
    top = rel(p).split("/")[0]
    sizes[top] = sizes.get(top, 0) + p.stat().st_size
for k, v in sorted(sizes.items(), key=lambda kv: -kv[1]):
    print(f"  {k:28s} {v / 1e6:8.1f} MB")
print(f"largest file: {max((p.stat().st_size, rel(p)) for p in files)}")
print(f"superseded copies left out ({len(dropped)}):", dropped)
print("redacted (Gmail address replaced):", redacted)
print("paper copies that print the contact address:", sorted(r for r in PAPER_COPIES if GMAIL.search((OUT / r).read_bytes())))
print("frozen-hash lists naming a redacted file:", frozen_hit or "none")
print(f"zenodo: {zpath.name} {zpath.stat().st_size / 1e6:.0f} MB, {len(names)} files, verified against the manifest; tic317801367.pdf")
