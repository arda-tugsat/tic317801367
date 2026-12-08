"""Assemble paper/tic317801367_final.tex from the fragments in paper/final/src and check it.

Same checks as paper/assemble_v5.py (the build stops on a failure): every \\ref has a label; every number macro is defined in
final/numbers.tex or final/numbers_new.tex; every cited key is in the bibliography; the abstract has at most 250 words; no word
that tells the history of the work instead of the result, none of the filler words, no question mark, no first person plural.
The bibliography is that of v5 (paper/v5/bib.tex, every entry resolved on Crossref or arXiv), restricted to the keys cited here,
plus kipping2013 (resolved on Crossref on 2026-12-05: MNRAS 435, 2152, doi:10.1093/mnras/stt1435) and vanderspek2018 (the TESS
Instrument Handbook v0.1, no DOI; authors from its title page at archive.stsci.edu/missions/tess/doc/, read on 2026-12-05),
schmidt2023 (resolved on Crossref on 2026-12-06: AJ 166, 225, doi:10.3847/1538-3881/ad0135) and tarrants2023 (arXiv:2310.12380,
authors from the arXiv API on 2026-12-06; no journal version found on Crossref), green2023 (resolved on Crossref on 2026-12-08:
MNRAS 522, 29, doi:10.1093/mnras/stad915) and ijspeert2024 (resolved on Crossref on 2026-12-08: A&A 691, A242,
doi:10.1051/0004-6361/202450507).
Run:  python -I paper/final/assemble_final.py      (after make_numbers_final.py and make_numbers_new.py; see build_final.sh)
"""
import re
import sys

PROJ = "C:/Users/tugsat/Documents/Claude/projects/exoplanet-hunt"
ORDER = ["f00_preamble.tex", "f01_front.tex", "f02_data.tex", "f03_transit.tex", "f04_orbit.tex", "f05_ab.tex", "f06_outer.tex",
         "f07_dynamics.tex", "f08_discussion.tex", "f09_back.tex", "f10_appendix.tex"]
F = lambda n: open(f"{PROJ}/paper/final/src/{n}", encoding="utf-8").read()
TEX = "".join(F(n).rstrip("\n") + "\n\n" for n in ORDER) + "\\input{final/bib.tex}\n\n\\end{document}\n"


def top_only(tex):
    """wide floats go to the top of a page (as in assemble_v5.py)"""
    tex = re.sub(r"\\begin\{figure\*\}(?!\[)", lambda m: "\\begin{figure*}[t!]", tex)
    out, k = [], 0
    for m in re.finditer(r"\\begin\{deluxetable\*\}\{", tex):
        j, depth = m.end(), 1
        while depth:
            depth += {"{": 1, "}": -1}.get(tex[j], 0); j += 1
        out.append(tex[k:j]); k = j
        if not tex[j:].startswith("["):
            out.append("[t!]")
    return "".join(out) + tex[k:]


TEX = top_only(TEX)
# the first-page header (\journalinfo{\today}, f01_front.tex) uses \today, which changes with every rebuild (arXiv rebuilds
# PDFs): fix it to the date of the
# numbers, the date from which Table 7 lists the coming transits (\nToday, set in paper/make_tables_v5.py)
_y, _mon, _d = re.search(r"\\newcommand\{\\nToday\}\{(\d{4}) (\w+) (\d{1,2})\}", open(f"{PROJ}/paper/final/numbers.tex", encoding="utf-8").read()).groups()
_dc = re.search(r"\\documentclass(\[[^\]]*\])?\{aastex631\}\n", TEX)
TEX = TEX[:_dc.end()] + "\\renewcommand{\\today}{" + f"{_mon} {_d}, {_y}" + "}\n" + TEX[_dc.end():]
TEX = re.sub(r"\b(Sectors?) (\d)", r"\1~\2", TEX)                       # a sector number stays with the word
# the Data and code paragraph gets the archive links once the Zenodo DOI is known (src/final/release/release.json)
_rel = __import__("json").loads(open(f"{PROJ}/src/final/release/release.json", encoding="utf-8").read())
_avail = "are available on Zenodo and GitHub."
assert TEX.count(_avail) == 1, "Data and code sentence not found"
if _rel["zenodo_doi"]:
    TEX = TEX.replace(_avail, "are available on Zenodo (\\href{https://doi.org/" + _rel["zenodo_doi"] + "}{doi:" + _rel["zenodo_doi"]
                      + "}) and GitHub (\\url{https://github.com/" + _rel["github_user"] + "/" + _rel["github_repo"] + "}).")
assert "\\LDsentence" not in TEX and "v5/numbers" not in TEX and "v4/" not in TEX
open(f"{PROJ}/paper/tic317801367_final.tex", "w", encoding="utf-8", newline="\n").write(TEX)

# ---- labels, references, macros
labels = re.findall(r"\\label\{([^}]+)\}", TEX); refs = set(re.findall(r"\\ref\{([^}]+)\}", TEX))
dup = sorted({l for l in labels if labels.count(l) > 1}); labels = set(labels)
num = {}
for fn in ("numbers.tex", "numbers_new.tex"):
    num.update(dict(re.findall(r"\\newcommand\{\\(n[A-Za-z]+)\}\{(.*)\}\s*$", open(f"{PROJ}/paper/final/{fn}", encoding="utf-8").read(), flags=re.M)))
NL = dict(l.split(" = ", 1) for l in open(f"{PROJ}/paper/final/numbers_listing.txt", encoding="utf-8").read().split("\n") if " = " in l)
NL.update({k: v for k, v in num.items() if k not in NL})
BUILTIN = {"newcommand", "newcolumntype", "nodata", "noindent", "newline", "normalsize", "nu", "ne", "neq", "nabla", "natexlab", "nolinebreak", "nopagebreak", "null", "newpage"}
used = set(re.findall(r"\\(n[A-Za-z]+)", TEX))
missing = sorted(u for u in used if u not in num and u not in BUILTIN)
print(f"wrote tic317801367_final.tex: {len(TEX)} characters, {TEX.count(chr(10))} lines, {len(ORDER)} fragments")
print("undefined references:", sorted(refs - labels), "| labels defined twice:", dup)
print("labels never referenced:", sorted(l for l in labels - refs if not l.startswith(("sec:", "app:"))))
print("macros used:", len(used & set(num)), "| used but not defined:", missing)

# ---- bibliography: the v5 entries that this paper cites, in the v5 order, plus kipping2013
keys = sorted(set(k.strip() for m in re.finditer(r"(?=\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]*)\})", TEX) for k in m.group(1).split(",")))
bib = open(f"{PROJ}/paper/v5/bib.tex", encoding="utf-8").read()
i0 = bib.index("\\bibitem"); i1 = bib.rindex("\\end{thebibliography}")
items = [it for it in re.split(r"(?=\\bibitem)", bib[i0:i1]) if it.strip()]
have = {}
for it in items:
    m = re.match(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", it, flags=re.S)
    assert m, it[:80]
    have[m.group(1)] = it.rstrip("\n") + "\n"
have["kipping2013"] = ("\\bibitem[{Kipping}(2013)]{kipping2013} Kipping, D.~M. 2013, MNRAS, 435, 2152, "
                       "doi:\\href{https://doi.org/10.1093/mnras/stt1435}{10.1093/mnras/stt1435}\n")
have["vanderspek2018"] = ("\\bibitem[{Vanderspek} et~al.(2018)]{vanderspek2018} Vanderspek, R., Doty, J.~P., Fausnaugh, M., et~al. 2018, "
                          "TESS Instrument Handbook (v0.1), Tech. rep., Kavli Institute for Astrophysics and Space Science, "
                          "Massachusetts Institute of Technology\n")
have["schmidt2023"] = ("\\bibitem[{Schmidt} et~al.(2023)]{schmidt2023} Schmidt, S.~P., Schlaufman, K.~C., Ding, K., et~al. 2023, AJ, 166, 225, "
                       "doi:\\href{https://doi.org/10.3847/1538-3881/ad0135}{10.3847/1538-3881/ad0135}\n")
have["tarrants2023"] = ("\\bibitem[{Tarrants} \\& {Mendes}(2023)]{tarrants2023} Tarrants, T., \\& Mendes, E. 2023, "
                        "\\href{https://arxiv.org/abs/2310.12380}{arXiv:2310.12380}\n")
have["green2023"] = ("\\bibitem[{Green} et~al.(2023)]{green2023} Green, M.~J., Maoz, D., Mazeh, T., et~al. 2023, MNRAS, 522, 29, "
                     "doi:\\href{https://doi.org/10.1093/mnras/stad915}{10.1093/mnras/stad915}\n")
have["ijspeert2024"] = ("\\bibitem[{IJspeert} et~al.(2024)]{ijspeert2024} IJspeert, L.~W., Tkachenko, A., Johnston, C., \\& Aerts, C. 2024, "
                        "A\\&A, 691, A242, doi:\\href{https://doi.org/10.1051/0004-6361/202450507}{10.1051/0004-6361/202450507}\n")
NEW = ("kipping2013", "vanderspek2018", "schmidt2023", "tarrants2023", "green2023", "ijspeert2024")
order = [k_ for k_ in have if k_ not in NEW]
order.insert(order.index("kostov2025"), "kipping2013")                        # v5 order, Kipping before Kostov
order.insert(order.index("vonboetticher2019"), "vanderspek2018")              # Vanderspek before von Boetticher
order.insert(order.index("schwarz1978"), "schmidt2023")                       # Schlafly < Schmidt < Schwarz
order.insert(order.index("tauris1999"), "tarrants2023")                       # Stassun < Tarrants < Tauris
order.insert(order.index("guerrero2021"), "green2023")                        # Giacalone < Green < Guerrero
order.insert(order.index("irwin1952"), "ijspeert2024")                        # Huang < IJspeert < Irwin
nocite = sorted(k for k in keys if k not in have)
open(f"{PROJ}/paper/final/bib.tex", "w", encoding="utf-8", newline="\n").write(bib[:i0] + "".join(have[k] for k in order if k in keys) + bib[i1:])
print("citation keys:", len(keys), "| cited but not in the bibliography:", nocite, "| v5 entries not cited:", len([k for k in have if k not in keys]))


def plain(s):
    """the text as it prints: macros replaced by their values, a value and its error as three words"""
    s = re.sub(r"(?m)(?<!\\)%.*$", "", s)
    s = s.replace("\\target", "TIC~317801367").replace("\\gaia", "Gaia").replace("\\tess", "TESS").replace("\\kms", "km/s")
    s = re.sub(r"\\(n[A-Za-z]+)", lambda m: re.sub(r"\\ensuremath|[{}$]", "", NL.get(m.group(1), m.group(0))), s)
    s = re.sub(r"\\(citep?|citet|citealt|ref|label|input)(\[[^\]]*\])*\{[^}]*\}", " ", s)
    s = s.replace("\\pm", " +- ").replace("\\,", "").replace("\\%", "%").replace("\\ ", " ").replace("^\\circ", "deg")
    s = re.sub(r"\\[A-Za-z]+\*?", " ", s)
    return re.sub(r"[{}$~^]", " ", s)


ab = plain(TEX[TEX.index("\\begin{abstract}") + 16:TEX.index("\\end{abstract}")]); nab = len(ab.split())
print("abstract:", nab, "words (limit 250)")
body = re.sub(r"(?m)(?<!\\)%.*$", "", TEX[TEX.index("\\begin{abstract}"):TEX.index("\\input{final/bib.tex}")])
body = re.sub(r"\\(citep?|citet|citealt|ref|label|input|includegraphics)(\[[^\]]*\])*\{[^}]*\}", " ", body)
HIST = r"(?i)\b(froze|frozen|freez\w*|pre-?regist\w*|fingerprint\w*|sha-?256|opentimestamps|drafts?|reviewers?|referees?|review(ed|s)?|forecasts?|scorecard|exploratory|first analysis|first paper|earlier versions?|withdr[ae]w\w*|addend\w+|as published|revis\w+|i (first|had) believed|my first attempt)\b"
FILL = r"(?i)\b(crucial\w*|delv\w+|notabl\w+|furthermore|moreover|pivotal|landscape|underscor\w+|robust(?! scatter)\w*|leverag\w+|intricate|showcas\w+|testament|comprehensive)\b"
bad = False
for name, rx in (("history", HIST), ("filler", FILL)):
    hits = [(m.group(0), body[max(0, m.start() - 70):m.end() + 50].replace("\n", " ")) for m in re.finditer(rx, body)]
    print(f"{name} words: {len(hits)}")
    for w, ctx in hits:
        print(f"   [{w}] ...{ctx}...")
    bad = bad or bool(hits)
if "?" in re.sub(r"\\url\{[^}]*\}|\\href\{[^}]*\}", "", body):
    print("question mark in the text"); bad = True
if re.search(r"\b([Ww]e|[Oo]ur)\b", plain(body)):          # "towards us" (the observer) is not the authors' "us"
    print("first person plural:", [body[max(0, m.start() - 40):m.end() + 40] for m in re.finditer(r"\b([Ww]e|[Oo]ur)\b", body)][:5]); bad = True
if missing or (refs - labels) or dup or nocite or bad or nab > 250:
    sys.exit("BUILD FAILED: see the lines above")
