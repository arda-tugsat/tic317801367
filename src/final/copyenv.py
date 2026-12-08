"""Run the project's scripts inside this copy without editing them.

The scripts of the original project (Hermes Agent/projects/exoplanet-hunt) hard-code that folder as PROJ, and several of them
are frozen: their SHA-256 hashes stand in research/ADDENDUM1_SHA256.txt and are asserted by paper/make_tables_v4.py. They are
kept byte-identical here. This module redirects instead, in memory:
  - every path that names the original project folder is redirected to this copy when a file is opened;
  - Python source read in text mode (imports from src/, and make_tables_v5.py reading make_tables_v4.py) has the original
    folder replaced by this copy before it is compiled.
Binary reads (the hash checks) see the unchanged bytes.

Usage:  python -I src/final/copyenv.py <script.py> [args...]
"""
import builtins, importlib.abc, importlib.util, io, os, re, runpy, sys

COPY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace("\\", "/")   # this copy: src/final/../..
ORIGS = ("C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt",
         "C:" + chr(92) + "Users" + chr(92) + "tugsat" + chr(92) + "Documents" + chr(92) + "Hermes Agent" + chr(92) + "projects" + chr(92) + "exoplanet-hunt",
         "/c/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt",
         "C:/Users/tugsat/Documents/Claude/projects/exoplanet-hunt")      # the folder of the scripts in paper/final and src/final
MAP = [(o, COPY) for o in ORIGS if o != COPY]
if os.path.isdir(COPY + "/gaia-dr4-data"):     # the public repository keeps the Gaia DR4 data folder inside the copy
    MAP.append(("C:/Users/tugsat/AppData/Local/exo-hunt/dr4", COPY + "/gaia-dr4-data"))
MAP.sort(key=lambda oc: -len(oc[0]))
_RX = re.compile("|".join(re.escape(o) for o, _ in MAP)) if MAP else None   # one pass: a replaced path is not replaced again


def redirect(p):
    if isinstance(p, (str, os.PathLike)):
        s = os.fspath(p)
        if s.replace("\\", "/").startswith(COPY + "/"):      # already inside this copy
            return p
        for o, c in MAP:
            if s.startswith(o):
                return c + s[len(o):].replace("\\", "/")
    return p


def rewrite(text):
    return _RX.sub(lambda m: dict(MAP)[m.group(0)], text) if _RX else text


_open = builtins.open


def guarded_open(file, mode="r", *a, **k):
    file = redirect(file)
    if "b" not in mode and "w" not in mode and "a" not in mode and isinstance(file, str) and file.endswith(".py"):
        with _open(file, mode, *a, **k) as fh:
            return io.StringIO(rewrite(fh.read()))
    return _open(file, mode, *a, **k)


builtins.open = guarded_open
io.open = guarded_open


class _Loader(importlib.abc.SourceLoader):
    def __init__(self, path):
        self.path = path
    def get_filename(self, fullname):
        return self.path
    def get_data(self, path):
        with _open(path, "rb") as fh:
            data = fh.read()
        return rewrite(data.decode("utf-8")).encode("utf-8") if path.endswith(".py") else data


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        for d in sys.path:
            cand = os.path.join(d, *name.split(".")) + ".py"
            if os.path.isfile(cand) and os.path.abspath(cand).replace("\\", "/").startswith(COPY + "/"):
                return importlib.util.spec_from_file_location(name, cand, loader=_Loader(cand))
        return None


sys.meta_path.insert(0, _Finder())
sys.dont_write_bytecode = True

if __name__ == "__main__":
    script = os.path.abspath(sys.argv[1]); sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(script))
    with _open(script, encoding="utf-8") as fh:
        code = compile(rewrite(fh.read()), script, "exec")
    g = {"__name__": "__main__", "__file__": script}
    exec(code, g)
