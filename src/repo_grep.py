"""Grep the FULL contents of public GitHub repos (incl. large CSVs that code search does not index) for TIC IDs.

python repo_grep.py <owner/repo>[,<owner/repo>...] <TIC> [<TIC> ...]
Downloads every text-like blob (csv/tsv/json/jsonl/md/txt/dat, optionally .gz) via raw.githubusercontent.com
and searches for the bare TIC number as a standalone token. Prints file + matching line excerpts.
"""
import gzip
import json
import re
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

GH = r"C:/Program Files/GitHub CLI/gh.exe"
repos = sys.argv[1].split(",")
tics = sys.argv[2:]
pat = re.compile(r"(?<![0-9.])(" + "|".join(tics) + r")(?![0-9])")
EXT = (".csv", ".tsv", ".json", ".jsonl", ".md", ".txt", ".dat", ".csv.gz", ".tsv.gz", ".jsonl.gz", ".json.gz")


def blob_list(repo):
    out = subprocess.run([GH, "api", f"repos/{repo}/git/trees/HEAD?recursive=1"], capture_output=True, text=True,
                         encoding="utf-8", errors="replace", timeout=120)
    d = json.loads(out.stdout)
    br = subprocess.run([GH, "api", f"repos/{repo}", "--jq", ".default_branch"], capture_output=True, text=True,
                        timeout=60).stdout.strip()
    return br, [(b["path"], b.get("size", 0)) for b in d.get("tree", []) if b["type"] == "blob"
                and b["path"].lower().endswith(EXT)], d.get("truncated")


def fetch(repo, br, path):
    url = f"https://raw.githubusercontent.com/{repo}/{br}/{urllib.parse.quote(path)}"
    try:
        with urllib.request.urlopen(url, timeout=120) as r:
            data = r.read()
        if path.endswith(".gz"):
            data = gzip.decompress(data)
        txt = data.decode("utf-8", "replace")
        hits = []
        for line in txt.splitlines():
            if pat.search(line):
                hits.append(line[:220])
        return path, len(data), hits, None
    except Exception as e:
        return path, 0, [], repr(e)[:100]


import urllib.parse  # noqa: E402

for repo in repos:
    br, blobs, trunc = blob_list(repo)
    tot = sum(s for _, s in blobs)
    print(f"=== {repo} (branch {br}): {len(blobs)} text blobs, {tot / 1e6:.1f} MB, tree truncated={trunc}", flush=True)
    nerr = 0; nhit = 0
    with ThreadPoolExecutor(16) as ex:
        for path, n, hits, err in ex.map(lambda b: fetch(repo, br, b[0]), blobs):
            if err:
                nerr += 1
            if hits:
                nhit += 1
                print(f"   HIT {path}: {len(hits)} lines; e.g. {hits[0]}")
    print(f"   files with hits: {nhit}; fetch errors: {nerr}")
