"""EXPLORATORY (2026-12-04). SIMBAD entries within 30 arcsec of TIC 317801367 (the service was unavailable on 2026-11-29/30)."""
import json, time, urllib.parse, urllib.request
Q = "SELECT main_id, otype, ra, dec, DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', 89.19579, -17.24894)) * 3600 AS sep FROM basic WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', 89.19579, -17.24894, 0.00834)) = 1 ORDER BY sep"
QC = "SELECT TOP 1 main_id, otype FROM basic WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', 101.28716, -16.71612, 0.003)) = 1"      # positive control: Sirius
HOSTS = ("https://simbad.cds.unistra.fr/simbad/sim-tap/sync", "https://simbad.u-strasbg.fr/simbad/sim-tap/sync", "https://simbad.harvard.edu/simbad/sim-tap/sync")
USED = []
def run(q):
    data = urllib.parse.urlencode({"request": "doQuery", "lang": "adql", "format": "json", "query": q}).encode()
    last = None
    for k in range(9):
        host = HOSTS[k % len(HOSTS)]
        try:
            out = json.loads(urllib.request.urlopen(urllib.request.Request(host, data=data, headers={"User-Agent": "exo-hunt/1.0"}), timeout=40).read()); USED.append(host); return out
        except Exception as e:
            last = (host, repr(e)[:200]); print("retry:", last, flush=True); time.sleep(2 + k)
    raise SystemExit(f"SIMBAD unreachable: {last!r}")
r = run(Q); c = run(QC)
ids = []
for row in r["data"]:
    q2 = "SELECT id FROM ident JOIN basic ON ident.oidref = basic.oid WHERE basic.main_id = '%s'" % row[0].replace("'", "''")
    ids.append([x[0] for x in run(q2)["data"]])
out = dict(query=Q, date="2026-12-04", host=USED[0], rows=r["data"], columns=[m["name"] for m in r["metadata"]], identifiers=ids, positive_control=c["data"])
json.dump(out, open("C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/results/dr4_night3_simbad.json", "w"), indent=1); print(json.dumps(out)[:3000])
