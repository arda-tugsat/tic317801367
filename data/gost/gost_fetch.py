"""Referee: fetch Gaia Observation Forecast Tool (GOST) predicted transits for the target and for random positions in the
4-degree control cone. Public web form https://gaia.esac.esa.int/gost/ (multipart POST, 'single' position mode).
Output: gost_target.csv (already saved by the first query if present), gost_ctl_XX.csv, gost_positions.json"""
import http.cookiejar, json, os, re, sys, time, urllib.request, uuid
import numpy as np

O = "C:/Users/tugsat/AppData/Local/hermes/cache/scratch/v2_review/mythos_referee"
RA0, DEC0 = 89.19579037581262, -17.248902635966477


def gost(ra, dec, out):
    cj = http.cookiejar.CookieJar()
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj)); op.addheaders = [("User-Agent", "Mozilla/5.0")]
    op.open("https://gaia.esac.esa.int/gost/", timeout=60).read()
    fields = {"inputmode": "single", "serviceCode": "1", "srcname": "", "srcra": repr(float(ra)), "srcdec": repr(float(dec)),
              "from": "2014-07-25T10:31:26", "to": "2020-01-20T22:01:30"}
    bnd = "----ref" + uuid.uuid4().hex; body = b""
    for k, v in fields.items():
        body += f"--{bnd}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    body += f"--{bnd}\r\nContent-Disposition: form-data; name=\"csvfilename\"; filename=\"\"\r\nContent-Type: application/octet-stream\r\n\r\n\r\n".encode()
    body += f"--{bnd}--\r\n".encode()
    req = urllib.request.Request("https://gaia.esac.esa.int/gost/GostServlet", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={bnd}", "User-Agent": "Mozilla/5.0"})
    resp = op.open(req, timeout=120).read().decode("utf-8", "replace")
    if "Submitted" not in resp:
        raise RuntimeError("GOST submit failed: " + resp[:200])
    for k in range(20):
        time.sleep(4)
        res = op.open("https://gaia.esac.esa.int/gost/result.jsp", timeout=120).read().decode("utf-8", "replace")
        m = re.search(r"export\.jsp\?id=([A-F0-9]+/\d+)&format=csv\"", res)
        if m and "COMPLETED" in res:
            b = op.open(f"https://gaia.esac.esa.int/gost/export.jsp?id={m.group(1)}&format=csv", timeout=180).read().decode("utf-8", "replace")
            if len(b) > 300:
                open(out, "w", encoding="utf-8").write(b); return len(b.splitlines()) - 1
    raise RuntimeError("GOST result not available")


if not os.path.exists(f"{O}/gost_target.csv"):
    print("target:", gost(RA0, DEC0, f"{O}/gost_target.csv"), "transits")
rng = np.random.default_rng(4242)
pos = []
for j in range(12):
    r = 4.0 * np.sqrt(rng.random()); th = rng.uniform(0, 2 * np.pi)       # uniform in the 4-deg disc (flat-sky approximation)
    dec = DEC0 + r * np.cos(th); ra = RA0 + r * np.sin(th) / np.cos(np.radians(dec))
    f = f"{O}/gost_ctl_{j:02d}.csv"
    if not os.path.exists(f):
        try:
            n = gost(ra, dec, f); print(j, round(ra, 4), round(dec, 4), n, "transits"); sys.stdout.flush()
        except Exception as e:
            print(j, "FAILED", str(e)[:120]); continue
    pos.append(dict(j=j, ra=ra, dec=dec))
json.dump(dict(target=dict(ra=RA0, dec=DEC0), control_positions=pos), open(f"{O}/gost_positions.json", "w"), indent=1)
print("done", len(pos))
