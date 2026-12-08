"""Import BEFORE triceratops: routes astroquery's ESA Gaia TAP calls to the AIP Potsdam Gaia DR3 mirror.

Why: TRICERATOPS (2026 build) builds its field-star population (DTP/DEB/BTP/BEB scenarios) from a live Gaia DR3
query. When ESA's archive is down ("Archive down for maintenance", 2026-11-30) it silently skips those scenarios and
the FPP is incomplete. The ADQL it sends is plain gaiadr3.gaia_source SQL, which AIP serves identically.
Disable with GAIA_MIRROR=esa.
"""
import os

if os.environ.get("GAIA_MIRROR", "aip") == "aip":
    import pyvo
    from astroquery.gaia import Gaia

    _aip = pyvo.dal.TAPService("https://gaia.aip.de/tap")

    class _Job:
        def __init__(self, t):
            self._t = t

        def get_results(self):
            return self._t

    def _run(adql, *a, **k):
        tab = _aip.run_sync(adql, maxrec=500000).to_table()
        print(f"[gaia-mirror] AIP returned {len(tab)} rows", flush=True)
        return _Job(tab)

    Gaia.launch_job = _run
    Gaia.launch_job_async = _run
