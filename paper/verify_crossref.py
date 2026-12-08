"""Crossref cross-check of every reference: journal, volume, page/article no., year, DOI -> refs_crossref.json"""
import json
import time
import urllib.parse
import urllib.request

Q = {
    "ricker2015": "Transiting Exoplanet Survey Satellite Ricker",
    "jenkins2016": "The TESS science processing operations center Jenkins",
    "twicken2018": "Kepler Data Validation I Architecture Diagnostic Tests Data Products Vetting Transiting Planet Candidates",
    "huang2020": "Photometry of 10 Million Stars from the First Two Years of TESS Full Frame Images Part I",
    "kovacs2002": "A box-fitting algorithm in the search for periodic transits",
    "hippke2019tls": "Optimized transit detection algorithm to search for periodic transits of small planets",
    "hippke2019wotan": "Wotan Comprehensive Time-series Detrending in Python",
    "giacalone2021": "Vetting of 384 TESS Objects of Interest with TRICERATOPS and Statistical Validation of 12 Planet Candidates",
    "kreidberg2015": "batman BAsic Transit Model cAlculatioN in Python",
    "foremanmackey2013": "emcee The MCMC Hammer",
    "gaia2023": "Gaia Data Release 3 Summary of the content and survey properties",
    "creevey2023": "Gaia Data Release 3 Astrophysical parameters inference system Apsis methods and content overview",
    "andrae2023": "Gaia Data Release 3 Analysis of the Gaia BP/RP spectra using the General Stellar Parameterizer from Photometry",
    "lindegren2021": "Gaia Early Data Release 3 The astrometric solution",
    "belokurov2020": "Unresolved binaries and multiples encoded in Gaia DR2 astrometry",
    "stassun2019": "The Revised TESS Input Catalog and Candidate Target List",
    "guerrero2021": "The TESS Objects of Interest Catalog from the TESS Prime Mission",
    "kostov2025": "The TESS Ten Thousand Catalog 10,001 Uniformly Vetted and Validated Eclipsing Binary Stars",
    "roth2026": "The T16 Planet Hunt 10,000 New Planet Candidates from TESS Cycle 1",
    "prsa2022": "TESS Eclipsing Binary Stars I Short-cadence Observations of 4584 Eclipsing Binaries in Sectors 1-26",
    "powell2022": "The NASA GSFC TESS Full Frame Image Light Curve Data Set",
    "han2023": "TESS-Gaia Light Curve A PSF-based TESS FFI Light-curve Product",
    "kempton2018": "A Framework for Prioritizing the TESS Planetary Candidates Most Amenable to Atmospheric Characterization",
    "thorngren2018": "Bayesian Analysis of Hot-Jupiter Radius Anomalies Evidence for Ohmic Dissipation",
    "winn2010": "Hot Stars with Hot Jupiters Have High Obliquities",
    "gaudi2007": "Prospects for the Characterization and Confirmation of Transiting Exoplanets via the Rossiter-McLaughlin Effect",
    "seager2003": "A Unique Solution of Planet and Star Parameters from an Extrasolar Planet Transit Light Curve",
    "huang2016": "Warm Jupiters Are Less Lonely than Hot Jupiters Close Neighbors",
    "dawson2018": "Origins of Hot Jupiters Dawson Johnson",
    "bensby2014": "Exploring the Milky Way stellar disk elemental abundance study of 714 F and G dwarf stars",
    "schoenrich2010": "Local kinematics and the local standard of rest Schonrich Binney Dehnen",
    "lissauer2012": "Almost All of Kepler's Multiple-planet Candidates Are Planets",
    "chen2017": "Probabilistic Forecasting of the Masses and Radii of Other Worlds",
    "astropy2022": "The Astropy Project Sustaining and Growing a Community-oriented Open-source Project v5.0",
    "christiansen2025": "The NASA Exoplanet Archive and Exoplanet Follow-up Observing Program Data Tools and Usage",
    "kraft1967": "Studies of Stellar Rotation V The Dependence of Rotation on Age among Solar-Type Stars",
    "claret2017": "Limb and gravity-darkening coefficients for the TESS satellite at several metallicities",
    "bryson2013": "Identification of Background False Positives from Kepler Data",
    "ochsenbein2000": "The VizieR database of astronomical catalogues",
}
out = {}
for key, q in Q.items():
    url = "https://api.crossref.org/works?rows=3&query.bibliographic=" + urllib.parse.quote(q)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "exoplanet-paper-refcheck/1.0 (mailto:your.email@example.org)"})
        d = json.loads(urllib.request.urlopen(req, timeout=60).read())
        items = d["message"]["items"]
        best = None
        qs = set(w.lower().strip(",:.") for w in q.split())
        for it in items:
            t = (it.get("title") or [""])[0]
            sc = len(qs & set(w.lower().strip(",:.") for w in t.split())) / max(1, len(qs))
            if best is None or sc > best[0]:
                best = (sc, it)
        sc, it = best
        au = it.get("author", [])
        rec = dict(score=round(sc, 2), title=(it.get("title") or [""])[0], journal=(it.get("container-title") or [""])[0],
                   volume=it.get("volume"), page=it.get("page") or it.get("article-number"),
                   year=(it.get("issued", {}).get("date-parts") or [[None]])[0][0], doi=it.get("DOI"),
                   first_author=(au[0].get("family", "") + ", " + au[0].get("given", "")) if au else None, n_auth=len(au))
        out[key] = rec
        print(f"{key:17s} {rec['score']:.2f} | {rec['first_author']} | {rec['year']} | {rec['journal'][:38]} {rec['volume']} {rec['page']} | {rec['doi']}")
    except Exception as ex:
        out[key] = dict(error=repr(ex)); print(f"{key:17s} ERROR {ex!r}"[:140])
    time.sleep(0.6)
json.dump(out, open(r"C:/Users/tugsat/Documents/Hermes Agent/projects/exoplanet-hunt/paper/refs_crossref.json", "w"), indent=1)
