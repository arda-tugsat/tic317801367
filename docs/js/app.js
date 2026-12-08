/* Application: camera, time, selection, info cards, light-curve panel and the render loop. */
(function () {
  "use strict";
  var T = window.TIC, D = T.data, PH = T.phys, V = PH.v, M4 = T.gfx.M4, C = T.const;
  var $ = function (s) { return document.querySelector(s); };
  var REDUCED = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var ENLARGE = 6;
  var SPEEDS = [{ d: 1 / 24, label: "1 h/s" }, { d: 0.25, label: "6 h/s" }, { d: 1, label: "1 d/s" }, { d: 10, label: "10 d/s" }, { d: 100, label: "100 d/s" }];

  /* ---------------- state ---------------- */
  var S = {
    jd: PH.jdNow(), playing: !REDUCED, speed: 2, enlarge: true,
    dOmega: 0, mirror: false, year: PH.NOW_YEAR,
    selected: "system", view: "system"
  };
  var orient = PH.orientation(S), pathsDirty = true;

  var cam = {
    follow: "origin", offset: [0, 0, 0],
    yaw: 0.62, pitch: 0.38, dist: 6.2, fov: 45 * C.DEG, expo: 1,
    g: { yaw: 0.62, pitch: 0.38, dist: 6.2, fov: 45 * C.DEG }
  };

  var STAR = {
    Aa: { R: D.Aa.radius * C.AU_PER_RSUN, T: D.Aa.teff, emit: 1.45, ld: D.Aa.limbDarkening, seed: 1.3, gran: 22, granAmp: 1.0, spots: 0.0, facul: 0.55, point: 1.6, corona: 1.0, spin: D.Aa.spinPeriodDays },
    Ab: { R: D.Ab.radius * C.AU_PER_RSUN, T: D.Ab.teff, emit: 0.085, ld: D.Ab.limbDarkening, seed: 7.9, gran: 24, granAmp: 0.55, spots: 0.9, facul: 0.15, point: 0.5, corona: 0.35, spin: D.inner.P },
    B: { R: D.B.radius * C.AU_PER_RSUN, T: D.B.teff, emit: 0.15, ld: D.B.limbDarkening, seed: 4.4, gran: 24, granAmp: 0.55, spots: 0.75, facul: 0.2, point: 0.8, corona: 0.4, spin: 21 }
  };
  Object.keys(STAR).forEach(function (k) {
    var s = STAR[k], c = PH.bbColor(s.T), cl = PH.bbColor(s.T * 0.78);
    s.color = c; s.colorLimb = cl; s.glow = PH.bbColor(s.T * 0.95); s.spinAngle = 0; s.scale = ENLARGE;
  });

  /* ---------------- DOM ---------------- */
  var canvas = $("#gl"), labelsEl = $("#labels"), card = $("#card"), cardBody = $("#card-body");
  var renderer;
  try {
    renderer = new T.gfx.Renderer(canvas);
  } catch (err) {
    $("#nogl").hidden = false;
    $("#nogl-detail").textContent = String(err && err.message || err);
    console.error(err);
    return;
  }

  var labels = {};
  ["Aa", "Ab", "B"].forEach(function (k) {
    var el = document.createElement("div"); el.className = "lbl"; el.textContent = k; labelsEl.appendChild(el); labels[k] = el;
  });
  var earthLbl = document.createElement("div"); earthLbl.className = "lbl lbl-earth"; earthLbl.textContent = "to Earth"; labelsEl.appendChild(earthLbl);

  /* ---------------- formatting ---------------- */
  function pm(v, e, unit) { return v + "<span class=pm> ± " + e + "</span>" + (unit ? " " + unit : ""); }
  function row(k, v, note) { return "<div class=row><dt>" + k + "</dt><dd>" + v + (note ? "<span class=note>" + note + "</span>" : "") + "</dd></div>"; }
  var RS = "R<sub>☉</sub>", MS = "M<sub>☉</sub>", RJ = "R<sub>J</sub>", MJ = "M<sub>J</sub>";

  var CARDS = {
    system: function () {
      return "<p class=kicker>Hierarchical triple star</p><h2>TIC 317801367</h2>" +
        "<p class=lede>An F dwarf with a 0.1 " + MS + " star transiting it every 11.62 days, and a second M dwarf on a 2.2-year orbit. " +
        "Weighed with <em>Gaia</em> DR4 epoch velocities and astrometry.</p><dl>" +
        row("Distance", pm(D.system.distancePc, D.system.distanceErr, "pc"), D.system.distanceLy.toLocaleString("en") + " light years") +
        row("Brightness", "<i>G</i> = " + D.system.gMag) +
        row("Position", D.system.ra + " " + D.system.dec, D.system.constellation) +
        row("Identifiers", D.system.gaiaId, D.system.tmass) +
        row("Systemic velocity", pm(D.system.gammaKms, D.system.gammaErr, "km s<sup>−1</sup>")) +
        "</dl><div class=chips-in>" +
        "<button data-sel=Aa>Aa · F dwarf</button><button data-sel=Ab>Ab · transiting star</button><button data-sel=B>B · outer M dwarf</button>" +
        "<button data-sel=inner>Inner orbit</button><button data-sel=outer>Outer orbit</button><button data-sel=geometry>Geometry and precession</button>" +
        "<button data-sel=about>About this model</button></div>";
    },
    Aa: function () {
      var a = D.Aa;
      return "<p class=kicker>Component Aa</p><h2>The F star</h2><p class=lede>Almost all the light of the system. Its parameters come from <em>Gaia</em> DR4.</p><dl>" +
        row("Spectral type", a.spType) +
        row("Temperature", a.teff.toLocaleString("en") + " K", "adopted; GSP-Phot 6535, GSP-Spec 6417, FLAME 6412") +
        row("Radius", pm(a.radius, a.radiusErr, RS)) + row("Mass", pm(a.mass, a.massErr, MS)) +
        row("Luminosity", pm(a.lum, a.lumErr, "L<sub>☉</sub>")) + row("Mean density", a.density + " g cm<sup>−3</sup>") +
        row("Metallicity [M/H]", "−0.13", "GSP-Phot") + row("Age", a.age + " Gyr", "FLAME; poorly constrained") +
        "</dl>" + focusBtn("Aa");
    },
    Ab: function () {
      var b = D.Ab;
      return "<p class=kicker>Component Ab</p><h2>The transiting star</h2><p class=lede>Jupiter-sized but a hundred times heavier: a very-low-mass star, " +
        "found from its 1.15% transits and weighed with 64 <em>Gaia</em> epoch velocities.</p><dl>" +
        row("Mass", pm(b.massDyn, b.massDynErr, MS), "dynamical, " + b.massDynMJ + " " + MJ + "; " + b.massComb + " ± " + b.massCombErr + " with radius and models") +
        row("Radius", pm(b.radius, b.radiusErr, RS), b.radiusRJ + " ± " + b.radiusRJErr + " " + RJ + ", plus a systematic " + b.radiusSys) +
        row("Velocity amplitude of Aa", pm(b.kms, b.kmsErr, "km s<sup>−1</sup>")) +
        row("Probability of being a star", b.pStarUniform, b.pStarLeast + " under the least favourable age prior") +
        row("Temperature", "≈ 2 900 K", "for its mass; " + b.lightG + " of the light in G") +
        "</dl>" + focusBtn("Ab");
    },
    B: function () {
      var c = D.B;
      return "<p class=kicker>Component B</p><h2>The outer companion</h2><p class=lede>Seen only through the 790-day wobble it gives the inner pair in the <em>Gaia</em> astrometry.</p><dl>" +
        row("Mass", pm(c.mass, c.massErr, MS), "if B is faint (probability about 99%)") +
        row("Type", "M dwarf, ≈ 3 400 K", c.lightG + " of the light in G") +
        row("Radius", "≈ " + c.radius + " " + RS, "stellar-model value for its mass; not measured") +
        row("Bright alternative", c.pBright, "probability that B is instead a star of about 1 " + MS) +
        row("Separation", pm(D.outer.a, D.outer.aErr, "au")) +
        "</dl>" + focusBtn("B");
    },
    inner: function () {
      var i = D.inner;
      return "<p class=kicker>Aa–Ab</p><h2>Inner orbit</h2><dl>" +
        row("Period", i.P + " d", "± " + i.Perr + " d") +
        row("Mid-transit T<sub>0</sub>", i.T0 + " BJD", "± " + i.T0err + " d") +
        row("Inclination", i.inc + "° <span class=pm>" + i.incErr + "</span>", "or " + i.incMirror + "°") +
        row("Semi-major axis", pm(i.a, i.aErr, "au")) +
        row("Transit", i.depthPct + "% deep, " + i.t14h + " h long", "impact parameter " + i.b + ", radius ratio " + i.k) +
        row("Eccentricity", i.eccNote) +
        row("<em>Gaia</em> transit", i.gaiaTransit, "one transit caught in the DR4 photometry") +
        "</dl><button class=action data-act=transit>Watch the next transit from Earth</button>";
    },
    outer: function () {
      var o = D.outer;
      return "<p class=kicker>A–B</p><h2>Outer orbit</h2><p class=lede>Found in the <em>Gaia</em> DR4 epoch astrometry, stronger than in any of " + o.nControls + " control stars.</p><dl>" +
        row("Period", pm(o.P, o.Perr, "d"), o.Pyr + " yr") +
        row("Eccentricity", pm(o.e, o.eErr)) +
        row("Inclination", pm(o.inc, o.incErr, "°")) +
        row("Ascending node", o.Omega.toFixed(1) + "°", "chosen by the velocities") +
        row("Semi-major axis", pm(o.a, o.aErr, "au"), "a<sub>out</sub>/a<sub>in</sub> = " + o.aRatio) +
        row("Photocentre orbit", pm(o.a0mas, o.a0Err, "mas")) +
        row("ΔBIC against a single star", String(o.dBIC)) +
        "</dl>";
    },
    geometry: function () {
      var y = D.dynamics;
      return "<p class=kicker>Geometry and dynamics</p><h2>Tilted orbits</h2>" +
        "<p class=lede>The orbits are inclined to each other by at least " + y.imutMin + "° ± " + y.imutMinErr + "°, so the inner orbit precesses " +
        "and the transits come and go. In the paper's three-body integrations the period is " + y.nodeLo.toLocaleString("en") + "–" + y.nodeHi.toLocaleString("en") +
        " yr, transits occur during " + y.fracLo + "–" + y.fracHi + " of each cycle, and the present season ends between " + y.seasonEnd + ".</p>" +
        "<div class=ctl><label for=dom>Node of the inner orbit (unknown) <output id=dom-out></output></label>" +
        "<input id=dom type=range min=0 max=359 step=1 value=" + S.dOmega + "></div>" +
        "<div class=ctl role=radiogroup aria-label='Inclination of the inner orbit'>" +
        "<label class=radio><input type=radio name=sense value=0 " + (S.mirror ? "" : "checked") + "> i = " + D.inner.inc + "°</label>" +
        "<label class=radio><input type=radio name=sense value=1 " + (S.mirror ? "checked" : "") + "> i = " + D.inner.incMirror + "°</label></div>" +
        "<dl id=geo-read></dl>" +
        "<div class=ctl><label for=yr>Precession sketch: year <output id=yr-out></output></label>" +
        "<input id=yr type=range min=1000 max=3500 step=1 value=" + Math.round(S.year) + "></div>" +
        "<canvas id=strip height=36 aria-label='Years with transits under the precession sketch'></canvas>" +
        "<p class=fine>Sketch: quadrupole order, circular orbits, both orbits turned about the total angular momentum with the period of the paper's Eq. 10; " +
        "transits when b &lt; 1 + k with the transit fit's a/R<sub>★</sub> = " + D.inner.aR + ". Not the paper's integrations.</p>" +
        "<button class=action data-act=year-now>Back to 2026</button>";
    },
    about: function () {
      return "<p class=kicker>About</p><h2>This model</h2>" +
        "<p class=lede>Positions follow the orbital elements of the paper at the date shown. The star surfaces are procedural illustrations " +
        "(granulation, spots and limb darkening), coloured by temperature.</p><dl>" +
        row("Sizes", "true scale, or enlarged ×" + ENLARGE, "the view from Earth always uses true scale") +
        row("Not measured", "node of the inner orbit, inner eccentricity, rotation of the stars, radius of B") +
        row("Light curve", "the transit model of the paper (Table 3)", "quadratic limb darkening u = 0.22, 0.31") +
        row("Frame", "North up, East left when seen from Earth") +
        row("Data", "TESS (NASA/MAST); <em>Gaia</em> DR4 (ESA/Gaia/DPAC)") +
        "</dl><p class=fine>Keys: Space play or pause · 1, 2, 3 views · arrows rotate · + and − zoom · Esc closes the card.</p>" +
        "<p class=fine><a href='" + D.paper.pdf + "'>Read the paper (PDF)</a></p>";
    }
  };
  function focusBtn(k) { return "<button class=action data-act=focus data-k=" + k + ">Fly to " + k + "</button>"; }

  function openCard(key) {
    S.selected = key;
    cardBody.innerHTML = CARDS[key]();
    var h2 = cardBody.querySelector("h2"); if (h2) h2.id = "card-title";
    card.hidden = false;
    document.querySelectorAll("[data-nav]").forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.nav === key)); });
    if (key === "geometry") bindGeometry();
  }
  function closeCard() { card.hidden = true; S.selected = null; document.querySelectorAll("[data-nav]").forEach(function (b) { b.setAttribute("aria-pressed", "false"); }); }

  card.addEventListener("click", function (e) {
    var b = e.target.closest("button"); if (!b) return;
    if (b.dataset.sel) openCard(b.dataset.sel);
    if (b.dataset.act === "focus") focus(b.dataset.k);
    if (b.dataset.act === "transit") watchTransit();
    if (b.dataset.act === "year-now") { S.year = PH.NOW_YEAR; pathsDirty = true; syncGeometry(true); }
  });
  $("#card-close").addEventListener("click", closeCard);
  document.querySelectorAll("[data-nav]").forEach(function (b) {
    b.addEventListener("click", function () { if (S.selected === b.dataset.nav && !card.hidden) closeCard(); else openCard(b.dataset.nav); });
  });

  /* ---------------- geometry controls ---------------- */
  function allowedNote(im) {
    if (im <= 22 || im >= 166) return "allowed by the transit durations";
    if (im <= 27 || im >= 153) return "at the edge of what the transit durations allow";
    return "excluded by the transit durations (Section 7.2); the sketch does not apply";
  }
  function bindGeometry() {
    var dom = $("#dom"), yr = $("#yr");
    dom.addEventListener("input", function () { S.dOmega = +dom.value; orient = PH.orientation(S); pathsDirty = true; syncGeometry(true); });
    yr.addEventListener("input", function () { S.year = +yr.value; pathsDirty = true; syncGeometry(false); });
    document.querySelectorAll("input[name=sense]").forEach(function (r) {
      r.addEventListener("change", function () { S.mirror = r.value === "1"; orient = PH.orientation(S); pathsDirty = true; syncGeometry(true); });
    });
    syncGeometry(true);
  }
  function syncGeometry(strip) {
    if (S.selected !== "geometry" || card.hidden) return;
    var im = orient.imut, imp = PH.impactAt(orient, S.year);
    $("#dom-out").textContent = "ΔΩ = " + S.dOmega + "°";
    var isNow = Math.abs(S.year - PH.NOW_YEAR) < 1, yl = isNow ? "2026" : String(Math.round(S.year));
    $("#yr-out").textContent = yl + (isNow ? " (now)" : "");
    $("#yr").value = Math.round(S.year);
    $("#geo-read").innerHTML =
      row("Mutual inclination", im.toFixed(1) + "°", allowedNote(im)) +
      row("Node period (Eq. 10)", Math.abs(orient.cosMut) < 0.05 ? "very long" : Math.round(orient.pNodeYr).toLocaleString("en") + " yr", "L<sub>out</sub>/J = " + orient.LoutJ.toFixed(2)) +
      row("In " + yl, imp.transits ? "transits, b = " + imp.b.toFixed(2) : "no transits, b = " + imp.b.toFixed(2), "inner inclination " + imp.inc.toFixed(1) + "°");
    if (strip) drawStrip();
    else drawStripCursor();
  }
  var stripCache = null;
  function drawStrip() {
    var cv = $("#strip"); if (!cv) return;
    var w = cv.clientWidth || 300, dpr = Math.min(window.devicePixelRatio || 1, 2);
    cv.width = w * dpr; cv.height = 36 * dpr;
    var ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, 36);
    var y0 = 1000, y1 = 3500;
    ctx.fillStyle = "rgba(255,255,255,0.06)"; ctx.fillRect(0, 10, w, 12);
    ctx.fillStyle = "rgba(255,196,120,0.85)";
    for (var px = 0; px < w; px++) {
      var y = y0 + (y1 - y0) * (px + 0.5) / w;
      if (PH.impactAt(orient, y).transits) ctx.fillRect(px, 10, 1, 12);
    }
    ctx.fillStyle = "rgba(233,237,243,0.55)"; ctx.font = "10px system-ui, sans-serif"; ctx.textBaseline = "top";
    [1000, 1500, 2000, 2500, 3000, 3500].forEach(function (y) {
      var x = (y - y0) / (y1 - y0) * w; ctx.fillRect(Math.min(x, w - 1), 22, 1, 3);
      ctx.textAlign = y === 1000 ? "left" : y === 3500 ? "right" : "center"; ctx.fillText(String(y), Math.min(Math.max(x, 0), w), 25);
    });
    stripCache = ctx.getImageData(0, 0, cv.width, cv.height);
    drawStripCursor();
  }
  function drawStripCursor() {
    var cv = $("#strip"); if (!cv || !stripCache) return;
    var ctx = cv.getContext("2d"); ctx.putImageData(stripCache, 0, 0);
    var dpr = cv.width / (cv.clientWidth || 300), w = cv.clientWidth || 300;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    var x = (S.year - 1000) / 2500 * w;
    ctx.fillStyle = "#fff"; ctx.fillRect(Math.round(x), 6, 1.5, 20);
  }

  /* ---------------- views and camera ---------------- */
  function posOf(key, st) {
    if (key === "origin") return [0, 0, 0];
    if (key === "Acom") return st.Acom;
    return st[key];
  }
  var lastState = PH.state(S.jd, orient, S.year);

  function setFollow(key) {
    var cur = V.add(posOf(cam.follow, lastState), cam.offset);
    cam.follow = key;
    cam.offset = V.sub(cur, posOf(key, lastState));
    if (REDUCED) cam.offset = [0, 0, 0];
  }
  function snap() { if (REDUCED) { cam.yaw = cam.g.yaw; cam.pitch = cam.g.pitch; cam.dist = cam.g.dist; cam.fov = cam.g.fov; } }

  function setView(v) {
    S.view = v;
    document.querySelectorAll("[data-view]").forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.view === v)); });
    var tall = Math.max(1, Math.pow(window.innerHeight / Math.max(1, window.innerWidth), 0.8)); // keep the outer orbit in frame on portrait screens
    if (v === "system") { setFollow("origin"); cam.g.dist = 6.2 * tall; cam.g.yaw = 0.62; cam.g.pitch = 0.38; cam.g.fov = 45 * C.DEG; }
    if (v === "inner") { setFollow("Acom"); cam.g.dist = S.enlarge ? 0.5 : 0.36; cam.g.yaw = 0.9; cam.g.pitch = 0.3; cam.g.fov = 45 * C.DEG; }
    if (v === "earth") { setFollow("Acom"); cam.g.dist = 2.0; cam.g.yaw = 0; cam.g.pitch = 0; cam.g.fov = 1.0 * C.DEG; }
    $("#lc").classList.toggle("lc-on", v === "earth" || lcPinned);
    syncScaleBtn();
    snap();
  }
  function focus(k) {
    S.view = "free";
    document.querySelectorAll("[data-view]").forEach(function (b) { b.setAttribute("aria-pressed", "false"); });
    setFollow(k);
    var s = STAR[k], r = s.R * (S.enlarge ? ENLARGE : 1);
    cam.g.dist = r * 9; cam.g.fov = 45 * C.DEG;
    syncScaleBtn();
    snap();
  }
  function watchTransit() {
    var nt = PH.nextTransit(S.jd);
    S.jd = nt - 3.2 / 24; S.speed = 0; S.playing = true;
    syncTime(); setView("earth");
  }
  document.querySelectorAll("[data-view]").forEach(function (b) { b.addEventListener("click", function () { setView(b.dataset.view); }); });

  var scaleBtn = $("#scale");
  function syncScaleBtn() {
    var forced = S.view === "earth";
    scaleBtn.setAttribute("aria-pressed", String(S.enlarge && !forced));
    scaleBtn.disabled = forced;
    scaleBtn.title = forced ? "The view from Earth uses true sizes" : "";
    scaleBtn.querySelector("span").textContent = forced ? "True sizes" : (S.enlarge ? "Sizes ×" + ENLARGE : "True sizes");
  }
  scaleBtn.addEventListener("click", function () {
    S.enlarge = !S.enlarge; syncScaleBtn();
    if (S.view === "inner") cam.g.dist = S.enlarge ? 0.5 : 0.36;
  });

  // pointer: drag to rotate, wheel or pinch to zoom, click to select
  var ptrs = {}, dragMoved = 0, pinch0 = null;
  canvas.addEventListener("pointerdown", function (e) { canvas.setPointerCapture(e.pointerId); ptrs[e.pointerId] = [e.clientX, e.clientY]; dragMoved = 0; });
  canvas.addEventListener("pointermove", function (e) {
    if (!ptrs[e.pointerId]) return;
    var p = ptrs[e.pointerId], dx = e.clientX - p[0], dy = e.clientY - p[1];
    ptrs[e.pointerId] = [e.clientX, e.clientY];
    var ids = Object.keys(ptrs);
    if (ids.length === 2) {
      var a = ptrs[ids[0]], b = ptrs[ids[1]], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
      if (pinch0) cam.g.dist = clampDist(cam.g.dist * pinch0 / d);
      pinch0 = d; dragMoved += 10; return;
    }
    dragMoved += Math.abs(dx) + Math.abs(dy);
    if (dragMoved > 3) {
      leaveEarthView();
      var k = cam.fov / (45 * C.DEG);
      cam.g.yaw -= dx * 0.005 * k; cam.g.pitch = clampPitch(cam.g.pitch + dy * 0.005 * k);
    }
  });
  function endPtr(e) {
    if (!ptrs[e.pointerId]) return;
    delete ptrs[e.pointerId]; pinch0 = null;
    if (e.type === "pointerup" && dragMoved <= 3) pick(e.clientX, e.clientY);
  }
  canvas.addEventListener("pointerup", endPtr); canvas.addEventListener("pointercancel", endPtr);
  canvas.addEventListener("wheel", function (e) { e.preventDefault(); cam.g.dist = clampDist(cam.g.dist * Math.exp(e.deltaY * 0.0012)); }, { passive: false });
  canvas.addEventListener("dblclick", function (e) { var k = hit(e.clientX, e.clientY); if (k) focus(k); });

  function leaveEarthView() {
    if (S.view === "earth") { S.view = "free"; cam.g.fov = 45 * C.DEG; cam.g.dist = 0.4; document.querySelectorAll("[data-view]").forEach(function (b) { b.setAttribute("aria-pressed", "false"); }); syncScaleBtn(); }
  }
  function earthLen() { return Math.min(Math.max(0.3, cam.dist * 0.22), 1.6); }
  function clampPitch(p) { return Math.max(-1.5, Math.min(1.5, p)); }
  function clampDist(d) {
    var min = 0.0015;
    if (STAR[cam.follow]) min = STAR[cam.follow].R * STAR[cam.follow].scale * 1.6;
    return Math.max(min, Math.min(60, d));
  }

  var screen = {};
  function hit(x, y) {
    var best = null, bd = 1e9;
    ["Aa", "Ab", "B"].forEach(function (k) {
      var s = screen[k]; if (!s || !s.vis) return;
      var d = Math.hypot(s.x - x, s.y - y);
      if (d < Math.max(s.r + 10, 22) && d < bd) { bd = d; best = k; }
    });
    return best;
  }
  function pick(x, y) { var k = hit(x, y); if (k) openCard(k); }

  // keyboard
  window.addEventListener("keydown", function (e) {
    if (e.target && /INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
    if (e.key === " " && !(e.target && e.target.tagName === "BUTTON")) { e.preventDefault(); togglePlay(); }
    else if (e.key === "1") setView("system"); else if (e.key === "2") setView("inner"); else if (e.key === "3") setView("earth");
    else if (e.key === "Escape") closeCard();
    else if (e.key === "ArrowLeft") { leaveEarthView(); cam.g.yaw += 0.08; }
    else if (e.key === "ArrowRight") { leaveEarthView(); cam.g.yaw -= 0.08; }
    else if (e.key === "ArrowUp") { leaveEarthView(); cam.g.pitch = clampPitch(cam.g.pitch + 0.06); }
    else if (e.key === "ArrowDown") { leaveEarthView(); cam.g.pitch = clampPitch(cam.g.pitch - 0.06); }
    else if (e.key === "+" || e.key === "=") cam.g.dist = clampDist(cam.g.dist * 0.85);
    else if (e.key === "-" || e.key === "_") cam.g.dist = clampDist(cam.g.dist / 0.85);
  });

  /* ---------------- time bar ---------------- */
  var playBtn = $("#play"), dateEl = $("#date");
  function togglePlay() { S.playing = !S.playing; syncTime(); }
  function syncTime() {
    playBtn.setAttribute("aria-label", S.playing ? "Pause" : "Play");
    playBtn.classList.toggle("is-playing", S.playing);
    document.querySelectorAll("[data-speed]").forEach(function (b) { b.setAttribute("aria-pressed", String(+b.dataset.speed === S.speed)); });
  }
  playBtn.addEventListener("click", togglePlay);
  var speedsEl = $("#speeds");
  SPEEDS.forEach(function (s, i) {
    var b = document.createElement("button"); b.type = "button"; b.dataset.speed = i; b.textContent = s.label;
    b.addEventListener("click", function () { S.speed = i; if (!S.playing) S.playing = true; syncTime(); });
    speedsEl.appendChild(b);
  });
  $("#now").addEventListener("click", function () { S.jd = PH.jdNow(); S.year = PH.NOW_YEAR; pathsDirty = true; syncGeometry(false); });
  $("#next").addEventListener("click", watchTransit);
  var lcPinned = false;
  $("#lc-toggle").addEventListener("click", function () {
    lcPinned = !lcPinned; this.setAttribute("aria-pressed", String(lcPinned));
    $("#lc").classList.toggle("lc-on", lcPinned || S.view === "earth");
  });

  /* ---------------- light-curve panel ---------------- */
  var lcCanvas = $("#lc-canvas"), lcNote = $("#lc-note"), lcCurve = null;
  (function buildCurve() {
    lcCurve = [];
    for (var i = 0; i <= 320; i++) { var hh = -4 + 8 * i / 320; lcCurve.push([hh, PH.transitFluxAt(D.inner.T0 + hh / 24)]); }
  })();
  function drawLC() {
    var w = lcCanvas.clientWidth, h = lcCanvas.clientHeight; if (!w) return;
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (lcCanvas.width !== Math.round(w * dpr)) { lcCanvas.width = Math.round(w * dpr); lcCanvas.height = Math.round(h * dpr); }
    var ctx = lcCanvas.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
    var f0 = 0.9855, f1 = 1.0025, padL = 34, padB = 14, padT = 4;
    function X(hh) { return padL + (hh + 4) / 8 * (w - padL - 4); }
    function Y(f) { return padT + (f1 - f) / (f1 - f0) * (h - padT - padB); }
    ctx.strokeStyle = "rgba(255,255,255,0.08)"; ctx.lineWidth = 1; ctx.fillStyle = "rgba(233,237,243,0.5)";
    ctx.font = "10px system-ui, sans-serif"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    [1.0, 0.99].forEach(function (f) { ctx.beginPath(); ctx.moveTo(padL, Y(f)); ctx.lineTo(w - 4, Y(f)); ctx.stroke(); ctx.fillText(f.toFixed(2), padL - 5, Y(f)); });
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    [-4, -2, 0, 2, 4].forEach(function (hh) { ctx.fillText((hh > 0 ? "+" : "") + hh + " h", X(hh), h - padB + 2); });
    ctx.strokeStyle = "rgba(255,214,160,0.9)"; ctx.lineWidth = 1.5; ctx.beginPath();
    lcCurve.forEach(function (p, i) { if (i) ctx.lineTo(X(p[0]), Y(p[1])); else ctx.moveTo(X(p[0]), Y(p[1])); }); ctx.stroke();
    var near = PH.nearestTransit(S.jd), dh = (S.jd - near) * 24;
    if (Math.abs(dh) <= 4) {
      var f = PH.transitFluxAt(S.jd);
      ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(X(dh), Y(f), 3.2, 0, Math.PI * 2); ctx.fill();
      lcNote.textContent = (f < 1 ? ((1 - f) * 100).toFixed(2) + "% dimmer" : "Out of transit") + " · " + (dh >= 0 ? "+" : "−") + Math.abs(dh).toFixed(1) + " h";
    } else {
      var nt = PH.nextTransit(S.jd), dd = nt - S.jd, days = Math.floor(dd), hrs = Math.floor((dd - days) * 24);
      lcNote.textContent = "Next transit in " + days + " d " + hrs + " h";
    }
  }

  /* ---------------- render loop ---------------- */
  // adaptive resolution: render fewer pixels when frames are slow (weak GPUs, 4K screens), more when there is room
  var res = { scale: 1, acc: 0, n: 0 };
  function adapt(dt) {
    res.acc += dt; res.n++;
    if (res.acc < 1.0) return;
    var ms = 1000 * res.acc / res.n; res.acc = 0; res.n = 0;
    if (ms > 24 && res.scale > 0.5) res.scale = Math.max(0.5, res.scale * 0.85);
    else if (ms < 13 && res.scale < 1) res.scale = Math.min(1, res.scale / 0.9);
  }
  function resize() {
    var dpr = Math.min(window.devicePixelRatio || 1, 2) * res.scale;
    var w = Math.max(1, Math.round(canvas.clientWidth * dpr)), h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    renderer.resize(w, h); S.dpr = dpr;
  }
  window.addEventListener("resize", resize);

  var last = performance.now(), wall = 0, frameNo = 0;
  function step(now) {
    var dt = Math.min(0.1, (now - last) / 1000); last = now; wall += REDUCED ? 0 : dt; frameNo++;
    if (S.playing) S.jd += SPEEDS[S.speed].d * dt;
    adapt(dt);
    resize();

    if (pathsDirty) { renderer.setPaths(PH.paths(orient, S.year, 720)); pathsDirty = false; }
    var st = PH.state(S.jd, orient, S.year); lastState = st;

    // camera easing
    var k = REDUCED ? 1 : 1 - Math.exp(-dt * 5.5);
    cam.yaw += (cam.g.yaw - cam.yaw) * k; cam.pitch += (cam.g.pitch - cam.pitch) * k;
    cam.dist = Math.exp(Math.log(cam.dist) + (Math.log(cam.g.dist) - Math.log(cam.dist)) * k);
    cam.fov = Math.exp(Math.log(cam.fov) + (Math.log(cam.g.fov) - Math.log(cam.fov)) * k);
    cam.offset = V.scale(cam.offset, 1 - k);
    // auto exposure: a close look at a faint M dwarf opens the 'aperture', as a camera would
    var expoGoal = 1;
    if ((cam.follow === "Ab" || cam.follow === "B") && cam.dist < STAR[cam.follow].R * STAR[cam.follow].scale * 40) expoGoal = 1.45 / STAR[cam.follow].emit * 0.62;
    cam.expo = Math.exp(Math.log(cam.expo) + (Math.log(expoGoal) - Math.log(cam.expo)) * (REDUCED ? 1 : 1 - Math.exp(-dt * 2.5)));
    var target = V.add(posOf(cam.follow, st), cam.offset);
    var cp = Math.cos(cam.pitch);
    var eye = V.add(target, V.scale([cp * Math.sin(cam.yaw), Math.sin(cam.pitch), cp * Math.cos(cam.yaw)], cam.dist));
    var view = M4.lookAt(eye, target, [0, 1, 0]);
    var aspect = canvas.clientWidth / Math.max(1, canvas.clientHeight);
    var near = Math.max(cam.dist * 0.02, 1e-6), far = cam.dist * 60 + 20;
    if (S.view === "earth" || cam.fov < 5 * C.DEG) { near = cam.dist * 0.4; far = cam.dist * 3; }
    var proj = M4.perspective(cam.fov, aspect, near, far);
    var projBg = M4.perspective(cam.fov, aspect, 0.1, 10);
    var viewProj = M4.mul(proj, view);
    var vr3 = M4.rot3(view), vr3T = T.gfx.m3transpose(vr3);

    var trueScale = S.view === "earth" || !S.enlarge;
    var stars = [], H = canvas.clientHeight;
    ["Aa", "Ab", "B"].forEach(function (key) {
      var s = STAR[key];
      s.scale += ((trueScale ? 1 : ENLARGE) - s.scale) * (REDUCED ? 1 : 1 - Math.exp(-dt * 4));
      var dSpin = Math.PI * 2 / s.spin * (S.playing ? SPEEDS[S.speed].d * dt : 0);
      s.spinAngle += Math.min(dSpin, 0.6 * dt);
      var axis = key === "B" ? orient.nOut : orient.nIn;
      var objRot = T.gfx.m3mul(T.gfx.m3axisAngle(axis, -s.spinAngle), vr3T);
      var vc = M4.xform(view, st[key]);
      stars.push({ key: key, vc: vc, r: s.R * s.scale, objRot: objRot, color: s.color, colorLimb: s.colorLimb, glowColor: s.glow,
        emit: s.emit, ld: s.ld, seed: s.seed, gran: s.gran, granAmp: s.granAmp, spots: s.spots, facul: s.facul, point: s.point, corona: s.corona });
      // screen position for labels and picking
      var depth = -vc[2];
      if (depth > 0) {
        var f = 1 / Math.tan(cam.fov / 2);
        var sx = (vc[0] / depth) * f / aspect, sy = (vc[1] / depth) * f;
        var rpx = s.R * s.scale / depth * f * H / 2;
        screen[key] = { x: (sx * 0.5 + 0.5) * canvas.clientWidth, y: (0.5 - sy * 0.5) * H, r: rpx, vis: Math.abs(sx) < 1.2 && Math.abs(sy) < 1.2 };
      } else screen[key] = { vis: false };
    });

    var inEarth = S.view === "earth";
    var lines = [
      { key: "B", offset: [0, 0, 0], color: [1.0, 0.62, 0.36], alpha: inEarth ? 0 : 0.55, phase: st.outerPhase, trail: 0.55, base: 0.16 },
      { key: "A", offset: [0, 0, 0], color: [0.85, 0.88, 1.0], alpha: inEarth ? 0 : 0.32, phase: st.outerPhase, trail: 0.55, base: 0.12 },
      { key: "Ab", offset: st.Acom, color: [1.0, 0.55, 0.42], alpha: inEarth ? 0.22 : 0.6, phase: st.innerPhase, trail: 0.6, base: 0.14 },
      { key: "Aa", offset: st.Acom, color: [1.0, 0.95, 0.85], alpha: inEarth ? 0 : 0.4, phase: st.innerPhase, trail: 0.6, base: 0.12 }
    ];
    lines = lines.filter(function (l) { return l.alpha > 0; });
    if (!inEarth) lines.push({ key: "earth", offset: st.Acom, color: [0.55, 0.75, 1.0], alpha: 0.28, mode: 1, length: earthLen() });

    renderer.render({
      view: view, proj: proj, projBg: projBg, viewProj: viewProj, fov: cam.fov, dpr: S.dpr, time: wall,
      stars: stars, lines: lines, exposure: cam.expo, bloomStrength: 0.4, bloomThreshold: 1.5
    });

    // labels
    ["Aa", "Ab", "B"].forEach(function (k) {
      var s = screen[k], el = labels[k];
      var show = s.vis && !inEarth && !(k === "Ab" && screen.Aa.vis && Math.hypot(screen.Aa.x - s.x, screen.Aa.y - s.y) < 14 && screen.Aa.r < 6);
      el.style.opacity = show ? "1" : "0";
      if (show) el.style.transform = "translate(" + Math.round(s.x + Math.max(s.r, 3) + 8) + "px," + Math.round(s.y - 8) + "px)";
    });
    var ep = V.add(st.Acom, [0, 0, earthLen()]), ev = M4.xform(view, ep);
    if (!inEarth && -ev[2] > 0) {
      var f2 = 1 / Math.tan(cam.fov / 2), ex = (ev[0] / -ev[2]) * f2 / aspect, ey = (ev[1] / -ev[2]) * f2;
      earthLbl.style.opacity = Math.abs(ex) < 1 && Math.abs(ey) < 1 ? "0.7" : "0";
      earthLbl.style.transform = "translate(" + Math.round((ex * 0.5 + 0.5) * canvas.clientWidth + 6) + "px," + Math.round((0.5 - ey * 0.5) * H - 8) + "px)";
    } else earthLbl.style.opacity = "0";

    if (frameNo % 2 === 0) {
      dateEl.textContent = PH.fmtUTC(S.jd) + " UTC";
      if ($("#lc").classList.contains("lc-on")) drawLC();
    }
  }
  function loop(now) { step(now); requestAnimationFrame(loop); }
  // timing of n frames rendered back to back (for checking performance; the GPU is drained after each frame)
  function bench(n) {
    var t0 = performance.now();
    var px = new Uint8Array(4), g = renderer.gl;
    for (var i = 0; i < n; i++) { step(last + 16.7); g.readPixels(0, 0, 1, 1, g.RGBA, g.UNSIGNED_BYTE, px); } // readPixels waits for the GPU
    return (performance.now() - t0) / n;
  }

  // start
  syncTime(); syncScaleBtn(); setView("system"); openCard("system");
  if (window.innerWidth < 720) closeCard();
  requestAnimationFrame(function (t) { last = t; loop(t); });
  T.app = { S: S, cam: cam, setView: setView, focus: focus, openCard: openCard, bench: bench }; // for checks in the console
})();
