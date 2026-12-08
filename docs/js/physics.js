/* Orbits, orientation, precession sketch, transit model and colours. No rendering here.
 * World frame (astronomical units): x = West on the sky, y = North, z = towards the observer, so a camera on +z looking
 * at the system sees the sky as from Earth (North up, East left). */
(function () {
  "use strict";
  var T = window.TIC;
  var D = T.data, C = T.const, DEG = C.DEG, TAU = Math.PI * 2;

  function mod(x, m) { return ((x % m) + m) % m; }

  function kepler(M, e) {
    var E = e < 0.8 ? M : Math.PI;
    for (var k = 0; k < 40; k++) {
      var dE = -(E - e * Math.sin(E) - M) / (1 - e * Math.cos(E));
      E += dE;
      if (Math.abs(dE) < 1e-13) break;
    }
    return E;
  }

  /* Position on the sky of a body on a relative orbit, from the argument of latitude u = omega + nu.
   * North = r (cos u cos Om - sin u sin Om cos i), East = r (cos u sin Om + sin u cos Om cos i),
   * z_away = r sin u sin i (positive = receding). */
  function skyPos(r, u, Om, inc) {
    var cu = Math.cos(u), su = Math.sin(u), cO = Math.cos(Om), sO = Math.sin(Om), ci = Math.cos(inc), si = Math.sin(inc);
    var north = r * (cu * cO - su * sO * ci);
    var east = r * (cu * sO + su * cO * ci);
    var zAway = r * su * si;
    return [-east, north, -zAway];
  }

  // vector helpers
  function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function scale(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function norm(a) { var l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
  // Rodrigues rotation of v about unit axis k by angle t
  function rotate(v, k, t) {
    var c = Math.cos(t), s = Math.sin(t), kv = cross(k, v), kd = dot(k, v);
    return [v[0] * c + kv[0] * s + k[0] * kd * (1 - c), v[1] * c + kv[1] * s + k[1] * kd * (1 - c), v[2] * c + kv[2] * s + k[2] * kd * (1 - c)];
  }

  var masses = { Aa: D.Aa.mass, Ab: D.Ab.massDyn, B: D.B.mass };
  masses.inner = masses.Aa + masses.Ab;
  masses.total = masses.inner + masses.B;

  /* Orientation: the outer orbit is fixed by the paper; the node of the inner orbit is unknown (dOmega), and the transit
   * allows i_in or 180 - i_in (mirror). Precession (quadrupole order, circular inner orbit) turns both orbits rigidly about
   * the total angular momentum J, which keeps the mutual inclination. */
  function orientation(cfg) {
    var Om = D.outer.Omega * DEG, io = D.outer.inc * DEG;
    var Omi = (D.outer.Omega + cfg.dOmega) * DEG, ii = (cfg.mirror ? D.inner.incMirror : D.inner.inc) * DEG;
    var nOut = norm(cross(skyPos(1, 0, Om, io), skyPos(1, Math.PI / 2, Om, io)));
    var nIn = norm(cross(skyPos(1, 0, Omi, ii), skyPos(1, Math.PI / 2, Omi, ii)));
    var muIn = masses.Aa * masses.Ab / masses.inner;
    var muOut = masses.inner * masses.B / masses.total;
    var Lin = muIn * Math.sqrt(masses.inner * D.inner.a);
    var Lout = muOut * Math.sqrt(masses.total * D.outer.a * (1 - D.outer.e * D.outer.e));
    var Jv = add(scale(nIn, Lin), scale(nOut, Lout));
    var J = norm(Jv);
    var cosMut = dot(nIn, nOut);
    var imut = Math.acos(Math.max(-1, Math.min(1, cosMut))) / DEG;
    // Eq. (10) of the paper: P_node = 4/3 (M_in+M_B)/M_B P_out^2/P (1-e_out^2)^{3/2} / cos i_mut * L_out/J   [days]
    var LoutJ = Lout / Math.hypot(Jv[0], Jv[1], Jv[2]);
    var pNodeYr = (4 / 3) * (masses.total / masses.B) * (D.outer.P * D.outer.P / D.inner.P) *
      Math.pow(1 - D.outer.e * D.outer.e, 1.5) / Math.max(Math.abs(cosMut), 1e-3) * LoutJ / 365.25;
    return { Om: Om, io: io, Omi: Omi, ii: ii, nOut: nOut, nIn: nIn, J: J, imut: imut, cosMut: cosMut,
      LoutJ: LoutJ, pNodeYr: pNodeYr, sense: cosMut >= 0 ? -1 : 1 };
  }

  var NOW_YEAR = 2026.94; // epoch of the measured geometry (December 2026)

  // rotation angle of the precession sketch for a given calendar year (nodal regression for prograde configurations)
  function precessAngle(o, year) { return o.sense * TAU * (year - NOW_YEAR) / o.pNodeYr; }

  // inner-orbit normal after precession, and the impact parameter it implies with the a/R* of the transit fit
  function impactAt(o, year) {
    var n = rotate(o.nIn, o.J, precessAngle(o, year));
    var cosi = Math.abs(n[2]);
    var b = D.inner.aR * cosi;
    return { b: b, transits: b < 1 + D.inner.k, inc: Math.acos(cosi) / DEG };
  }

  /* State of the three stars at Julian date jd (barycentric frame, AU). */
  function state(jd, o, year) {
    var phi = precessAngle(o, year);
    var outer = D.outer, inner = D.inner;
    var M = mod(TAU * (jd - outer.Tp) / outer.P, TAU);
    var E = kepler(M, outer.e);
    var nu = 2 * Math.atan2(Math.sqrt(1 + outer.e) * Math.sin(E / 2), Math.sqrt(1 - outer.e) * Math.cos(E / 2));
    var r = outer.a * (1 - outer.e * Math.cos(E));
    var rel = rotate(skyPos(r, outer.omegaRel * DEG + nu, o.Om, o.io), o.J, phi);
    var Acom = scale(rel, -masses.B / masses.total);
    var B = scale(rel, masses.inner / masses.total);
    var u = 1.5 * Math.PI + TAU * (jd - inner.T0) / inner.P; // u = 270 deg at mid-transit: Ab in front of Aa
    var ri = rotate(skyPos(inner.a, u, o.Omi, o.ii), o.J, phi);
    var Aa = add(Acom, scale(ri, -masses.Ab / masses.inner));
    var Ab = add(Acom, scale(ri, masses.Aa / masses.inner));
    return { Aa: Aa, Ab: Ab, B: B, Acom: Acom, outerPhase: M / TAU, innerPhase: mod(u / TAU, 1) };
  }

  /* Orbit paths for drawing: each vertex carries the orbital phase in [0,1) for the fading trail.
   * Returns Float32Arrays of (x, y, z, phase). The inner paths are relative to the inner centre of mass. */
  function paths(o, year, n) {
    var phi = precessAngle(o, year);
    var outer = D.outer, inner = D.inner;
    var N = n || 720;
    var pB = new Float32Array(N * 4), pA = new Float32Array(N * 4), pAb = new Float32Array(N * 4), pAa = new Float32Array(N * 4);
    for (var j = 0; j < N; j++) {
      var Mf = j / (N - 1), M = Mf * TAU;
      var E = kepler(M, outer.e);
      var nu = 2 * Math.atan2(Math.sqrt(1 + outer.e) * Math.sin(E / 2), Math.sqrt(1 - outer.e) * Math.cos(E / 2));
      var r = outer.a * (1 - outer.e * Math.cos(E));
      var rel = rotate(skyPos(r, outer.omegaRel * DEG + nu, o.Om, o.io), o.J, phi);
      var b = scale(rel, masses.inner / masses.total), a = scale(rel, -masses.B / masses.total);
      pB.set([b[0], b[1], b[2], Mf], j * 4);
      pA.set([a[0], a[1], a[2], Mf], j * 4);
      var uf = j / (N - 1), u = uf * TAU;
      var ri = rotate(skyPos(inner.a, u, o.Omi, o.ii), o.J, phi);
      var ab = scale(ri, masses.Aa / masses.inner), aa = scale(ri, -masses.Ab / masses.inner);
      pAb.set([ab[0], ab[1], ab[2], uf], j * 4);
      pAa.set([aa[0], aa[1], aa[2], uf], j * 4);
    }
    return { B: pB, A: pA, Ab: pAb, Aa: pAa, n: N };
  }

  /* Transit light curve of the paper's model (Table 3): quadratic limb darkening, circular orbit, numerical
   * integration over the disc of the transiting star. d = projected separation in stellar radii. */
  function occultedFlux(d, k, u1, u2) {
    if (d >= 1 + k) return 1;
    var Nr = 28, Nt = 56, sum = 0;
    for (var i = 0; i < Nr; i++) {
      var rr = k * (i + 0.5) / Nr, w = rr * (k / Nr) * (TAU / Nt);
      for (var j = 0; j < Nt; j++) {
        var th = TAU * (j + 0.5) / Nt;
        var px = d + rr * Math.cos(th), py = rr * Math.sin(th), q = px * px + py * py;
        if (q < 1) { var m = 1 - Math.sqrt(1 - q); sum += (1 - u1 * m - u2 * m * m) * w; }
      }
    }
    return 1 - sum / (Math.PI * (1 - u1 / 3 - u2 / 6));
  }

  function transitFluxAt(jd) {
    var inner = D.inner, ld = D.Aa.limbDarkening;
    var ph = TAU * (jd - inner.T0) / inner.P;
    if (Math.cos(ph) <= 0) return 1;
    var x = inner.aR * Math.sin(ph), y = inner.b * Math.cos(ph);
    return occultedFlux(Math.hypot(x, y), inner.k, ld[0], ld[1]);
  }

  function nextTransit(jd) {
    var n = Math.ceil((jd - D.inner.T0) / D.inner.P);
    return D.inner.T0 + n * D.inner.P;
  }
  function nearestTransit(jd) {
    var n = Math.round((jd - D.inner.T0) / D.inner.P);
    return D.inner.T0 + n * D.inner.P;
  }

  /* Blackbody colour in linear sRGB, normalised to a maximum of 1 (CIE 1931 functions from the multi-lobe fit of Wyman,
   * Sloan & Shirley 2013). */
  function bbColor(Tk) {
    function g(l, m, s1, s2) { var s = l < m ? s1 : s2; return Math.exp(-0.5 * Math.pow((l - m) / s, 2)); }
    var X = 0, Y = 0, Z = 0;
    for (var l = 380; l <= 780; l += 5) {
      var lm = l * 1e-9, B = 1 / (Math.pow(lm, 5) * (Math.exp(1.4388e-2 / (lm * Tk)) - 1));
      X += B * (1.056 * g(l, 599.8, 37.9, 31.0) + 0.362 * g(l, 442.0, 16.0, 26.7) - 0.065 * g(l, 501.1, 20.4, 26.2));
      Y += B * (0.821 * g(l, 568.8, 46.9, 40.5) + 0.286 * g(l, 530.9, 16.3, 31.1));
      Z += B * (1.217 * g(l, 437.0, 11.8, 36.0) + 0.681 * g(l, 459.0, 26.0, 13.8));
    }
    var r = 3.2406 * X - 1.5372 * Y - 0.4986 * Z, gg = -0.9689 * X + 1.8758 * Y + 0.0415 * Z, b = 0.0557 * X - 0.2040 * Y + 1.0570 * Z;
    var mx = Math.max(r, gg, b);
    return [Math.max(0, r / mx), Math.max(0, gg / mx), Math.max(0, b / mx)];
  }

  function jdNow() { return Date.now() / 86400000 + 2440587.5; }
  function jdToDate(jd) { return new Date((jd - 2440587.5) * 86400000); }
  function fmtUTC(jd) {
    var d = jdToDate(jd);
    function p(x) { return (x < 10 ? "0" : "") + x; }
    return d.getUTCFullYear() + "-" + p(d.getUTCMonth() + 1) + "-" + p(d.getUTCDate()) + " " + p(d.getUTCHours()) + ":" + p(d.getUTCMinutes());
  }
  function yearOf(jd) { return 2000 + (jd - 2451545.0) / 365.25; }

  T.phys = {
    masses: masses, orientation: orientation, state: state, paths: paths, impactAt: impactAt, NOW_YEAR: NOW_YEAR,
    occultedFlux: occultedFlux, transitFluxAt: transitFluxAt, nextTransit: nextTransit, nearestTransit: nearestTransit,
    bbColor: bbColor, jdNow: jdNow, fmtUTC: fmtUTC, yearOf: yearOf, kepler: kepler,
    v: { add: add, sub: sub, scale: scale, dot: dot, cross: cross, norm: norm, rotate: rotate }
  };
})();
