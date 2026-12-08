/* WebGL2 renderer: procedural star surfaces (ray-traced sphere impostors), glow, orbit trails, background stars,
 * HDR bloom and filmic tone mapping. No external libraries. */
(function () {
  "use strict";
  var T = window.TIC;

  /* ---------------- matrices (column-major) ---------------- */
  var M4 = {
    perspective: function (fovy, aspect, near, far) {
      var f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far), m = new Float32Array(16);
      m[0] = f / aspect; m[5] = f; m[10] = (far + near) * nf; m[11] = -1; m[14] = 2 * far * near * nf;
      return m;
    },
    lookAt: function (eye, target, up) {
      var z = T.phys.v.norm(T.phys.v.sub(eye, target));
      var x = T.phys.v.norm(T.phys.v.cross(up, z));
      var y = T.phys.v.cross(z, x);
      var m = new Float32Array(16);
      m[0] = x[0]; m[4] = x[1]; m[8] = x[2];
      m[1] = y[0]; m[5] = y[1]; m[9] = y[2];
      m[2] = z[0]; m[6] = z[1]; m[10] = z[2];
      m[12] = -(x[0] * eye[0] + x[1] * eye[1] + x[2] * eye[2]);
      m[13] = -(y[0] * eye[0] + y[1] * eye[1] + y[2] * eye[2]);
      m[14] = -(z[0] * eye[0] + z[1] * eye[1] + z[2] * eye[2]);
      m[15] = 1;
      return m;
    },
    mul: function (a, b) {
      var o = new Float32Array(16);
      for (var c = 0; c < 4; c++) for (var r = 0; r < 4; r++) {
        o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
      }
      return o;
    },
    xform: function (m, p) { // point -> view space (w = 1)
      return [m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12], m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]];
    },
    rot3: function (m) { // upper-left 3x3 of a view matrix (column-major mat3)
      return new Float32Array([m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]]);
    }
  };
  // mat3 helpers (column-major)
  function m3mul(a, b) {
    var o = new Float32Array(9);
    for (var c = 0; c < 3; c++) for (var r = 0; r < 3; r++) o[c * 3 + r] = a[r] * b[c * 3] + a[3 + r] * b[c * 3 + 1] + a[6 + r] * b[c * 3 + 2];
    return o;
  }
  function m3transpose(a) { return new Float32Array([a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]); }
  function m3axisAngle(k, t) { // rotation by angle t about unit axis k
    var c = Math.cos(t), s = Math.sin(t), C = 1 - c, x = k[0], y = k[1], z = k[2];
    return new Float32Array([c + x * x * C, y * x * C + z * s, z * x * C - y * s,
      x * y * C - z * s, c + y * y * C, z * y * C + x * s,
      x * z * C + y * s, y * z * C - x * s, c + z * z * C]);
  }

  /* ---------------- shaders ---------------- */
  var HDR = "#version 300 es\nprecision highp float;\n";

  var NOISE = [
    "vec3 hash33(vec3 p){",
    "  p = vec3(dot(p, vec3(127.1, 311.7, 74.7)), dot(p, vec3(269.5, 183.3, 246.1)), dot(p, vec3(113.5, 271.9, 124.6)));",
    "  return fract(sin(p) * 43758.5453123);",
    "}",
    "float gnoise(vec3 p){",
    "  vec3 i = floor(p), f = fract(p);",
    "  vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);",
    "  #define G(o) dot(hash33(i + o) * 2.0 - 1.0, f - o)",
    "  float n000 = G(vec3(0,0,0)), n100 = G(vec3(1,0,0)), n010 = G(vec3(0,1,0)), n110 = G(vec3(1,1,0));",
    "  float n001 = G(vec3(0,0,1)), n101 = G(vec3(1,0,1)), n011 = G(vec3(0,1,1)), n111 = G(vec3(1,1,1));",
    "  #undef G",
    "  return mix(mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y), mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y), u.z);",
    "}",
    "float fbm(vec3 p){",
    "  float a = 0.5, s = 0.0;",
    "  for (int i = 0; i < 5; i++){ s += a * gnoise(p); p = p * 2.03 + vec3(1.7, 9.2, 3.1); a *= 0.5; }",
    "  return s;",
    "}",
    "// cellular noise: distance to the nearest and second-nearest feature point, and a random value of the nearest cell",
    "vec3 worley(vec3 p, float t){",
    "  vec3 i = floor(p), f = fract(p); float d1 = 8.0, d2 = 8.0, id = 0.0;",
    "  for (int z = -1; z <= 1; z++) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++){",
    "    vec3 g = vec3(float(x), float(y), float(z));",
    "    vec3 h = hash33(i + g);",
    "    vec3 o = 0.5 + 0.36 * sin(t + 6.2831 * h);",
    "    vec3 r = g + o - f; float d = dot(r, r);",
    "    if (d < d1){ d2 = d1; d1 = d; id = h.x; } else if (d < d2){ d2 = d; }",
    "  }",
    "  return vec3(sqrt(d1), sqrt(d2), id);",
    "}"
  ].join("\n");

  var SRC = {};

  SRC.bgVS = HDR + [
    "layout(location=0) in vec3 aDir;",
    "layout(location=1) in vec4 aCol;",
    "uniform mat4 uViewRot; uniform mat4 uProj; uniform float uPx;",
    "out vec3 vCol;",
    "void main(){",
    "  vec4 p = uProj * (uViewRot * vec4(aDir, 0.0));",
    "  gl_Position = p.xyww;",
    "  gl_PointSize = aCol.a * uPx;",
    "  vCol = aCol.rgb;",
    "}"].join("\n");
  SRC.bgFS = HDR + [
    "in vec3 vCol; out vec4 o;",
    "void main(){",
    "  vec2 c = gl_PointCoord * 2.0 - 1.0; float r2 = dot(c, c);",
    "  if (r2 > 1.0) discard;",
    "  o = vec4(vCol * exp(-r2 * 4.0), 1.0);",
    "}"].join("\n");

  // sphere impostor: billboard in view space, ray-sphere intersection per fragment
  SRC.starVS = HDR + [
    "layout(location=0) in vec2 aCorner;",
    "uniform vec3 uCenter; uniform float uHalf; uniform mat4 uProj;",
    "out vec3 vPos;",
    "void main(){",
    "  vec3 p = uCenter + vec3(aCorner * uHalf, 0.0);",
    "  vPos = p;",
    "  gl_Position = uProj * vec4(p, 1.0);",
    "}"].join("\n");
  SRC.starFS = HDR + NOISE + "\n" + [
    "in vec3 vPos; out vec4 o;",
    "uniform vec3 uCenter; uniform float uRadius; uniform mat4 uProj; uniform mat3 uObjRot;",
    "uniform vec3 uColor; uniform vec3 uColorLimb; uniform float uEmit; uniform vec2 uLD;",
    "uniform float uTime; uniform float uSeed; uniform float uGranScale; uniform float uGranAmp; uniform float uSpots; uniform float uFacul;",
    "void main(){",
    "  vec3 rd = normalize(vPos);",
    "  float tc = dot(uCenter, rd);",
    "  float dc = length(cross(uCenter, rd));          // ray-centre distance without cancellation",
    "  float fw = max(fwidth(dc), 1e-12);",
    "  float alpha = clamp((uRadius - dc) / fw + 0.5, 0.0, 1.0);",
    "  if (alpha <= 0.0 || tc <= 0.0) discard;",
    "  float h = uRadius * uRadius - dc * dc;",
    "  float t = tc - sqrt(max(h, 0.0));",
    "  vec3 hit = rd * t;",
    "  vec3 n = normalize(hit - uCenter);",
    "  vec4 clip = uProj * vec4(hit, 1.0);",
    "  gl_FragDepth = clamp(clip.z / clip.w * 0.5 + 0.5, 0.0, 1.0);",
    "  float mu = clamp(dot(n, -rd), 0.0, 1.0);",
    "  vec3 p = uObjRot * n;",
    // granulation: two Worley layers, faded out where a cell is smaller than a pixel
    "  vec3 gp = p * uGranScale + uSeed;",
    "  float gAmt = 1.0 - smoothstep(0.18, 0.6, length(fwidth(gp)));",
    "  float gran = 1.0;",
    "  if (gAmt > 0.002){",
    "    vec3 q = gp + 0.45 * vec3(gnoise(gp * 0.45), gnoise(gp * 0.45 + 5.2), gnoise(gp * 0.45 + 9.7));  // organic cell shapes",
    "    vec3 w = worley(q, uTime * 0.35);",
    "    float lane = smoothstep(0.0, 0.34, w.y - w.x);",
    "    float centre = 1.0 - smoothstep(0.0, 0.95, w.x);",
    "    float g = mix(0.68, 1.0, lane) * (0.9 + 0.16 * centre) * (0.84 + 0.28 * w.z);",
    "    vec3 gp2 = q * 2.7 + 7.3;",
    "    float g2 = 1.0 - smoothstep(0.18, 0.6, length(fwidth(gp2)));",
    "    if (g2 > 0.002){ vec3 w2 = worley(gp2, uTime * 0.5); g *= mix(1.0, mix(0.86, 1.0, smoothstep(0.0, 0.3, w2.y - w2.x)), g2 * 0.6); }",
    "    gran = mix(1.0, g, gAmt * uGranAmp);",
    "  }",
    // large-scale structure, spots and faculae
    "  float sg = fbm(p * 2.2 + uSeed * 1.7);",
    "  float sp = fbm(p * 1.5 + vec3(uSeed * 3.1, 2.0, uSeed));",
    "  float umbra = smoothstep(0.17, 0.27, sp) * uSpots;",
    "  float pen = smoothstep(0.08, 0.18, sp) * uSpots;",
    "  float fac = smoothstep(0.10, 0.40, sg) * pow(1.0 - mu, 1.4) * uFacul;",
    "  float I = gran * (1.0 + 0.10 * sg) * (1.0 - 0.38 * pen) * (1.0 - 0.55 * umbra) * (1.0 + fac);",
    "  float m = 1.0 - mu;",
    "  float ld = max(1.0 - uLD.x * m - uLD.y * m * m, 0.0);",
    "  vec3 col = mix(uColorLimb, uColor, smoothstep(0.0, 0.75, mu));",
    "  o = vec4(col * I * ld * uEmit, alpha);",
    "}"].join("\n");

  // glow sprite drawn at the depth of the star's centre (its own disc hides the inner part)
  SRC.glowVS = HDR + [
    "layout(location=0) in vec2 aCorner;",
    "uniform vec3 uCenter; uniform float uHalf; uniform mat4 uProj;",
    "out vec2 vUv;",
    "void main(){",
    "  vUv = aCorner;",
    "  gl_Position = uProj * vec4(uCenter + vec3(aCorner * uHalf, 0.0), 1.0);",
    "}"].join("\n");
  SRC.glowFS = HDR + [
    "in vec2 vUv; out vec4 o;",
    "uniform vec3 uColor; uniform float uHalfPx; uniform float uRpx; uniform float uPoint; uniform float uCorona;",
    "void main(){",
    "  float r = length(vUv); if (r > 1.0) discard;",
    "  float rpx = r * uHalfPx;",
    "  float edge = smoothstep(1.0, 0.55, r);",
    "  float sig = max(1.1, 0.7 * uRpx);",
    "  float unres = 1.0 - smoothstep(1.5, 5.0, uRpx);          // 1 for a star smaller than a few pixels",
    "  float psf = exp(-0.5 * rpx * rpx / (sig * sig)) * unres;",
    "  float x = max(rpx - uRpx, 0.0);",
    "  float corona = exp(-x / (0.14 * uRpx + 1.0)) * step(0.0, rpx - uRpx * 0.98);",
    "  float wide = 1.0 / (1.0 + pow(rpx / (uRpx * 1.2 + 4.0), 2.0));",
    "  float I = uPoint * (psf * 3.0 + wide * 0.10 * unres) + uCorona * (corona * 0.16 + wide * 0.012);",
    "  o = vec4(uColor * I * edge, 1.0);",
    "}"].join("\n");

  SRC.lineVS = HDR + [
    "layout(location=0) in vec4 aPos;",
    "uniform mat4 uMVP; uniform vec3 uOffset;",
    "out float vPh;",
    "void main(){ vPh = aPos.w; gl_Position = uMVP * vec4(aPos.xyz + uOffset, 1.0); }"].join("\n");
  SRC.lineFS = HDR + [
    "in float vPh; out vec4 o;",
    "uniform vec3 uColor; uniform float uAlpha; uniform float uPhase; uniform float uTrail; uniform float uBase; uniform int uMode;",
    "void main(){",
    "  float a;",
    "  if (uMode == 1){ a = (1.0 - vPh) * uAlpha; }",
    "  else {",
    "    float d = fract(uPhase - vPh);",
    "    float trail = 1.0 - clamp(d / uTrail, 0.0, 1.0);",
    "    a = uAlpha * (uBase + (1.0 - uBase) * trail * trail);",
    "  }",
    "  o = vec4(uColor * a, a);",
    "}"].join("\n");

  SRC.quadVS = HDR + [
    "out vec2 vUv;",
    "void main(){ vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); vUv = p; gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }"].join("\n");
  SRC.downFS = HDR + [
    "in vec2 vUv; out vec4 o;",
    "uniform sampler2D uSrc; uniform vec2 uTexel; uniform int uFirst; uniform float uThreshold; uniform float uKnee;",
    "vec3 s(vec2 d){ return texture(uSrc, vUv + uTexel * d).rgb; }",
    "void main(){",
    "  vec3 a = s(vec2(-2, 2)), b = s(vec2(0, 2)), c = s(vec2(2, 2));",
    "  vec3 d = s(vec2(-2, 0)), e = s(vec2(0, 0)), f = s(vec2(2, 0));",
    "  vec3 g = s(vec2(-2, -2)), h = s(vec2(0, -2)), i = s(vec2(2, -2));",
    "  vec3 j = s(vec2(-1, 1)), k = s(vec2(1, 1)), l = s(vec2(-1, -1)), m = s(vec2(1, -1));",
    "  vec3 col = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;",
    "  if (uFirst == 1){",
    "    float br = max(col.r, max(col.g, col.b));",
    "    float soft = clamp(br - uThreshold + uKnee, 0.0, 2.0 * uKnee);",
    "    soft = soft * soft / (4.0 * uKnee + 1e-4);",
    "    col *= max(soft, br - uThreshold) / max(br, 1e-4);",
    "  }",
    "  o = vec4(col, 1.0);",
    "}"].join("\n");
  SRC.upFS = HDR + [
    "in vec2 vUv; out vec4 o;",
    "uniform sampler2D uSrc; uniform vec2 uTexel;",
    "vec3 s(vec2 d){ return texture(uSrc, vUv + uTexel * d).rgb; }",
    "void main(){",
    "  vec3 col = s(vec2(-1, 1)) + 2.0 * s(vec2(0, 1)) + s(vec2(1, 1)) + 2.0 * s(vec2(-1, 0)) + 4.0 * s(vec2(0, 0))",
    "    + 2.0 * s(vec2(1, 0)) + s(vec2(-1, -1)) + 2.0 * s(vec2(0, -1)) + s(vec2(1, -1));",
    "  o = vec4(col / 16.0, 1.0);",
    "}"].join("\n");
  SRC.compFS = HDR + [
    "in vec2 vUv; out vec4 o;",
    "uniform sampler2D uScene; uniform sampler2D uBloom; uniform float uExposure; uniform float uBloomStr; uniform vec2 uRes;",
    "vec3 aces(vec3 x){ return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }",
    "float hash(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }",
    "vec3 toSRGB(vec3 c){ return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }",
    "void main(){",
    "  vec3 hdr = texture(uScene, vUv).rgb + texture(uBloom, vUv).rgb * uBloomStr;",
    "  vec3 c = toSRGB(aces(hdr * uExposure));",
    "  vec2 q = vUv - 0.5; q.x *= uRes.x / uRes.y;",
    "  c *= mix(0.80, 1.0, smoothstep(1.05, 0.25, length(q)));",
    "  c += (hash(gl_FragCoord.xy) - 0.5) / 255.0;",
    "  o = vec4(c, 1.0);",
    "}"].join("\n");

  /* ---------------- GL helpers ---------------- */
  function compile(gl, type, src) {
    var s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error("shader: " + gl.getShaderInfoLog(s));
    return s;
  }
  function program(gl, vs, fs) {
    var p = gl.createProgram();
    gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error("link: " + gl.getProgramInfoLog(p));
    var u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (var i = 0; i < n; i++) { var info = gl.getActiveUniform(p, i); u[info.name] = gl.getUniformLocation(p, info.name); }
    return { p: p, u: u };
  }

  /* deterministic random numbers for the background */
  function rng(seed) { var s = seed >>> 0; return function () { s = (s + 0x6D2B79F5) >>> 0; var t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

  function Renderer(canvas) {
    var gl = canvas.getContext("webgl2", { antialias: false, alpha: false, depth: false, premultipliedAlpha: false, powerPreference: "high-performance" });
    if (!gl) throw new Error("WebGL2 is not available");
    this.gl = gl; this.canvas = canvas;
    this.floatOK = !!gl.getExtension("EXT_color_buffer_float");
    gl.getExtension("OES_texture_float_linear");
    this.fmt = this.floatOK ? gl.RGBA16F : gl.RGBA8;
    this.samples = Math.min(4, gl.getParameter(gl.MAX_SAMPLES) || 1);

    this.P = {
      bg: program(gl, SRC.bgVS, SRC.bgFS), star: program(gl, SRC.starVS, SRC.starFS), glow: program(gl, SRC.glowVS, SRC.glowFS),
      line: program(gl, SRC.lineVS, SRC.lineFS), down: program(gl, SRC.quadVS, SRC.downFS), up: program(gl, SRC.quadVS, SRC.upFS),
      comp: program(gl, SRC.quadVS, SRC.compFS)
    };

    // quad for billboards
    this.quadVAO = gl.createVertexArray(); gl.bindVertexArray(this.quadVAO);
    var qb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, qb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    this.emptyVAO = gl.createVertexArray();

    this.buildBackground();
    this.lineBufs = {};
    gl.bindVertexArray(null);
  }

  Renderer.prototype.buildBackground = function () {
    var gl = this.gl, R = rng(317801367), N = 9000, data = new Float32Array(N * 7);
    var gal = T.phys.v.norm([0.35, 0.62, -0.70]); // a band across the sky for texture (decorative)
    for (var i = 0; i < N; i++) {
      var z = R() * 2 - 1, ph = R() * Math.PI * 2, s = Math.sqrt(1 - z * z);
      var d = [s * Math.cos(ph), s * Math.sin(ph), z];
      if (i < N * 0.45) { // concentrate some stars towards the band
        var k = T.phys.v.dot(d, gal), pull = 0.75 * R();
        d = T.phys.v.norm(T.phys.v.sub(d, T.phys.v.scale(gal, k * pull)));
      }
      var u = R(), mag = Math.pow(u, 9);           // few bright, many faint
      var tK = 2600 + Math.pow(R(), 1.6) * 12000;
      var c = T.phys.bbColor(tK), lum = 0.025 + mag * 2.6, desat = 0.55;
      var size = 1.0 + mag * 3.2 + R() * 0.6;
      data.set([d[0], d[1], d[2], (c[0] * (1 - desat) + desat) * lum, (c[1] * (1 - desat) + desat) * lum, (c[2] * (1 - desat) + desat) * lum, size], i * 7);
    }
    this.bgVAO = gl.createVertexArray(); gl.bindVertexArray(this.bgVAO);
    var b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
    this.bgCount = N;
  };

  Renderer.prototype.setPaths = function (paths) {
    var gl = this.gl;
    var self = this;
    ["B", "A", "Ab", "Aa"].forEach(function (k) {
      var e = self.lineBufs[k];
      if (!e) {
        e = self.lineBufs[k] = { vao: gl.createVertexArray(), buf: gl.createBuffer() };
        gl.bindVertexArray(e.vao); gl.bindBuffer(gl.ARRAY_BUFFER, e.buf);
        gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 16, 0);
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, e.buf); gl.bufferData(gl.ARRAY_BUFFER, paths[k], gl.DYNAMIC_DRAW);
      e.n = paths.n;
    });
    if (!this.earthLine) {
      var el = this.earthLine = { vao: gl.createVertexArray(), buf: gl.createBuffer(), n: 2 };
      gl.bindVertexArray(el.vao); gl.bindBuffer(gl.ARRAY_BUFFER, el.buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 0, 0, 0, 0, 1, 1]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 16, 0);
    }
    gl.bindVertexArray(null);
  };

  function makeTex(gl, w, h, fmt) {
    var t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texStorage2D(gl.TEXTURE_2D, 1, fmt, w, h);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }

  Renderer.prototype.resize = function (w, h) {
    var gl = this.gl;
    if (this.w === w && this.h === h) return;
    this.w = w; this.h = h;
    this.canvas.width = w; this.canvas.height = h;
    // free old targets
    if (this.targets) {
      var o = this.targets;
      gl.deleteFramebuffer(o.msFB); gl.deleteRenderbuffer(o.msColor); gl.deleteRenderbuffer(o.msDepth);
      gl.deleteFramebuffer(o.resFB); gl.deleteTexture(o.resTex);
      o.mips.forEach(function (m) { gl.deleteFramebuffer(m.fb); gl.deleteTexture(m.tex); });
    }
    var t = this.targets = {};
    t.msFB = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, t.msFB);
    t.msColor = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, t.msColor);
    gl.renderbufferStorageMultisample(gl.RENDERBUFFER, this.samples, this.fmt, w, h);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, t.msColor);
    t.msDepth = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, t.msDepth);
    gl.renderbufferStorageMultisample(gl.RENDERBUFFER, this.samples, gl.DEPTH_COMPONENT24, w, h);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, t.msDepth);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error("multisample framebuffer incomplete");
    t.resTex = makeTex(gl, w, h, this.fmt);
    t.resFB = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, t.resFB);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t.resTex, 0);
    t.mips = [];
    var mw = w, mh = h;
    for (var i = 0; i < 6; i++) {
      mw = Math.max(1, mw >> 1); mh = Math.max(1, mh >> 1);
      var tex = makeTex(gl, mw, mh, this.fmt), fb = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      t.mips.push({ tex: tex, fb: fb, w: mw, h: mh });
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  };

  /* frame: { view, proj, fov, stars: [...], lines: [...], earth: {...}, time } */
  Renderer.prototype.render = function (f) {
    var gl = this.gl, t = this.targets, P = this.P, w = this.w, h = this.h;
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.msFB);
    gl.viewport(0, 0, w, h);
    gl.clearColor(0.0015, 0.0018, 0.0032, 1); gl.clearDepth(1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    // background stars
    gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
    gl.useProgram(P.bg.p);
    var vr = new Float32Array(f.view); vr[12] = vr[13] = vr[14] = 0;
    gl.uniformMatrix4fv(P.bg.u.uViewRot, false, vr);
    gl.uniformMatrix4fv(P.bg.u.uProj, false, f.projBg);
    gl.uniform1f(P.bg.u.uPx, f.dpr);
    gl.bindVertexArray(this.bgVAO); gl.drawArrays(gl.POINTS, 0, this.bgCount);

    // stars (opaque cores with antialiased edges), far to near
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(P.star.p); gl.bindVertexArray(this.quadVAO);
    var U = P.star.u;
    gl.uniformMatrix4fv(U.uProj, false, f.proj);
    gl.uniform1f(U.uTime, f.time);
    var stars = f.stars.slice().sort(function (a, b) { return a.vc[2] - b.vc[2]; });
    stars.forEach(function (s) {
      var dist = Math.hypot(s.vc[0], s.vc[1], s.vc[2]);
      if (s.vc[2] > -s.r * 1.02) return; // behind or around the camera
      var pad = 1.25 * dist / Math.sqrt(Math.max(dist * dist - s.r * s.r, 1e-30));
      gl.uniform3fv(U.uCenter, s.vc); gl.uniform1f(U.uRadius, s.r); gl.uniform1f(U.uHalf, s.r * Math.min(pad, 60));
      gl.uniformMatrix3fv(U.uObjRot, false, s.objRot);
      gl.uniform3fv(U.uColor, s.color); gl.uniform3fv(U.uColorLimb, s.colorLimb);
      gl.uniform1f(U.uEmit, s.emit); gl.uniform2fv(U.uLD, s.ld);
      gl.uniform1f(U.uSeed, s.seed); gl.uniform1f(U.uGranScale, s.gran); gl.uniform1f(U.uGranAmp, s.granAmp); gl.uniform1f(U.uSpots, s.spots); gl.uniform1f(U.uFacul, s.facul);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    });

    // orbit trails and the line of sight (depth-tested, not depth-writing)
    gl.depthMask(false); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(P.line.p); var L = P.line.u;
    gl.uniformMatrix4fv(L.uMVP, false, f.viewProj);
    var self = this;
    f.lines.forEach(function (ln) {
      var e = ln.key === "earth" ? self.earthLine : self.lineBufs[ln.key];
      if (!e) return;
      gl.uniform3fv(L.uOffset, ln.offset); gl.uniform3fv(L.uColor, ln.color);
      gl.uniform1f(L.uAlpha, ln.alpha); gl.uniform1f(L.uPhase, ln.phase || 0); gl.uniform1f(L.uTrail, ln.trail || 0.5);
      gl.uniform1f(L.uBase, ln.base || 0); gl.uniform1i(L.uMode, ln.mode || 0);
      if (ln.key === "earth") {
        gl.bindBuffer(gl.ARRAY_BUFFER, e.buf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, new Float32Array([0, 0, 0, 0, 0, 0, ln.length, 1]));
      }
      gl.bindVertexArray(e.vao); gl.drawArrays(gl.LINE_STRIP, 0, e.n);
    });

    // glows (additive)
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.useProgram(P.glow.p); gl.bindVertexArray(this.quadVAO); var G = P.glow.u;
    gl.uniformMatrix4fv(G.uProj, false, f.proj);
    f.stars.forEach(function (s) {
      if (s.vc[2] >= 0) return;
      var depth = -s.vc[2], pxWorld = 2 * depth * Math.tan(f.fov / 2) / h;
      var rpx = s.r / pxWorld;
      var halfPx = Math.max(rpx * 4.5, 26 * f.dpr), half = halfPx * pxWorld;
      gl.uniform3fv(G.uCenter, s.vc); gl.uniform1f(G.uHalf, half);
      gl.uniform3fv(G.uColor, s.glowColor); gl.uniform1f(G.uHalfPx, halfPx); gl.uniform1f(G.uRpx, rpx);
      gl.uniform1f(G.uPoint, s.point); gl.uniform1f(G.uCorona, s.corona);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    });
    gl.depthMask(true); gl.disable(gl.DEPTH_TEST);

    // resolve multisampling
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, t.msFB); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, t.resFB);
    gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.COLOR_BUFFER_BIT, gl.NEAREST);

    // bloom: downsample chain with a soft threshold, then tent upsampling added back up the chain
    gl.bindVertexArray(this.emptyVAO);
    gl.disable(gl.BLEND);
    gl.useProgram(P.down.p);
    var src = t.resTex, sw = w, sh = h;
    for (var i = 0; i < t.mips.length; i++) {
      var m = t.mips[i];
      gl.bindFramebuffer(gl.FRAMEBUFFER, m.fb); gl.viewport(0, 0, m.w, m.h);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, src);
      gl.uniform1i(P.down.u.uSrc, 0); gl.uniform2f(P.down.u.uTexel, 1 / sw, 1 / sh);
      gl.uniform1i(P.down.u.uFirst, i === 0 ? 1 : 0); gl.uniform1f(P.down.u.uThreshold, f.bloomThreshold); gl.uniform1f(P.down.u.uKnee, 0.5);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      src = m.tex; sw = m.w; sh = m.h;
    }
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
    gl.useProgram(P.up.p);
    for (var j = t.mips.length - 1; j > 0; j--) {
      var from = t.mips[j], to = t.mips[j - 1];
      gl.bindFramebuffer(gl.FRAMEBUFFER, to.fb); gl.viewport(0, 0, to.w, to.h);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, from.tex);
      gl.uniform1i(P.up.u.uSrc, 0); gl.uniform2f(P.up.u.uTexel, 1 / from.w, 1 / from.h);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.disable(gl.BLEND);

    // composite to the screen
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, w, h);
    gl.useProgram(P.comp.p);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t.resTex);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, t.mips[0].tex);
    gl.uniform1i(P.comp.u.uScene, 0); gl.uniform1i(P.comp.u.uBloom, 1);
    gl.uniform1f(P.comp.u.uExposure, f.exposure); gl.uniform1f(P.comp.u.uBloomStr, f.bloomStrength);
    gl.uniform2f(P.comp.u.uRes, w, h);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
  };

  T.gfx = { Renderer: Renderer, M4: M4, m3mul: m3mul, m3transpose: m3transpose, m3axisAngle: m3axisAngle };
})();
