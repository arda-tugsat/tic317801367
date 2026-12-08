/* Parameters of TIC 317801367, taken from the paper (Tugsat 2026, Table 1, Table 3 and the sections named in `src`).
 * Every number shown in the interface comes from this file. Values marked `model: true` are not measured in the paper;
 * they are labelled as estimates where they are shown. */
(function () {
  "use strict";
  var T = (window.TIC = window.TIC || {});

  var J2017_5 = 2451545.0 + 17.5 * 365.25; // Gaia DR4 reference epoch (JD)

  T.data = {
    name: "TIC 317801367",
    paper: {
      title: "A Star Disguised as a Planet: Gaia DR4 Weighs the Jupiter-sized Transiting Companion of the Triple TIC 317801367",
      author: "Arda Tuğsat",
      year: 2026,
      pdf: "tic317801367.pdf" // copied next to index.html when the app is packaged
    },

    system: {
      gaiaId: "Gaia DR3/DR4 2991678303464551808",
      tmass: "2MASS J05564698−1714561",
      ra: "05:56:46.99", dec: "−17:14:56.2", constellation: "Lepus",
      distancePc: 741, distanceErr: 4, distanceLy: 2420,
      gMag: 13.09, bpRp: 0.70,
      gammaKms: 52.2, gammaErr: 0.9,
      massTotal: 1.25 + 0.102 + 0.263
    },

    // Aa: the F star
    Aa: {
      label: "Aa", kind: "F dwarf",
      teff: 6400, radius: 1.35, radiusErr: 0.07, mass: 1.25, massErr: 0.08,
      lum: 3.0, lumErr: 0.3, density: 0.71, mh: -0.13, age: "2.9 (1.5–5.0)",
      spType: "F5–F6 V",
      limbDarkening: [0.22, 0.31], // quadratic, TESS band (Section 3.3)
      spinPeriodDays: 6.8, spinModel: true // illustrative only
    },

    // Ab: the transiting star
    Ab: {
      label: "Ab", kind: "M dwarf (transiting)",
      teff: 2900, teffModel: true,
      radius: 0.145, radiusErr: 0.008, radiusRJ: 1.41, radiusRJErr: 0.08, radiusSys: "8%",
      massDyn: 0.102, massDynErr: 0.019, massDynMJ: 107,
      massComb: 0.112, massCombErr: 0.009,
      pStarUniform: "≥99.0%", pStarLeast: "≥95.7%",
      lightG: "0.01%",
      kms: 7.86, kmsErr: 1.32,
      limbDarkening: [0.45, 0.25] // illustrative
    },

    // B: the outer companion
    B: {
      label: "B", kind: "M dwarf (outer companion)",
      teff: 3400, teffModel: true,
      mass: 0.263, massErr: 0.012,
      radius: 0.27, radiusModel: true, // stellar-model radius for 0.26 Msun; not measured
      lightG: "0.10%",
      pBright: "0.9%",
      limbDarkening: [0.45, 0.25]
    },

    // Inner orbit (Aa-Ab): circular; Table 1 and Table 3
    inner: {
      P: 11.6245058, Perr: 0.0000114,
      T0: 2458475.81296, T0err: 0.00233,
      inc: 87.65, incMirror: 92.35, incErr: "+0.49/−0.36",
      a: 0.111, aErr: 0.002,
      k: 0.1074, b: 0.772, aR: 18.9, aRKepler: 17.7,
      depthPct: 1.15, depthPpm: "11 530", t14h: 3.74,
      eccNote: "not measured; 17%–38% probability of e > 0.2",
      gaiaTransit: "2017 November 11"
    },

    // Outer orbit (A-B): relative orbit of B about A. The astrometric fit returns Omega = 54.0 deg, omega(A) = 332.35 deg;
    // the velocities select the opposite node (Section 5.1), so Omega = 234.0 deg and omega(A) = 152.35 deg,
    // i.e. omega(B relative to A) = 332.35 deg. Periastron time: J2017.5 + 199.817 d (own fit).
    outer: {
      P: 790.4, Perr: 3.8, Pyr: 2.16,
      e: 0.055, eErr: 0.042,
      inc: 73.5, incErr: 1.3,
      Omega: 234.0,
      omegaRel: 332.35,
      Tp: J2017_5 + 199.817,
      a: 1.96, aErr: 0.04, aRatio: 17.7,
      a0mas: 0.432, a0Err: 0.010,
      dBIC: 344.7, nControls: 600
    },

    dynamics: {
      imutMin: 14.1, imutMinErr: 1.3, imutMirror: 18.8,
      nodeLo: 1130, nodeHi: 1410,
      fracLo: "13%", fracHi: "28%",
      seasonEnd: "2080–2280",
      stabMargin: 5.4,
      LoutJ: 0.92
    }
  };

  T.const = {
    AU_PER_RSUN: 0.00465047,
    DEG: Math.PI / 180,
    J2017_5: J2017_5
  };
})();
