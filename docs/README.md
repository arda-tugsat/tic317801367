# TIC 317801367 in 3D

An interactive model of the hierarchical triple star TIC 317801367. It shows an F dwarf (Aa), a 0.10 solar-mass star (Ab) transiting it every 11.62 days, and an M dwarf (B) on a 790-day orbit. It runs in the browser with no installation and no network access.

## Run it

- Open `index.html` in a current browser (Chrome, Edge, Firefox or Safari). It needs WebGL 2.
- Or serve the folder, for example `python -m http.server 8000`, and open http://localhost:8000.

## What it shows

- **Positions.** Taken at the displayed date from the orbital elements of the paper:
  - inner orbit: P, T0 and i from Table 1 and Table 3, with a circular orbit;
  - outer orbit: P, e, i, the ascending node chosen by the velocities, ω and the periastron time of the astrometric fit.
- **Stars.** The radii are measured, except that of B, which is a stellar-model value for its mass. The colours follow the effective temperatures. Granulation, spots and the rotation of the stars are illustrations.
- **Light-curve panel.** Plots the paper's transit model (Table 3): radius ratio 0.1074, impact parameter 0.772 and a/R★ 18.9, with quadratic limb darkening of 0.22 and 0.31.
- **Geometry card.** The node of the inner orbit is not measured, so the card lets you vary it and shows the resulting mutual inclination (the paper's Eq. 9). It also shows the nodal period from the paper's Eq. 10.
- **Precession sketch.** Turns both orbits about the total angular momentum to show when transits occur. It is a quadrupole-order sketch with circular orbits, not the paper's three-body integrations. For the smallest tilt it gives a 1,134-year period, transits during 13% of each cycle, and the present season ending around 2100. The paper's integrations give 1,130–1,410 years, 13–28% and 2080–2280.

## Files

| File | Contents |
|---|---|
| `js/data.js` | Every number shown, with the section of the paper it comes from |
| `js/physics.js` | Kepler orbits, orientation, precession sketch, transit model, blackbody colours |
| `js/gl.js` | WebGL 2 renderer: ray-traced sphere impostors with procedural surfaces, glow, orbit trails, HDR bloom, ACES tone mapping |
| `js/app.js` | Camera, time, info cards, light-curve panel |

## Controls

| Key | Action |
|---|---|
| Space | Play or pause |
| 1, 2, 3 | System, inner pair and Earth views |
| Arrow keys | Rotate the view |
| + and − | Zoom |
| Esc | Close the card |

Drag to rotate and scroll or pinch to zoom. Click a star to open its card, and double-click it to fly to it. Animation starts paused when the system asks for reduced motion.

## Licence

Apache License 2.0 (see the repository's `LICENSE`).
