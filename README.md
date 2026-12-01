# Singularity — Real-Time General Relativistic Ray Tracer (WebGPU)

**Singularity** is a real-time, physically based **Schwarzschild black hole** ray tracing engine built with **WebGPU**, **WGSL**, **Three.js (`WebGPURenderer` + TSL)**, **TypeScript**, and **Tweakpane**, following the *Building Singularity (VR2)* engineering handbook.

Instead of rasterizing 3D meshes or faking gravitational lensing with post-processing, every pixel shoots a null geodesic ray through curved spacetime using a **4th-order Runge-Kutta (RK4)** integrator.

---

## General Relativity Physics

Singularity solves photon trajectories in geometric units ($G = c = 1$), where the Schwarzschild event horizon radius is:

$$r_s = 2M$$

### 1. Null Geodesics & RK4 Integration
Photons follow null geodesics governed by the Schwarzschild radial acceleration in Cartesian coordinates:

$$\frac{d^2\mathbf{x}}{d\lambda^2} = -\frac{3}{2} \, r_s \, \frac{|\mathbf{x} \times \mathbf{v}|^2}{r^5} \, \mathbf{x}$$

Both the CPU verification module ([`src/physics/math.ts`](src/physics/math.ts)) and the GPU raymarcher ([`src/shaders/main.wgsl`](src/shaders/main.wgsl)) integrate this equation using **4th-order Runge-Kutta (RK4)** with adaptive step sizing:

$$h = \text{clamp}(0.02 \cdot r \cdot \text{stepScale},\ 0.015,\ 0.45)$$

- **Event Horizon Capture:** Rays reaching $r < r_s$ are absorbed, forming the black hole shadow.
- **Asymptotic Escape:** Rays reaching $r > 50$ escape to flat space and sample the procedural starfield.
- **Numerical Validation (Volume 8):** Binary-searching the critical impact parameter $b_c$ in `src/physics/math.ts` yields **$2.5979 \, r_s$**, matching the analytical Schwarzschild shadow radius $\frac{3\sqrt{3}}{2} r_s \approx 2.5981 \, r_s$ within **0.005%**.

### 2. Accretion Disk & Relativistic Astrophysics
- **Equatorial Disk Intersection:** Rays crossing the $y = 0$ plane between $r_{\text{in}} = 3\,r_s$ (ISCO) and $r_{\text{out}} = 10\,r_s$ accumulate plasma emission, naturally producing primary and gravitationally lensed secondary disk images.
- **Keplerian Rotation:** Angular velocity follows $\omega \propto r^{-1.5}$ with orbital speed $\beta = \sqrt{M/r}$.
- **Relativistic Doppler Beaming:** Observed intensity scales as $I_{\text{obs}} = D^3 I_{\text{em}}$, making the approaching side noticeably brighter and bluer while dimming and reddening the receding side.
- **Gravitational Redshift:** Photon energy near the horizon is attenuated by $\sqrt{1 - r_s / r}$.
- **Einstein Ring Starfield:** Escaping rays sample a multi-layer procedural FBM nebula and starfield, bending background stars into an Einstein ring around the photon sphere.

---

## Project Structure

```text
├── index.html               # Full-viewport canvas host & page styling
├── package.json             # Vite, Three.js, Tweakpane, TypeScript scripts
├── tsconfig.json            # Strict TypeScript configuration
├── experiment_log.md        # Engineering & debugging log across Phases 1–4
└── src/
    ├── main.ts              # WebGPURenderer, OrbitControls, Tweakpane UI, fallback
    ├── physics/
    │   └── math.ts          # CPU RK4 geodesic solver & shadow-radius validator
    └── shaders/
        └── main.wgsl        # GPU RK4 raymarcher, accretion disk & starfield
```

---

## Setup & Running Locally

### Prerequisites
- **Node.js 20+** (tested on Node v24.18.0)
- A WebGPU-capable browser (**Google Chrome 113+** or **Microsoft Edge 113+**)

### Install & Develop
```bash
npm install
npm run dev
```

### Verify Physics, Types & Production Build
```bash
# Run CPU RK4 capture/escape & Volume 8 shadow-radius validation (~2.6 * rs)
node src/physics/math.ts

# Type-check TypeScript
npx tsc --noEmit

# Build production bundle to dist/
npm run build
```

To deploy, upload the generated `dist/` directory to **Vercel**, **Netlify**, or any static host.

---

## UI Controls & Navigation

### Camera (`OrbitControls`)
- **Left-click + drag:** Orbit around the black hole
- **Scroll wheel:** Zoom in/out (`2.5` to `45.0` units)
- **Right-click + drag:** Pan target

### Tweakpane Panel (`Singularity Controls`)
- **Black Hole Mass (`M`):** Adjusts $r_s = 2M$ (`0.1` – `5.0`, default `0.5`) and scales the accretion disk & shadow.
- **Disk Brightness:** Scales accretion disk emission (`0.0` – `4.0`, default `1.6`).
- **Max Steps:** Raymarching iteration cap (`100` – `800`, default `250` for integrated-GPU safety).
- **Adaptive Step Scale:** Multiplier for $h = 0.02 \cdot r$ (`0.25` – `2.5`, default `1.0`).
- **Render Scale:** Canvas pixel ratio (`0.5` – `1.5`, default `0.75` to prevent TDR timeouts on integrated GPUs).
- **Frame Rate & Shadow Radius:** Live FPS readout and theoretical shadow radius ($2.60 \, r_s$).
- **Reset Camera:** Restores the default orbital viewpoint.
