# Singularity — Experiment & Engineering Log

Tracking implementation milestones, mathematical validation, and bugs resolved across Phases 1–4.

---

## Phase 1 (Volumes 0–3): Scaffolding & CPU RK4 Math
- **Scaffolded** Vite `vanilla-ts` project with `three@0.187.0`, `tweakpane@4.0.5`, and `@types/three`.
- **Implemented** `src/physics/math.ts` with 4th-order Runge-Kutta (RK4) integration for Schwarzschild null geodesics (`rs = 2M`, `a = -(3/2) * rs * (|x × v|^2 / r^5) * x`).
- **Bug Fixed:** `npx tsc --noEmit` flagged `process` in `src/physics/math.ts` because `tsconfig.json` only includes `vite/client` types. Resolved by reading `globalThis.process` safely without adding Node types to the browser build.
- **Verified:** `node src/physics/math.ts` passed capture (`r < rs`) and escape (`r > 50`) checks; `npx tsc --noEmit` and `npm run build` succeeded.

---

## Phase 2 (Volumes 4–5): WGSL Raymarching & Astrophysics
- **Implemented** `src/shaders/main.wgsl` with full RK4 geodesic stepping, adaptive step sizing (`h = clamp(0.02 * r * stepScale, 0.015, 0.45)`), equatorial `y = 0` accretion disk intersection, Keplerian rotation, relativistic Doppler beaming (`D^3`), gravitational redshift, ACES tone mapping, and a procedural FBM starfield for Einstein ring lensing.
- **Bug Fixed (TSL `wgslFn` Parsing):** Inspecting Three.js `WGSLNodeFunction` showed `parse()` requires the entry `fn` at the start of the string. Added a `// @entry` marker in `src/shaders/main.wgsl` and passed helper structs/functions via `includes: [code(helpers)]` to `wgslFn(...)` in `src/main.ts`.
- **Bug Fixed (TSL Return Type):** `wgslFn` returns an untyped `Node` in `@types/three`, which did not directly satisfy `MeshBasicNodeMaterial.colorNode`. Typed the node output cleanly as `ReturnType<typeof vec3>`.

---

## Phase 3 (Volumes 6–8): Interactive Controls, Fallback & Validation
- **Added** Three.js `OrbitControls` with damping, Tweakpane controls (`mass`, `diskBrightness`, `maxSteps`, `stepScale`, `renderScale`, live FPS, shadow radius readout, and `Reset Camera`), and a `try/catch` WebGPU availability overlay.
- **Configured** integrated-GPU-safe defaults: `maxSteps = 250`, `renderScale = 0.75`, adaptive step `0.02 * r`.
- **Bug Fixed (Tweakpane v4 Types):** `tweakpane@4.0.5` references `@tweakpane/core` in its `.d.ts` files without shipping it in `node_modules`, causing `addFolder`/`addBinding`/`addButton` type errors under TypeScript 7. Defined a strict `TweakpaneContainer` interface in `src/main.ts` to keep full type safety.
- **Volume 8 Numerical Validation:** Added `validateShadowRadius()` in `src/physics/math.ts` using binary search on impact parameter `b`. Measured shadow radius = **`2.5979 * rs`** vs theoretical **`2.5981 * rs`** (`0.005%` relative error).

---

## Phase 4 (Volume 9+): Production Build & Documentation
- **Cleaned** unused Vite template files and finalized `README.md` and `experiment_log.md`.
- **Verified** final `node src/physics/math.ts`, `npx tsc --noEmit`, and `npm run build` production bundle in `dist/`.
