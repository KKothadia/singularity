/**
 * CPU-side 4th-order Runge-Kutta (RK4) geodesic integrator for Schwarzschild spacetime.
 * Used to verify capture (r < rs) and escape (r > 50) conditions before porting to WGSL.
 */

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface RayState {
  pos: Vec3;
  vel: Vec3;
}

export type TraceOutcome = 'captured' | 'escaped' | 'max_steps';

export interface TraceResult {
  outcome: TraceOutcome;
  steps: number;
  finalPos: Vec3;
  finalVel: Vec3;
  minRadius: number;
}

function add(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z };
}

function scale(v: Vec3, s: number): Vec3 {
  return { x: v.x * s, y: v.y * s, z: v.z * s };
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

function dot(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

function length(v: Vec3): number {
  return Math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

/**
 * Exact Schwarzschild null geodesic acceleration in Cartesian coordinates (G = c = 1, rs = 2M):
 *   d^2 x / dλ^2 = - (3 / 2) * rs * (|x × v|^2 / r^5) * x
 * This reproduces the exact photon sphere at r = 1.5 * rs and shadow radius b_c = (3√3 / 2) * rs ≈ 2.598 * rs.
 */
export function geodesicAcceleration(pos: Vec3, vel: Vec3, rs: number): Vec3 {
  const r = length(pos);
  if (r < 1e-6) {
    return { x: 0, y: 0, z: 0 };
  }
  const L = cross(pos, vel);
  const L2 = dot(L, L);
  const factor = (-1.5 * rs * L2) / Math.pow(r, 5);
  return scale(pos, factor);
}

/**
 * Performs a single 4th-order Runge-Kutta (RK4) integration step for a photon ray.
 */
export function rk4Step(ray: RayState, h: number, rs: number): RayState {
  const k1x = ray.vel;
  const k1v = geodesicAcceleration(ray.pos, ray.vel, rs);

  const p2 = add(ray.pos, scale(k1x, 0.5 * h));
  const v2 = add(ray.vel, scale(k1v, 0.5 * h));
  const k2x = v2;
  const k2v = geodesicAcceleration(p2, v2, rs);

  const p3 = add(ray.pos, scale(k2x, 0.5 * h));
  const v3 = add(ray.vel, scale(k2v, 0.5 * h));
  const k3x = v3;
  const k3v = geodesicAcceleration(p3, v3, rs);

  const p4 = add(ray.pos, scale(k3x, h));
  const v4 = add(ray.vel, scale(k3v, h));
  const k4x = v4;
  const k4v = geodesicAcceleration(p4, v4, rs);

  const nextPos = add(
    ray.pos,
    scale(
      add(add(k1x, scale(k2x, 2)), add(scale(k3x, 2), k4x)),
      h / 6
    )
  );

  const nextVel = add(
    ray.vel,
    scale(
      add(add(k1v, scale(k2v, 2)), add(scale(k3v, 2), k4v)),
      h / 6
    )
  );

  return { pos: nextPos, vel: nextVel };
}

/**
 * Traces a ray from an initial state until capture (r < rs), escape (r > 50), or maxSteps.
 */
export function traceRay(
  initialPos: Vec3,
  initialVel: Vec3,
  mass = 0.5,
  maxSteps = 2000,
  baseStep = 0.05
): TraceResult {
  const rs = 2 * mass;
  let ray: RayState = { pos: { ...initialPos }, vel: { ...initialVel } };
  let minRadius = length(ray.pos);

  for (let i = 0; i < maxSteps; i++) {
    const r = length(ray.pos);
    if (r < minRadius) minRadius = r;

    if (r < rs) {
      return { outcome: 'captured', steps: i, finalPos: ray.pos, finalVel: ray.vel, minRadius };
    }
    if (r > 50) {
      return { outcome: 'escaped', steps: i, finalPos: ray.pos, finalVel: ray.vel, minRadius };
    }

    const h = Math.max(0.01, Math.min(0.5, 0.02 * r * (baseStep / 0.05)));
    ray = rk4Step(ray, h, rs);
  }

  return { outcome: 'max_steps', steps: maxSteps, finalPos: ray.pos, finalVel: ray.vel, minRadius };
}

/**
 * Integrates a ray and records its 3D trajectory points for 2D geodesic visualization.
 */
export function sampleRayPath(
  initialPos: Vec3,
  initialVel: Vec3,
  mass = 0.5,
  maxSteps = 450,
  stepScale = 1.0
): { points: Vec3[]; outcome: TraceOutcome } {
  const rs = 2 * mass;
  let ray: RayState = { pos: { ...initialPos }, vel: { ...initialVel } };
  const points: Vec3[] = [{ ...ray.pos }];

  for (let i = 0; i < maxSteps; i++) {
    const r = length(ray.pos);
    if (r < rs) {
      return { points, outcome: 'captured' };
    }
    if (r > 22 * Math.max(rs, 0.5)) {
      return { points, outcome: 'escaped' };
    }

    const h = Math.max(0.015, Math.min(0.45, 0.02 * r * stepScale));
    ray = rk4Step(ray, h, rs);
    points.push({ ...ray.pos });
  }

  return { points, outcome: 'max_steps' };
}

/**
 * Numerically measures the Schwarzschild black hole shadow radius (critical impact parameter b_c)
 * via binary search, verifying Volume 8's analytical prediction: b_c ≈ (3√3 / 2) * rs ≈ 2.598 * rs.
 */
export function validateShadowRadius(mass = 0.5): {
  measuredImpactParam: number;
  ratioToRs: number;
  theoreticalRatio: number;
  relativeError: number;
} {
  const rs = 2 * mass;
  let low = rs;
  let high = 4.0 * rs;

  for (let iter = 0; iter < 32; iter++) {
    const mid = 0.5 * (low + high);
    const res = traceRay({ x: mid, y: 0, z: 40 * rs }, { x: 0, y: 0, z: -1 }, mass, 4000, 0.03);
    if (res.outcome === 'captured') {
      low = mid;
    } else {
      high = mid;
    }
  }

  const measuredImpactParam = 0.5 * (low + high);
  const ratioToRs = measuredImpactParam / rs;
  const theoreticalRatio = (3 * Math.sqrt(3)) / 2; // ≈ 2.598076
  const relativeError = Math.abs(ratioToRs - theoreticalRatio) / theoreticalRatio;

  return { measuredImpactParam, ratioToRs, theoreticalRatio, relativeError };
}

// Run verification when executed directly via Node.js
const proc = (globalThis as Record<string, unknown>).process as
  | { argv?: string[]; exit?: (code: number) => void }
  | undefined;
const isMain = Boolean(proc?.argv?.[1]?.endsWith('math.ts'));
if (isMain) {
  const mass = 0.5; // rs = 2 * 0.5 = 1.0
  const rs = 2 * mass;

  console.log(`=== Singularity CPU RK4 Geodesic Verification (M=${mass}, rs=${rs}) ===`);

  // Test 1: Direct radial impact -> must be captured (r < rs)
  const capturedRay = traceRay({ x: 0.5, y: 0, z: 10 }, { x: 0, y: 0, z: -1 }, mass);
  console.log('Test 1 (b=0.5*rs, inside shadow):', capturedRay.outcome, 'steps:', capturedRay.steps, 'minR:', capturedRay.minRadius.toFixed(4));

  // Test 2: Just inside critical impact parameter b_c ≈ 2.598 * rs
  const nearCapture = traceRay({ x: 2.55, y: 0, z: 20 }, { x: 0, y: 0, z: -1 }, mass);
  console.log('Test 2 (b=2.55*rs, just inside 2.598*rs):', nearCapture.outcome, 'steps:', nearCapture.steps, 'minR:', nearCapture.minRadius.toFixed(4));

  // Test 3: Just outside critical impact parameter b_c ≈ 2.598 * rs -> must escape (r > 50)
  const nearEscape = traceRay({ x: 2.65, y: 0, z: 20 }, { x: 0, y: 0, z: -1 }, mass);
  console.log('Test 3 (b=2.65*rs, just outside 2.598*rs):', nearEscape.outcome, 'steps:', nearEscape.steps, 'minR:', nearEscape.minRadius.toFixed(4));

  // Test 4: Far ray -> must escape cleanly
  const farRay = traceRay({ x: 6.0, y: 0, z: 15 }, { x: 0, y: 0, z: -1 }, mass);
  console.log('Test 4 (b=6.0*rs, weak lensing):', farRay.outcome, 'steps:', farRay.steps, 'finalPos:', farRay.finalPos);

  if (capturedRay.outcome !== 'captured' || nearCapture.outcome !== 'captured' || nearEscape.outcome !== 'escaped' || farRay.outcome !== 'escaped') {
    console.error('VERIFICATION FAILED!');
    proc?.exit?.(1);
  }

  const shadow = validateShadowRadius(mass);
  console.log(
    `Volume 8 Shadow Radius Check: measured=${shadow.ratioToRs.toFixed(4)}*rs, theoretical=${shadow.theoreticalRatio.toFixed(4)}*rs, relErr=${(shadow.relativeError * 100).toFixed(3)}%`
  );
  if (shadow.ratioToRs < 2.55 || shadow.ratioToRs > 2.65) {
    console.error('SHADOW RADIUS VALIDATION FAILED!');
    proc?.exit?.(1);
  }

  console.log('All CPU RK4 geodesic capture/escape & shadow-radius checks PASSED!');
}
