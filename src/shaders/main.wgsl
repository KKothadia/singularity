// Singularity — General Relativistic Schwarzschild Black Hole Ray Tracer (WGSL)
// Optimized for integrated GPUs:
// - Full 4th-order Runge-Kutta (RK4) null geodesic integration
// - Adaptive step sizing: h = 0.02 * r * stepScale
// - Fast single-pass 3D grid-hash starfield (no expensive multi-octave 3D FBM)
// - Cheap exponential photon-ring glow + animated swirling plasma accretion disk

struct Ray {
    pos: vec3<f32>,
    vel: vec3<f32>,
}

fn hash31(p: vec3<f32>) -> f32 {
    var p3 = fract(p * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// Fast 2D value noise for disk plasma rings (much cheaper than 3D FBM)
fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Exact Schwarzschild null geodesic acceleration in Cartesian coordinates (G = c = 1, rs = 2M):
//   a = -(3/2) * rs * (|x × v|^2 / r^5) * x
fn geodesicAccel(pos: vec3<f32>, vel: vec3<f32>, rs: f32) -> vec3<f32> {
    let r = max(length(pos), 0.0001);
    let L = cross(pos, vel);
    let L2 = dot(L, L);
    let r2 = r * r;
    let r5 = r2 * r2 * r;
    return (-1.5 * rs * L2 / r5) * pos;
}

fn rk4Step(ray: Ray, h: f32, rs: f32) -> Ray {
    let k1x = ray.vel;
    let k1v = geodesicAccel(ray.pos, ray.vel, rs);

    let p2 = ray.pos + k1x * (0.5 * h);
    let v2 = ray.vel + k1v * (0.5 * h);
    let k2x = v2;
    let k2v = geodesicAccel(p2, v2, rs);

    let p3 = ray.pos + k2x * (0.5 * h);
    let v3 = ray.vel + k2v * (0.5 * h);
    let k3x = v3;
    let k3v = geodesicAccel(p3, v3, rs);

    let p4 = ray.pos + k3x * h;
    let v4 = ray.vel + k3v * h;
    let k4x = v4;
    let k4v = geodesicAccel(p4, v4, rs);

    var next: Ray;
    next.pos = ray.pos + (k1x + 2.0 * k2x + 2.0 * k3x + k4x) * (h / 6.0);
    next.vel = ray.vel + (k1v + 2.0 * k2v + 2.0 * k3v + k4v) * (h / 6.0);
    return next;
}

fn eulerStep(ray: Ray, h: f32, rs: f32) -> Ray {
    let accel = geodesicAccel(ray.pos, ray.vel, rs);
    var next: Ray;
    next.vel = ray.vel + accel * h;
    next.pos = ray.pos + next.vel * h;
    return next;
}

// Fast single-pass 3D grid-hash starfield over a pitch-black cosmic void
fn sampleStarfield(dir: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir);
    var col = vec3<f32>(0.004, 0.005, 0.01);

    // Primary crisp stars (cool blue-white, pure white, warm gold)
    let p1 = d * 155.0;
    let g1 = floor(p1);
    let f1 = fract(p1) - 0.5;
    let r1 = hash31(g1);
    let mask1 = step(0.968, r1);
    let dist1 = length(f1);
    let star1 = smoothstep(0.28, 0.02, dist1) * ((r1 - 0.968) / 0.032) * mask1;

    let tintSeed = hash31(g1 + vec3<f32>(11.3, 5.7, 19.1));
    let coolBlue = vec3<f32>(0.72, 0.86, 1.0);
    let pureWhite = vec3<f32>(1.0, 0.99, 0.97);
    let warmGold = vec3<f32>(1.0, 0.82, 0.54);
    let tint1 = mix(mix(coolBlue, pureWhite, smoothstep(0.0, 0.55, tintSeed)), warmGold, smoothstep(0.55, 1.0, tintSeed));
    col += tint1 * star1 * 2.1;

    // Secondary finer star layer
    let p2 = d * 310.0 + vec3<f32>(17.4, -9.2, 4.8);
    let g2 = floor(p2);
    let f2 = fract(p2) - 0.5;
    let r2 = hash31(g2);
    let mask2 = step(0.978, r2);
    let star2 = smoothstep(0.30, 0.03, length(f2)) * ((r2 - 0.978) / 0.022) * mask2;
    col += mix(coolBlue, pureWhite, hash31(g2 + 3.1)) * star2 * 1.1;

    return col;
}

fn sampleAccretionDisk(
    hitPos: vec3<f32>,
    rayVel: vec3<f32>,
    rs: f32,
    rIn: f32,
    rOut: f32,
    diskBrightness: f32,
    time: f32,
    dopplerEnabled: f32
) -> vec4<f32> {
    let r = length(hitPos.xz);
    if (r < rIn || r > rOut) {
        return vec4<f32>(0.0);
    }

    let u = (r - rIn) / max(rOut - rIn, 0.001);
    let radialProfile = smoothstep(0.0, 0.07, u) * pow(max(1.0 - u, 0.0), 1.45);

    // Keplerian angular velocity: omega = r^(-1.5)
    let angle = atan2(hitPos.z, hitPos.x);
    let omega = pow(max(r / max(rs, 0.01), 1.0), -1.5);
    let swirlPhase = angle + r * 1.15 - time * (0.45 + omega * 2.6);

    // Swirling plasma rings + azimuthal shear
    let ringPattern = 0.68 + 0.32 * sin(r * 4.5 / max(rs, 0.1) - time * 0.9 + sin(swirlPhase) * 0.8);
    let plasmaNoise = noise2(vec2<f32>(cos(swirlPhase) * 3.0 + r * 0.9, sin(swirlPhase) * 3.0 + r * 0.9));
    let turbulence = (0.42 + 0.82 * plasmaNoise) * ringPattern;

    // Relativistic Doppler beaming: I_obs = D^3 * I_em
    let tanDir = normalize(vec3<f32>(-hitPos.z, 0.0, hitPos.x));
    let beta = clamp(sqrt(0.5 * rs / max(r, rs * 1.01)), 0.0, 0.72);
    let gamma = 1.0 / sqrt(max(1.0 - beta * beta, 0.01));
    let rayDir = normalize(rayVel);
    let cosTheta = dot(-rayDir, tanDir);
    let dopplerRaw = 1.0 / (gamma * max(1.0 - beta * cosTheta, 0.16));
    let doppler = mix(1.0, dopplerRaw, dopplerEnabled);
    let beaming = clamp(doppler * doppler * doppler, 0.12, 4.4);

    // Gravitational redshift near event horizon
    let gravRedshift = sqrt(clamp(1.0 - rs / max(r, rs * 1.01), 0.05, 1.0));
    let tempShift = clamp(doppler * gravRedshift, 0.4, 2.0);

    // Blackbody thermal gradient: white-hot inner edge -> golden amber -> deep crimson outer edge
    let whiteHot = vec3<f32>(1.0, 0.97, 0.90);
    let goldenAmber = vec3<f32>(1.0, 0.56, 0.14);
    let deepCrimson = vec3<f32>(0.55, 0.06, 0.02);
    var thermalColor = mix(whiteHot, goldenAmber, smoothstep(0.0, 0.42, u));
    thermalColor = mix(thermalColor, deepCrimson, smoothstep(0.42, 1.0, u));

    // Doppler color temperature shift
    let shiftedColor = mix(
        thermalColor * vec3<f32>(1.15, 0.62, 0.42),
        thermalColor * vec3<f32>(0.92, 0.98, 1.18),
        clamp((tempShift - 0.5) / 1.2, 0.0, 1.0)
    );

    let emission = shiftedColor * radialProfile * turbulence * beaming * gravRedshift * diskBrightness;
    let alpha = clamp(radialProfile * turbulence * 0.94, 0.0, 0.97);

    return vec4<f32>(emission, alpha);
}

// @entry
fn traceBlackHole(
    uvCoord: vec2<f32>,
    cameraPos: vec3<f32>,
    cameraTarget: vec3<f32>,
    cameraUp: vec3<f32>,
    resolution: vec2<f32>,
    mass: f32,
    maxSteps: f32,
    stepScale: f32,
    diskBrightness: f32,
    time: f32,
    dopplerEnabled: f32,
    integratorMode: f32
) -> vec3<f32> {
    let ndc = uvCoord * 2.0 - 1.0;
    let aspect = resolution.x / max(resolution.y, 1.0);

    let forward = normalize(cameraTarget - cameraPos);
    let right = normalize(cross(forward, cameraUp));
    let up = cross(right, forward);

    let fovScale = 0.75;
    let rayDir = normalize(forward + right * (ndc.x * aspect * fovScale) + up * (ndc.y * fovScale));

    var ray: Ray;
    ray.pos = cameraPos;
    ray.vel = rayDir;

    let rs = 2.0 * mass;
    let photonSphere = 1.5 * rs;
    let rIn = 3.0 * rs;
    let rOut = 10.0 * rs;
    let stepsLimit = i32(clamp(maxSteps, 50.0, 1200.0));

    var accumColor = vec3<f32>(0.0);
    var accumAlpha = 0.0;
    var captured = false;
    var minRadius = 1000.0;

    for (var i = 0; i < stepsLimit; i++) {
        let r = length(ray.pos);
        minRadius = min(minRadius, r);

        if (r < rs) {
            captured = true;
            break;
        }
        if (r > 50.0) {
            break;
        }

        // Adaptive step size (Volume 7): h = 0.02 * length(ray.pos)
        let h = clamp(0.02 * r * stepScale, 0.015, 0.45);
        let prevPos = ray.pos;
        if (integratorMode > 0.5) {
            ray = eulerStep(ray, h, rs);
        } else {
            ray = rk4Step(ray, h, rs);
        }

        // Check equatorial accretion disk crossing (y = 0 plane)
        if (prevPos.y * ray.pos.y <= 0.0) {
            let denom = abs(prevPos.y) + abs(ray.pos.y);
            if (denom > 0.00001) {
                let t = abs(prevPos.y) / denom;
                let hitPos = mix(prevPos, ray.pos, t);
                let diskSample = sampleAccretionDisk(hitPos, ray.vel, rs, rIn, rOut, diskBrightness, time, dopplerEnabled);
                accumColor += (1.0 - accumAlpha) * diskSample.rgb;
                accumAlpha += (1.0 - accumAlpha) * diskSample.a;
                if (accumAlpha > 0.98) {
                    break;
                }
            }
        }
    }

    var finalColor = accumColor;
    if (!captured) {
        let stars = sampleStarfield(ray.vel);
        finalColor += (1.0 - accumAlpha) * stars;

        // Cheap exponential photon-ring glow around r = 1.5 * rs so the Einstein ring stands out
        let ringDist = max(minRadius - photonSphere, 0.0);
        let photonGlow = exp(-ringDist * 4.5 / max(rs, 0.1)) * 0.28;
        finalColor += (1.0 - accumAlpha) * vec3<f32>(0.75, 0.88, 1.0) * photonGlow;
    }

    // ACES filmic tone mapping + gamma correction
    finalColor = (finalColor * (2.51 * finalColor + 0.03)) / (finalColor * (2.43 * finalColor + 0.59) + 0.14);
    finalColor = pow(clamp(finalColor, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
    return finalColor;
}
