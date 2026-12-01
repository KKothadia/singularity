// Singularity — General Relativistic Schwarzschild Black Hole Ray Tracer (WGSL)
// Implements 4th-order Runge-Kutta (RK4) null geodesic integration,
// adaptive step sizing, equatorial accretion disk with Keplerian Doppler beaming,
// gravitational redshift, and procedural FBM starfield for Einstein ring lensing.

struct Ray {
    pos: vec3<f32>,
    vel: vec3<f32>,
}

fn hash31(p: vec3<f32>) -> f32 {
    var p3 = fract(p * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);

    let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);

    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);

    return mix(nxy0, nxy1, u.z);
}

fn fbm3(p_in: vec3<f32>) -> f32 {
    var p = p_in;
    var val = 0.0;
    var amp = 0.5;
    for (var i = 0; i < 4; i++) {
        val += amp * noise3(p);
        p *= 2.03;
        amp *= 0.5;
    }
    return val;
}

// Exact Schwarzschild null geodesic acceleration in Cartesian coordinates (G = c = 1, rs = 2M):
//   a = -(3/2) * rs * (|x × v|^2 / r^5) * x
fn geodesicAccel(pos: vec3<f32>, vel: vec3<f32>, rs: f32) -> vec3<f32> {
    let r = length(pos);
    if (r < 0.0001) {
        return vec3<f32>(0.0);
    }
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

fn sampleStarfield(dir: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir);

    // Subtle galactic dust / nebula band via FBM
    let neb = fbm3(d * 3.5 + vec3<f32>(1.7, -0.8, 2.3));
    let band = exp(-abs(d.y + 0.15 * sin(d.x * 2.5)) * 4.0);
    var col = vec3<f32>(0.015, 0.02, 0.045) + band * neb * vec3<f32>(0.06, 0.075, 0.14);

    // Multi-layer crisp procedural stars
    let grid1 = floor(d * 140.0);
    let f1 = fract(d * 140.0) - 0.5;
    let r1 = hash31(grid1);
    if (r1 > 0.965) {
        let dist1 = length(f1);
        let intensity1 = smoothstep(0.32, 0.02, dist1) * ((r1 - 0.965) / 0.035);
        let starTint = mix(vec3<f32>(1.0, 0.85, 0.7), vec3<f32>(0.75, 0.88, 1.0), hash31(grid1 + 7.13));
        col += starTint * intensity1 * 1.6;
    }

    let grid2 = floor(d * 280.0);
    let f2 = fract(d * 280.0) - 0.5;
    let r2 = hash31(grid2 + 19.4);
    if (r2 > 0.975) {
        let dist2 = length(f2);
        let intensity2 = smoothstep(0.35, 0.03, dist2) * ((r2 - 0.975) / 0.025);
        col += vec3<f32>(0.85, 0.9, 1.0) * intensity2 * 0.9;
    }

    return col;
}

fn sampleAccretionDisk(
    hitPos: vec3<f32>,
    rayVel: vec3<f32>,
    rs: f32,
    rIn: f32,
    rOut: f32,
    diskBrightness: f32
) -> vec4<f32> {
    let r = length(hitPos.xz);
    if (r < rIn || r > rOut) {
        return vec4<f32>(0.0);
    }

    let u = (r - rIn) / max(rOut - rIn, 0.001);
    let radialProfile = smoothstep(0.0, 0.08, u) * pow(max(1.0 - u, 0.0), 1.6);

    // Keplerian angular velocity: omega = r^(-1.5), orbital speed beta = sqrt(M / r) = sqrt(0.5 * rs / r)
    let angle = atan2(hitPos.z, hitPos.x);
    let omega = pow(max(r / max(rs, 0.01), 1.0), -1.5);
    let spiralCoord = vec3<f32>(
        cos(angle + r * 1.4 - omega * 4.0) * 2.5,
        r * 1.6,
        sin(angle + r * 1.4 - omega * 4.0) * 2.5
    );
    let turbulence = 0.45 + 0.85 * fbm3(spiralCoord);

    // Relativistic Doppler beaming: I_obs = D^3 * I_em
    let tanDir = normalize(vec3<f32>(-hitPos.z, 0.0, hitPos.x));
    let beta = clamp(sqrt(0.5 * rs / max(r, rs * 1.01)), 0.0, 0.72);
    let gamma = 1.0 / sqrt(max(1.0 - beta * beta, 0.01));
    let rayDir = normalize(rayVel);
    let cosTheta = dot(-rayDir, tanDir);
    let doppler = 1.0 / (gamma * max(1.0 - beta * cosTheta, 0.15));
    let beaming = clamp(doppler * doppler * doppler, 0.12, 4.5);

    // Gravitational redshift near the event horizon
    let gravRedshift = sqrt(clamp(1.0 - rs / max(r, rs * 1.01), 0.05, 1.0));
    let tempShift = clamp(doppler * gravRedshift, 0.4, 2.0);

    // Blackbody-inspired color gradient from hot inner white-gold to cooler outer amber-red
    let hotColor = vec3<f32>(1.0, 0.94, 0.82);
    let midColor = vec3<f32>(1.0, 0.52, 0.14);
    let coolColor = vec3<f32>(0.65, 0.12, 0.03);
    var baseColor = mix(hotColor, midColor, smoothstep(0.0, 0.45, u));
    baseColor = mix(baseColor, coolColor, smoothstep(0.45, 1.0, u));

    // Apply Doppler color shift (blue-white when approaching, deeper red when receding)
    let shiftedColor = mix(
        baseColor * vec3<f32>(1.15, 0.65, 0.45),
        baseColor * vec3<f32>(0.9, 0.98, 1.2),
        clamp((tempShift - 0.5) / 1.2, 0.0, 1.0)
    );

    let emission = shiftedColor * radialProfile * turbulence * beaming * gravRedshift * diskBrightness;
    let alpha = clamp(radialProfile * turbulence * 0.92, 0.0, 0.96);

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
    diskBrightness: f32
) -> vec3<f32> {
    // Map UV [0, 1] to NDC [-1, 1] with aspect ratio correction
    let ndc = uvCoord * 2.0 - 1.0;
    let aspect = resolution.x / max(resolution.y, 1.0);

    let forward = normalize(cameraTarget - cameraPos);
    let right = normalize(cross(forward, cameraUp));
    let up = cross(right, forward);

    let fovScale = 0.75; // ~74 deg vertical FOV
    let rayDir = normalize(forward + right * (ndc.x * aspect * fovScale) + up * (ndc.y * fovScale));

    var ray: Ray;
    ray.pos = cameraPos;
    ray.vel = rayDir;

    let rs = 2.0 * mass;
    let rIn = 3.0 * rs;
    let rOut = 10.0 * rs;
    let stepsLimit = i32(clamp(maxSteps, 50.0, 1200.0));

    var accumColor = vec3<f32>(0.0);
    var accumAlpha = 0.0;
    var captured = false;

    for (var i = 0; i < stepsLimit; i++) {
        let r = length(ray.pos);

        // Event horizon capture
        if (r < rs) {
            captured = true;
            break;
        }

        // Escaped to asymptotic flat space
        if (r > 50.0) {
            break;
        }

        // Adaptive step size (Volume 7): h = 0.02 * length(ray.pos)
        let h = clamp(0.02 * r * stepScale, 0.015, 0.45);
        let prevPos = ray.pos;
        ray = rk4Step(ray, h, rs);

        // Check equatorial accretion disk crossing (y = 0 plane)
        if (prevPos.y * ray.pos.y <= 0.0 && abs(prevPos.y - ray.pos.y) > 0.00001) {
            let t = abs(prevPos.y) / (abs(prevPos.y) + abs(ray.pos.y));
            let hitPos = mix(prevPos, ray.pos, t);
            let diskSample = sampleAccretionDisk(hitPos, ray.vel, rs, rIn, rOut, diskBrightness);
            if (diskSample.a > 0.001) {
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
    }

    // ACES-like tone mapping + gamma correction
    finalColor = (finalColor * (2.51 * finalColor + 0.03)) / (finalColor * (2.43 * finalColor + 0.59) + 0.14);
    finalColor = pow(clamp(finalColor, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
    return finalColor;
}
