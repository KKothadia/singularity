import './style.css';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { MeshBasicNodeMaterial, WebGPURenderer } from 'three/webgpu';
import { code, uniform, uv, vec3, wgslFn } from 'three/tsl';
import { Pane } from 'tweakpane';
import { sampleRayPath, validateShadowRadius } from './physics/math.ts';
import shaderSource from './shaders/main.wgsl?raw';

type PerformanceProfile = 'eco' | 'balanced' | 'reference';
type IntegratorChoice = 'rk4' | 'euler';

interface TweakpaneBinding {
  on(event: 'change', handler: () => void): TweakpaneBinding;
}

interface TweakpaneContainer {
  addFolder(params: { title: string; expanded?: boolean }): TweakpaneContainer;
  addBinding<T extends object, K extends keyof T>(
    obj: T,
    key: K,
    opts?: {
      label?: string;
      min?: number;
      max?: number;
      step?: number;
      readonly?: boolean;
      options?: Record<string, string>;
    }
  ): TweakpaneBinding;
  addButton(params: { title: string }): { on(event: 'click', handler: () => void): void };
  refresh?(): void;
  element?: HTMLElement;
}

interface SimulationParams {
  profile: PerformanceProfile;
  mass: number;
  diskBrightness: number;
  dopplerBeaming: boolean;
  integrator: IntegratorChoice;
  annotations: boolean;
  maxSteps: number;
  stepScale: number;
  renderScale: number;
}

const PROFILE_PRESETS: Record<PerformanceProfile, { renderScale: number; maxSteps: number }> = {
  eco: { renderScale: 0.5, maxSteps: 120 },
  balanced: { renderScale: 0.75, maxSteps: 220 },
  reference: { renderScale: 1.0, maxSteps: 450 },
};

const params: SimulationParams = {
  profile: 'balanced',
  mass: 0.5, // rs = 2 * M = 1.0
  diskBrightness: 1.65,
  dopplerBeaming: true,
  integrator: 'rk4',
  annotations: false,
  maxSteps: PROFILE_PRESETS.balanced.maxSteps,
  stepScale: 1.0,
  renderScale: PROFILE_PRESETS.balanced.renderScale,
};

function parseWgslEntry(source: string): { helpers: string; entry: string } {
  const marker = '// @entry';
  const idx = source.indexOf(marker);
  if (idx === -1) {
    return { helpers: '', entry: source };
  }
  return {
    helpers: source.slice(0, idx),
    entry: source.slice(idx + marker.length),
  };
}

function showWebGPUFallback(reason: string): void {
  const overlay = document.createElement('div');
  overlay.style.cssText = [
    'position: fixed',
    'inset: 0',
    'display: flex',
    'flex-direction: column',
    'align-items: center',
    'justify-content: center',
    'background: radial-gradient(circle at center, #0d1321 0%, #04050a 100%)',
    'color: #f1f5f9',
    'padding: 2rem',
    'text-align: center',
    'z-index: 9999',
  ].join(';');

  const title = document.createElement('h1');
  title.textContent = 'WebGPU Unavailable';
  title.style.cssText = 'margin: 0 0 0.75rem; font-size: 1.75rem; color: #38bdf8;';

  const msg = document.createElement('p');
  msg.textContent =
    'Singularity requires WebGPU (Chrome or Edge 113+ with hardware acceleration enabled) to run real-time General Relativistic ray tracing.';
  msg.style.cssText = 'max-width: 560px; line-height: 1.6; margin: 0 0 1rem; color: #cbd5e1; font-size: 1rem;';

  const detail = document.createElement('code');
  detail.textContent = reason;
  detail.style.cssText =
    'background: rgba(15,23,42,0.85); border: 1px solid rgba(248,113,113,0.45); padding: 0.6rem 1rem; border-radius: 6px; font-size: 0.9rem; color: #fca5a5;';

  overlay.append(title, msg, detail);
  document.body.appendChild(overlay);
}

function updateLiveEquations(el: HTMLElement | null): void {
  if (!el) return;
  const rs = 2 * params.mass;
  const rPhoton = 1.5 * rs;
  const shadow = 2.598 * rs;
  const solverLabel = params.integrator === 'rk4' ? 'RK4 (O(h⁴))' : 'Euler (O(h) — Drifts)';
  el.innerHTML = [
    `r<sub>s</sub> = 2GM/c² = 2M = <span class="eq-val">${rs.toFixed(2)}</span>`,
    `r<sub>ph</sub> = 1.5 r<sub>s</sub> = <span class="eq-val">${rPhoton.toFixed(2)}</span>  |  b<sub>c</sub> ≈ <span class="eq-val">${shadow.toFixed(2)}</span>`,
    `d²x/dλ² = -(3/2) r<sub>s</sub> (|x×v|² / r⁵) x`,
    `Solver: <span class="eq-val">${solverLabel}</span> | h = 0.02·r·<span class="eq-val">${params.stepScale.toFixed(2)}</span>`,
    `Doppler: <span class="eq-val">${params.dopplerBeaming ? 'ON (I_obs = D³·I_em)' : 'OFF (Symmetric)'}</span>`,
  ].join('<br/>');
}

function drawGeodesicMiniMap(
  canvas: HTMLCanvasElement | null,
  probeImpactFactor: number | null,
  probeReadout: HTMLElement | null
): void {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const rs = 2 * params.mass;
  const rPhoton = 1.5 * rs;
  const viewHalfHeight = Math.max(6.5 * rs, 5.0);
  const scale = (h * 0.44) / viewHalfHeight;
  const cx = w * 0.5;
  const cy = h * 0.5;

  const toScreen = (x: number, z: number): [number, number] => [cx + z * scale, cy - x * scale];

  // Subtle polar grid
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
  ctx.lineWidth = 1;
  for (const ringMul of [3, 6, 9]) {
    ctx.beginPath();
    ctx.arc(cx, cy, ringMul * rs * scale, 0, Math.PI * 2);
    ctx.stroke();
  }

  // 7 baseline sample light rays
  const impactFactors = [-5.2, -3.4, -2.2, 0.5, 2.2, 3.4, 5.2];
  for (const factor of impactFactors) {
    const b = factor * rs;
    const { points, outcome } = sampleRayPath(
      { x: b, y: 0, z: -12 * rs },
      { x: 0, y: 0, z: 1 },
      params.mass,
      360,
      params.stepScale
    );

    ctx.beginPath();
    for (let i = 0; i < points.length; i++) {
      const [sx, sy] = toScreen(points[i].x, points[i].z);
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.strokeStyle =
      outcome === 'captured' ? 'rgba(251, 146, 60, 0.55)' : 'rgba(56, 189, 248, 0.55)';
    ctx.lineWidth = 1.3;
    ctx.stroke();
  }

  // Interactive hovered probe ray
  if (probeImpactFactor !== null) {
    const b = probeImpactFactor * rs;
    const { points, outcome } = sampleRayPath(
      { x: b, y: 0, z: -12 * rs },
      { x: 0, y: 0, z: 1 },
      params.mass,
      480,
      params.stepScale
    );

    ctx.beginPath();
    for (let i = 0; i < points.length; i++) {
      const [sx, sy] = toScreen(points[i].x, points[i].z);
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.strokeStyle = outcome === 'captured' ? '#f87171' : '#fde047';
    ctx.lineWidth = 2.4;
    ctx.stroke();

    if (probeReadout) {
      const last = points[points.length - 1];
      const deflRad = Math.atan2(Math.abs(last.x - b), Math.max(last.z + 12 * rs, 0.001));
      const deflDeg = ((deflRad * 180) / Math.PI).toFixed(1);
      probeReadout.textContent =
        outcome === 'captured'
          ? `Probe b = ${Math.abs(probeImpactFactor).toFixed(2)} r_s (< 2.60 r_s) → CAPTURED by Event Horizon`
          : `Probe b = ${Math.abs(probeImpactFactor).toFixed(2)} r_s → ESCAPED (deflection ≈ ${deflDeg}°)`;
      probeReadout.style.color = outcome === 'captured' ? '#fca5a5' : '#fde047';
    }
  }

  // Photon sphere (1.5 * rs)
  ctx.save();
  ctx.setLineDash([4, 3]);
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.75)';
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.arc(cx, cy, rPhoton * scale, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();

  // Event horizon (rs)
  ctx.fillStyle = '#020308';
  ctx.strokeStyle = '#f87171';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.arc(cx, cy, Math.max(rs * scale, 3), 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
}

interface AnnotationAnchor {
  id: string;
  label: string;
  sub: string;
  worldPos: THREE.Vector3;
  offsetX: number;
  offsetY: number;
  amber?: boolean;
}

function updateAnnotationsOverlay(
  svg: SVGSVGElement | null,
  labelsRoot: HTMLElement | null,
  camera: THREE.PerspectiveCamera,
  controls: OrbitControls,
  mass: number
): void {
  if (!svg || !labelsRoot) return;
  const rs = 2 * mass;
  const w = window.innerWidth;
  const h = window.innerHeight;

  // Build camera basis matching the WGSL shader's fovScale = 0.75
  const forward = new THREE.Vector3().subVectors(controls.target, camera.position).normalize();
  const upVec = new THREE.Vector3(0, 1, 0).applyQuaternion(camera.quaternion).normalize();
  const right = new THREE.Vector3().crossVectors(forward, upVec).normalize();
  const up = new THREE.Vector3().crossVectors(right, forward).normalize();
  const aspect = w / Math.max(h, 1);
  const fovScale = 0.75;

  const projectPoint = (p: THREE.Vector3): [number, number] | null => {
    const rel = new THREE.Vector3().subVectors(p, camera.position);
    const zDepth = rel.dot(forward);
    if (zDepth <= 0.2) return null;
    const xNdc = rel.dot(right) / (zDepth * aspect * fovScale);
    const yNdc = rel.dot(up) / (zDepth * fovScale);
    return [(xNdc * 0.5 + 0.5) * w, (0.5 - yNdc * 0.5) * h];
  };

  const anchors: AnnotationAnchor[] = [
    {
      id: 'horizon',
      label: 'Event Horizon',
      sub: `r_s = ${rs.toFixed(2)}`,
      worldPos: new THREE.Vector3(0, 0, 0),
      offsetX: -155,
      offsetY: 115,
    },
    {
      id: 'shadow',
      label: 'Apparent Shadow',
      sub: `b_c ≈ ${(2.598 * rs).toFixed(2)} (2.6 r_s)`,
      worldPos: new THREE.Vector3(2.598 * rs, 0, 0),
      offsetX: 145,
      offsetY: 115,
    },
    {
      id: 'lensed',
      label: 'Lensed Secondary Disk',
      sub: 'Back of disk bent over shadow',
      worldPos: new THREE.Vector3(0, 2.75 * rs, 0),
      offsetX: 0,
      offsetY: -95,
    },
    {
      id: 'doppler',
      label: 'Doppler Boost (D³)',
      sub: 'Approaching plasma',
      worldPos: new THREE.Vector3(-4.8 * rs, 0, 0),
      offsetX: -120,
      offsetY: -105,
      amber: true,
    },
  ];

  svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
  let svgHtml = '';
  let labelsHtml = '';

  for (const a of anchors) {
    const pt = projectPoint(a.worldPos);
    if (!pt) continue;
    const [px, py] = pt;
    const lx = Math.max(95, Math.min(w - 95, px + a.offsetX));
    const ly = Math.max(85, Math.min(h - 60, py + a.offsetY));
    const stroke = a.amber ? 'rgba(251,191,36,0.75)' : 'rgba(56,189,248,0.75)';

    svgHtml += `<line x1="${px.toFixed(1)}" y1="${py.toFixed(1)}" x2="${lx.toFixed(1)}" y2="${ly.toFixed(1)}" stroke="${stroke}" stroke-width="1.3" stroke-dasharray="3 3" />`;
    svgHtml += `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="3.5" fill="${stroke}" />`;
    labelsHtml += `<div class="anno-badge${a.amber ? ' amber' : ''}" style="left:${lx.toFixed(1)}px;top:${ly.toFixed(1)}px"><strong>${a.label}</strong><br/>${a.sub}</div>`;
  }

  svg.innerHTML = svgHtml;
  labelsRoot.innerHTML = labelsHtml;
}

async function init() {
  if (!('gpu' in navigator)) {
    showWebGPUFallback('navigator.gpu is not supported in this browser.');
    return;
  }

  const canvas = document.createElement('canvas');
  document.body.appendChild(canvas);

  const renderer = new WebGPURenderer({ canvas, antialias: false });
  try {
    await renderer.init();
  } catch (err) {
    canvas.remove();
    const message = err instanceof Error ? err.message : String(err);
    showWebGPUFallback(`WebGPU initialization failed: ${message}`);
    return;
  }

  const applyRenderScale = (scale: number) => {
    const cappedDpr = Math.min(window.devicePixelRatio || 1, 1.0);
    renderer.setPixelRatio(cappedDpr * scale);
    renderer.setSize(window.innerWidth, window.innerHeight);
  };

  applyRenderScale(params.renderScale);

  const scene = new THREE.Scene();
  const quadCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

  const viewCamera = new THREE.PerspectiveCamera(
    60,
    window.innerWidth / window.innerHeight,
    0.1,
    1000
  );
  viewCamera.position.set(0, 2.2, 12.0);

  const controls = new OrbitControls(viewCamera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.minDistance = 2.5;
  controls.maxDistance = 45.0;
  controls.target.set(0, 0, 0);
  controls.update();

  const { helpers, entry } = parseWgslEntry(shaderSource);
  const traceBlackHoleFn = wgslFn(entry, helpers ? [code(helpers)] : []);

  const uCameraPos = uniform(viewCamera.position.clone());
  const uCameraTarget = uniform(controls.target.clone());
  const uCameraUp = uniform(new THREE.Vector3(0, 1, 0));
  const uResolution = uniform(new THREE.Vector2(window.innerWidth, window.innerHeight));
  const uMass = uniform(params.mass);
  const uMaxSteps = uniform(params.maxSteps);
  const uStepScale = uniform(params.stepScale);
  const uDiskBrightness = uniform(params.diskBrightness);
  const uTime = uniform(0);
  const uDoppler = uniform(params.dopplerBeaming ? 1.0 : 0.0);
  const uIntegrator = uniform(params.integrator === 'euler' ? 1.0 : 0.0);

  const material = new MeshBasicNodeMaterial();
  material.colorNode = traceBlackHoleFn({
    uvCoord: uv(),
    cameraPos: uCameraPos,
    cameraTarget: uCameraTarget,
    cameraUp: uCameraUp,
    resolution: uResolution,
    mass: uMass,
    maxSteps: uMaxSteps,
    stepScale: uStepScale,
    diskBrightness: uDiskBrightness,
    time: uTime,
    dopplerEnabled: uDoppler,
    integratorMode: uIntegrator,
  }) as unknown as ReturnType<typeof vec3>;

  const geometry = new THREE.PlaneGeometry(2, 2);
  const mesh = new THREE.Mesh(geometry, material);
  scene.add(mesh);

  // HUD DOM references
  const hudFps = document.getElementById('hud-fps');
  const hudMs = document.getElementById('hud-ms');
  const hudRays = document.getElementById('hud-rays');
  const hudRs = document.getElementById('hud-rs');
  const hudPhoton = document.getElementById('hud-photon');
  const hudDist = document.getElementById('hud-dist');
  const onboardingHint = document.getElementById('onboarding-hint');
  const showHudPill = document.getElementById('show-hud-pill');
  const annotationsSvg = document.getElementById('annotations-overlay') as SVGSVGElement | null;
  const annotationsLabels = document.getElementById('annotations-labels');

  // Fade onboarding hint after first interaction
  canvas.addEventListener(
    'pointerdown',
    () => {
      onboardingHint?.classList.add('fade-out');
    },
    { once: true }
  );

  // Collapsible Physics & Geodesics drawer (zero CPU overhead when closed)
  const drawerToggle = document.getElementById('physics-toggle');
  const drawerPanel = document.getElementById('physics-drawer');
  const equationsEl = document.getElementById('live-equations');
  const minimapCanvas = document.getElementById('geodesic-minimap') as HTMLCanvasElement | null;
  const probeReadout = document.getElementById('probe-readout');
  const verifyShadowBtn = document.getElementById('verify-shadow-btn');
  const shadowResultEl = document.getElementById('shadow-result');
  let isDrawerOpen = false;
  let probeImpactFactor: number | null = null;

  const refreshDrawerIfOpen = () => {
    if (!isDrawerOpen) return;
    updateLiveEquations(equationsEl);
    drawGeodesicMiniMap(minimapCanvas, probeImpactFactor, probeReadout);
  };

  drawerToggle?.addEventListener('click', () => {
    isDrawerOpen = !isDrawerOpen;
    if (drawerPanel) drawerPanel.hidden = !isDrawerOpen;
    drawerToggle.textContent = isDrawerOpen
      ? 'Physics & Geodesics [−]'
      : 'Physics & Geodesics [+]';
    drawerToggle.setAttribute('aria-expanded', String(isDrawerOpen));
    refreshDrawerIfOpen();
  });

  // Interactive hover ray probing on the 2D geodesic mini-map
  minimapCanvas?.addEventListener('mousemove', (ev) => {
    if (!isDrawerOpen) return;
    const rect = minimapCanvas.getBoundingClientRect();
    const yNorm = (ev.clientY - rect.top) / rect.height;
    const rs = 2 * params.mass;
    const viewHalfHeight = Math.max(6.5 * rs, 5.0);
    const xWorld = (0.5 - yNorm) * 2.0 * viewHalfHeight;
    probeImpactFactor = xWorld / rs;
    drawGeodesicMiniMap(minimapCanvas, probeImpactFactor, probeReadout);
  });

  minimapCanvas?.addEventListener('mouseleave', () => {
    probeImpactFactor = null;
    if (probeReadout) {
      probeReadout.textContent = 'Move cursor across canvas to probe a live geodesic ray.';
      probeReadout.style.color = '';
    }
    refreshDrawerIfOpen();
  });

  // In-browser Volume 8 Shadow Radius Validator
  verifyShadowBtn?.addEventListener('click', () => {
    const res = validateShadowRadius(params.mass);
    if (shadowResultEl) {
      shadowResultEl.textContent = `Measured: ${res.ratioToRs.toFixed(4)} r_s | Analytical: ${res.theoreticalRatio.toFixed(4)} r_s | Error: ${(res.relativeError * 100).toFixed(3)}% ✓`;
    }
  });

  const syncHudMetrics = () => {
    const rs = 2 * params.mass;
    if (hudRs) hudRs.textContent = rs.toFixed(2);
    if (hudPhoton) hudPhoton.textContent = (1.5 * rs).toFixed(2);
  };
  syncHudMetrics();

  // Top-right Tweakpane controls
  const pane = new Pane({ title: 'Observatory Controls' }) as unknown as TweakpaneContainer;

  let hudHidden = false;
  const toggleHudVisibility = () => {
    hudHidden = !hudHidden;
    document.querySelectorAll<HTMLElement>('.hud-element').forEach((el) => {
      el.style.display = hudHidden ? 'none' : '';
    });
    const paneEl = pane.element ?? (document.querySelector('.tp-dfwv') as HTMLElement | null);
    if (paneEl) paneEl.style.display = hudHidden ? 'none' : '';
    if (showHudPill) showHudPill.hidden = !hudHidden;
  };

  window.addEventListener('keydown', (e) => {
    if (e.key === 'h' || e.key === 'H') {
      toggleHudVisibility();
    }
  });
  showHudPill?.addEventListener('click', toggleHudVisibility);

  // Science & Physics Controls (Primary)
  const scienceFolder = pane.addFolder({ title: 'Astrophysics & Solver' });
  scienceFolder
    .addBinding(params, 'mass', { label: 'Mass (M)', min: 0.1, max: 5.0, step: 0.05 })
    .on('change', () => {
      syncHudMetrics();
      refreshDrawerIfOpen();
    });
  scienceFolder
    .addBinding(params, 'diskBrightness', {
      label: 'Disk Brightness',
      min: 0.0,
      max: 4.0,
      step: 0.05,
    })
    .on('change', refreshDrawerIfOpen);
  scienceFolder
    .addBinding(params, 'dopplerBeaming', { label: 'Doppler Beaming' })
    .on('change', refreshDrawerIfOpen);
  scienceFolder
    .addBinding(params, 'integrator', {
      label: 'Integrator',
      options: {
        'RK4 (Accurate)': 'rk4',
        'Euler (Drifts)': 'euler',
      },
    })
    .on('change', refreshDrawerIfOpen);
  scienceFolder
    .addBinding(params, 'annotations', { label: 'Annotations' })
    .on('change', () => {
      if (annotationsSvg) {
        annotationsSvg.style.display = params.annotations ? 'block' : 'none';
      }
      if (annotationsLabels) annotationsLabels.hidden = !params.annotations;
    });

  // Camera Presets & Capture
  const cameraFolder = pane.addFolder({ title: 'Camera & Capture' });
  const setCameraPreset = (x: number, y: number, z: number) => {
    viewCamera.position.set(x, y, z);
    controls.target.set(0, 0, 0);
    controls.update();
  };
  cameraFolder.addButton({ title: 'Edge-On Disk' }).on('click', () => {
    setCameraPreset(0, 0.35, 13.5);
  });
  cameraFolder.addButton({ title: 'Top-Down Shadow' }).on('click', () => {
    setCameraPreset(0, 15.0, 0.01);
  });
  cameraFolder.addButton({ title: 'Einstein Ring' }).on('click', () => {
    setCameraPreset(0, 1.4, 11.0);
  });
  cameraFolder.addButton({ title: 'Capture PNG' }).on('click', () => {
    renderer.render(scene, quadCamera);
    const link = document.createElement('a');
    link.download = `singularity-M${params.mass.toFixed(2)}.png`;
    link.href = canvas.toDataURL('image/png');
    link.click();
  });
  cameraFolder.addButton({ title: 'Hide HUD [H]' }).on('click', toggleHudVisibility);

  // Engine & GPU Diagnostics (Collapsed by default for clean hierarchy)
  const engineFolder = pane.addFolder({ title: 'Engine & GPU', expanded: false });
  engineFolder
    .addBinding(params, 'profile', {
      label: 'Profile',
      options: {
        'Eco (0.5× / 120)': 'eco',
        'Balanced (0.75× / 220)': 'balanced',
        'Reference (1.0× / 450)': 'reference',
      },
    })
    .on('change', () => {
      const preset = PROFILE_PRESETS[params.profile];
      params.renderScale = preset.renderScale;
      params.maxSteps = preset.maxSteps;
      applyRenderScale(params.renderScale);
      pane.refresh?.();
      refreshDrawerIfOpen();
    });
  engineFolder
    .addBinding(params, 'maxSteps', {
      label: 'Max Steps',
      min: 100,
      max: 800,
      step: 10,
    })
    .on('change', refreshDrawerIfOpen);
  engineFolder
    .addBinding(params, 'stepScale', {
      label: 'Step Scale',
      min: 0.25,
      max: 2.5,
      step: 0.05,
    })
    .on('change', refreshDrawerIfOpen);
  engineFolder
    .addBinding(params, 'renderScale', {
      label: 'Render Scale',
      min: 0.5,
      max: 1.0,
      step: 0.05,
    })
    .on('change', () => {
      applyRenderScale(params.renderScale);
    });

  window.addEventListener('resize', () => {
    applyRenderScale(params.renderScale);
    uResolution.value.set(window.innerWidth, window.innerHeight);
  });

  let frameCount = 0;
  let lastFpsTime = performance.now();
  const startTime = performance.now();

  function animate(now = performance.now()) {
    requestAnimationFrame(animate);
    controls.update();

    uCameraPos.value.copy(viewCamera.position);
    uCameraTarget.value.copy(controls.target);
    uCameraUp.value.set(0, 1, 0).applyQuaternion(viewCamera.quaternion);

    uMass.value = params.mass;
    uMaxSteps.value = params.maxSteps;
    uStepScale.value = params.stepScale;
    uDiskBrightness.value = params.diskBrightness;
    uTime.value = (now - startTime) * 0.001;
    uDoppler.value = params.dopplerBeaming ? 1.0 : 0.0;
    uIntegrator.value = params.integrator === 'euler' ? 1.0 : 0.0;

    renderer.render(scene, quadCamera);

    if (params.annotations) {
      updateAnnotationsOverlay(annotationsSvg, annotationsLabels, viewCamera, controls, params.mass);
    }

    frameCount++;
    if (now - lastFpsTime >= 400) {
      const elapsed = now - lastFpsTime;
      const fps = Math.round((frameCount * 1000) / elapsed);
      const frameMs = elapsed / Math.max(frameCount, 1);
      const raysPerSecM = (canvas.width * canvas.height * fps) / 1_000_000;

      if (hudFps) hudFps.textContent = String(fps);
      if (hudMs) hudMs.textContent = `${frameMs.toFixed(1)} ms`;
      if (hudRays) hudRays.textContent = `${raysPerSecM.toFixed(1)} M/s`;
      if (hudDist) hudDist.textContent = viewCamera.position.distanceTo(controls.target).toFixed(2);
      frameCount = 0;
      lastFpsTime = now;
    }
  }

  animate();
}

init();
