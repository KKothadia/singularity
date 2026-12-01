import './style.css';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { MeshBasicNodeMaterial, WebGPURenderer } from 'three/webgpu';
import { code, uniform, uv, vec3, wgslFn } from 'three/tsl';
import { Pane } from 'tweakpane';
import { sampleRayPath } from './physics/math.ts';
import shaderSource from './shaders/main.wgsl?raw';

type PerformanceProfile = 'potato' | 'laptop' | 'ultra';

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
}

interface SimulationParams {
  profile: PerformanceProfile;
  mass: number;
  maxSteps: number;
  stepScale: number;
  diskBrightness: number;
  renderScale: number;
}

const PROFILE_PRESETS: Record<PerformanceProfile, { renderScale: number; maxSteps: number }> = {
  potato: { renderScale: 0.5, maxSteps: 120 },
  laptop: { renderScale: 0.75, maxSteps: 220 },
  ultra: { renderScale: 1.0, maxSteps: 450 },
};

const params: SimulationParams = {
  profile: 'laptop',
  mass: 0.5, // rs = 2 * M = 1.0
  maxSteps: PROFILE_PRESETS.laptop.maxSteps,
  stepScale: 1.0, // Adaptive h = 0.02 * r * stepScale
  diskBrightness: 1.65,
  renderScale: PROFILE_PRESETS.laptop.renderScale,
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
    'color: #e2e8f0',
    'padding: 2rem',
    'text-align: center',
    'z-index: 9999',
  ].join(';');

  const title = document.createElement('h1');
  title.textContent = 'WebGPU Unavailable';
  title.style.cssText = 'margin: 0 0 0.75rem; font-size: 1.6rem; color: #38bdf8;';

  const msg = document.createElement('p');
  msg.textContent =
    'Singularity requires WebGPU (Chrome or Edge 113+ with hardware acceleration enabled) to run real-time General Relativistic ray tracing.';
  msg.style.cssText = 'max-width: 540px; line-height: 1.6; margin: 0 0 1rem; color: #94a3b8;';

  const detail = document.createElement('code');
  detail.textContent = reason;
  detail.style.cssText =
    'background: rgba(15,23,42,0.85); border: 1px solid rgba(248,113,113,0.4); padding: 0.5rem 0.9rem; border-radius: 6px; font-size: 0.85rem; color: #f87171;';

  overlay.append(title, msg, detail);
  document.body.appendChild(overlay);
}

function updateLiveEquations(el: HTMLElement | null): void {
  if (!el) return;
  const rs = 2 * params.mass;
  const rPhoton = 1.5 * rs;
  const shadow = 2.598 * rs;
  el.innerHTML = [
    `r<sub>s</sub> = 2GM/c² = 2M = <span class="eq-val">${rs.toFixed(2)}</span>`,
    `r<sub>ph</sub> = 1.5 r<sub>s</sub> = <span class="eq-val">${rPhoton.toFixed(2)}</span> | b<sub>c</sub> ≈ <span class="eq-val">${shadow.toFixed(2)}</span>`,
    `d²x/dλ² = -(3/2) r<sub>s</sub> (|x×v|² / r⁵) x`,
    `RK4 step: h = 0.02·r·<span class="eq-val">${params.stepScale.toFixed(2)}</span> (N=${params.maxSteps})`,
    `Beaming: I<sub>obs</sub> = D³ · I<sub>em</sub> · <span class="eq-val">${params.diskBrightness.toFixed(2)}</span>`,
  ].join('<br/>');
}

function drawGeodesicMiniMap(canvas: HTMLCanvasElement | null): void {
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

  const toScreen = (x: number, z: number): [number, number] => [
    cx + z * scale,
    cy - x * scale,
  ];

  // Subtle polar grid
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
  ctx.lineWidth = 1;
  for (const ringMul of [3, 6, 9]) {
    ctx.beginPath();
    ctx.arc(cx, cy, ringMul * rs * scale, 0, Math.PI * 2);
    ctx.stroke();
  }

  // 7 sample light rays bending around the Schwarzschild black hole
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
      outcome === 'captured' ? 'rgba(251, 146, 60, 0.85)' : 'rgba(56, 189, 248, 0.85)';
    ctx.lineWidth = 1.4;
    ctx.stroke();
  }

  // Photon sphere (1.5 * rs)
  ctx.save();
  ctx.setLineDash([4, 3]);
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.65)';
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.arc(cx, cy, rPhoton * scale, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();

  // Event horizon (rs)
  ctx.fillStyle = '#020308';
  ctx.strokeStyle = '#f87171';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(cx, cy, Math.max(rs * scale, 3), 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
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
  }) as unknown as ReturnType<typeof vec3>;

  const geometry = new THREE.PlaneGeometry(2, 2);
  const mesh = new THREE.Mesh(geometry, material);
  scene.add(mesh);

  // Top-left HUD elements
  const hudFps = document.getElementById('hud-fps');
  const hudRs = document.getElementById('hud-rs');
  const hudPhoton = document.getElementById('hud-photon');
  const hudDist = document.getElementById('hud-dist');

  // Collapsible Physics & Geodesics drawer (zero CPU overhead when closed)
  const drawerToggle = document.getElementById('physics-toggle');
  const drawerPanel = document.getElementById('physics-drawer');
  const equationsEl = document.getElementById('live-equations');
  const minimapCanvas = document.getElementById('geodesic-minimap') as HTMLCanvasElement | null;
  let isDrawerOpen = false;

  const refreshDrawerIfOpen = () => {
    if (!isDrawerOpen) return;
    updateLiveEquations(equationsEl);
    drawGeodesicMiniMap(minimapCanvas);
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

  const syncHudMetrics = () => {
    const rs = 2 * params.mass;
    if (hudRs) hudRs.textContent = rs.toFixed(2);
    if (hudPhoton) hudPhoton.textContent = (1.5 * rs).toFixed(2);
  };
  syncHudMetrics();

  // Top-right Tweakpane controls
  const pane = new Pane({ title: 'Observatory Controls' }) as unknown as TweakpaneContainer;

  const perfFolder = pane.addFolder({ title: 'Performance Profile' });
  perfFolder
    .addBinding(params, 'profile', {
      label: 'Profile',
      options: {
        'Potato (0.5x / 120)': 'potato',
        'Laptop (0.75x / 220)': 'laptop',
        'Ultra (1.0x / 450)': 'ultra',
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
  perfFolder.addBinding(params, 'maxSteps', {
    label: 'Max Steps',
    min: 100,
    max: 800,
    step: 10,
  }).on('change', refreshDrawerIfOpen);
  perfFolder
    .addBinding(params, 'renderScale', {
      label: 'Render Scale',
      min: 0.5,
      max: 1.0,
      step: 0.05,
    })
    .on('change', () => {
      applyRenderScale(params.renderScale);
    });

  const physicsFolder = pane.addFolder({ title: 'Relativity & Disk' });
  physicsFolder
    .addBinding(params, 'mass', { label: 'Mass (M)', min: 0.1, max: 5.0, step: 0.05 })
    .on('change', () => {
      syncHudMetrics();
      refreshDrawerIfOpen();
    });
  physicsFolder
    .addBinding(params, 'stepScale', {
      label: 'Step Scale',
      min: 0.25,
      max: 2.5,
      step: 0.05,
    })
    .on('change', refreshDrawerIfOpen);
  physicsFolder
    .addBinding(params, 'diskBrightness', {
      label: 'Disk Brightness',
      min: 0.0,
      max: 4.0,
      step: 0.05,
    })
    .on('change', refreshDrawerIfOpen);

  const cameraFolder = pane.addFolder({ title: 'Camera Presets' });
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
  cameraFolder.addButton({ title: 'Reset View' }).on('click', () => {
    setCameraPreset(0, 2.2, 12.0);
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

    renderer.render(scene, quadCamera);

    frameCount++;
    if (now - lastFpsTime >= 400) {
      const fps = Math.round((frameCount * 1000) / (now - lastFpsTime));
      if (hudFps) hudFps.textContent = String(fps);
      if (hudDist) hudDist.textContent = viewCamera.position.distanceTo(controls.target).toFixed(2);
      frameCount = 0;
      lastFpsTime = now;
    }
  }

  animate();
}

init();
