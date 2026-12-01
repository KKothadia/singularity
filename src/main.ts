import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { MeshBasicNodeMaterial, WebGPURenderer } from 'three/webgpu';
import { code, uniform, uv, vec3, wgslFn } from 'three/tsl';
import { Pane } from 'tweakpane';
import shaderSource from './shaders/main.wgsl?raw';

interface TweakpaneBinding {
  on(event: 'change', handler: () => void): TweakpaneBinding;
}

interface TweakpaneContainer {
  addFolder(params: { title: string; expanded?: boolean }): TweakpaneContainer;
  addBinding<T extends object, K extends keyof T>(
    obj: T,
    key: K,
    opts?: { label?: string; min?: number; max?: number; step?: number; readonly?: boolean }
  ): TweakpaneBinding;
  addButton(params: { title: string }): { on(event: 'click', handler: () => void): void };
}

interface SimulationParams {
  mass: number;
  maxSteps: number;
  stepScale: number;
  diskBrightness: number;
  renderScale: number;
  fps: string;
  theoreticalShadow: string;
}

const params: SimulationParams = {
  mass: 0.5, // rs = 2 * M = 1.0
  maxSteps: 250, // Integrated-GPU safe default (adjustable 100-800)
  stepScale: 1.0, // Adaptive h = 0.02 * r * stepScale
  diskBrightness: 1.6,
  renderScale: 0.75, // Scalable pixel ratio for integrated GPU stability
  fps: '0 FPS',
  theoreticalShadow: '2.60 rs (2.60)',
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
    'background: radial-gradient(circle at center, #111622 0%, #05060a 100%)',
    'color: #e6edf3',
    'padding: 2rem',
    'text-align: center',
    'z-index: 9999',
  ].join(';');

  const title = document.createElement('h1');
  title.textContent = 'WebGPU Unavailable';
  title.style.cssText = 'margin: 0 0 0.75rem; font-size: 1.75rem; color: #ff9f43;';

  const msg = document.createElement('p');
  msg.textContent =
    'Singularity requires WebGPU (Chrome or Edge 113+ with hardware acceleration enabled) to run real-time General Relativistic ray tracing.';
  msg.style.cssText = 'max-width: 540px; line-height: 1.6; margin: 0 0 1rem; color: #b8c4d4;';

  const detail = document.createElement('code');
  detail.textContent = reason;
  detail.style.cssText =
    'background: rgba(255,255,255,0.06); padding: 0.5rem 0.9rem; border-radius: 6px; font-size: 0.85rem; color: #f87171;';

  overlay.append(title, msg, detail);
  document.body.appendChild(overlay);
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

  renderer.setPixelRatio(params.renderScale);
  renderer.setSize(window.innerWidth, window.innerHeight);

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
  }) as unknown as ReturnType<typeof vec3>;

  const geometry = new THREE.PlaneGeometry(2, 2);
  const mesh = new THREE.Mesh(geometry, material);
  scene.add(mesh);

  // Tweakpane UI (Volume 6 + Volume 7 Integrated-GPU Controls)
  const pane = new Pane({ title: 'Singularity Controls' }) as unknown as TweakpaneContainer;

  const physicsFolder = pane.addFolder({ title: 'Relativity & Disk' });
  physicsFolder
    .addBinding(params, 'mass', { label: 'Black Hole Mass (M)', min: 0.1, max: 5.0, step: 0.05 })
    .on('change', () => {
      const rs = 2 * params.mass;
      const shadow = 2.598 * rs;
      params.theoreticalShadow = `2.60 rs (${shadow.toFixed(2)})`;
    });
  physicsFolder.addBinding(params, 'diskBrightness', {
    label: 'Disk Brightness',
    min: 0.0,
    max: 4.0,
    step: 0.05,
  });

  const perfFolder = pane.addFolder({ title: 'Raymarcher & GPU' });
  perfFolder.addBinding(params, 'maxSteps', {
    label: 'Max Steps',
    min: 100,
    max: 800,
    step: 10,
  });
  perfFolder.addBinding(params, 'stepScale', {
    label: 'Adaptive Step Scale',
    min: 0.25,
    max: 2.5,
    step: 0.05,
  });
  perfFolder
    .addBinding(params, 'renderScale', {
      label: 'Render Scale',
      min: 0.5,
      max: 1.5,
      step: 0.05,
    })
    .on('change', () => {
      renderer.setPixelRatio(params.renderScale);
      renderer.setSize(window.innerWidth, window.innerHeight);
    });

  const telemetryFolder = pane.addFolder({ title: 'Telemetry & Camera' });
  telemetryFolder.addBinding(params, 'fps', { label: 'Frame Rate', readonly: true });
  telemetryFolder.addBinding(params, 'theoreticalShadow', {
    label: 'Shadow Radius',
    readonly: true,
  });
  telemetryFolder.addButton({ title: 'Reset Camera' }).on('click', () => {
    viewCamera.position.set(0, 2.2, 12.0);
    controls.target.set(0, 0, 0);
    controls.update();
  });

  window.addEventListener('resize', () => {
    renderer.setSize(window.innerWidth, window.innerHeight);
    uResolution.value.set(window.innerWidth, window.innerHeight);
  });

  let frameCount = 0;
  let lastFpsTime = performance.now();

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

    renderer.render(scene, quadCamera);

    frameCount++;
    if (now - lastFpsTime >= 500) {
      const fps = Math.round((frameCount * 1000) / (now - lastFpsTime));
      params.fps = `${fps} FPS`;
      frameCount = 0;
      lastFpsTime = now;
    }
  }

  animate();
}

init();
