import * as THREE from 'three';
import { MeshBasicNodeMaterial, WebGPURenderer } from 'three/webgpu';
import { code, uniform, uv, vec3, wgslFn } from 'three/tsl';
import shaderSource from './shaders/main.wgsl?raw';

interface SimulationParams {
  mass: number;
  maxSteps: number;
  stepScale: number;
  diskBrightness: number;
  renderScale: number;
}

const params: SimulationParams = {
  mass: 0.5, // rs = 2 * M = 1.0
  maxSteps: 250, // Integrated-GPU safe default
  stepScale: 1.0, // Adaptive h = 0.02 * r * stepScale
  diskBrightness: 1.6,
  renderScale: 0.75,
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

async function init() {
  const canvas = document.createElement('canvas');
  document.body.appendChild(canvas);

  const renderer = new WebGPURenderer({ canvas, antialias: false });
  await renderer.init();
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
  viewCamera.lookAt(0, 0, 0);

  const { helpers, entry } = parseWgslEntry(shaderSource);
  const traceBlackHoleFn = wgslFn(entry, helpers ? [code(helpers)] : []);

  const uCameraPos = uniform(viewCamera.position.clone());
  const uCameraTarget = uniform(new THREE.Vector3(0, 0, 0));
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

  window.addEventListener('resize', () => {
    renderer.setSize(window.innerWidth, window.innerHeight);
    uResolution.value.set(window.innerWidth, window.innerHeight);
  });

  function animate() {
    requestAnimationFrame(animate);
    uCameraPos.value.copy(viewCamera.position);
    uMass.value = params.mass;
    uMaxSteps.value = params.maxSteps;
    uStepScale.value = params.stepScale;
    uDiskBrightness.value = params.diskBrightness;
    renderer.render(scene, quadCamera);
  }
  animate();
}

init();
