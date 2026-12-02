import './style.css';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { MeshBasicNodeMaterial, WebGPURenderer } from 'three/webgpu';
import { code, uniform, uv, vec3, wgslFn } from 'three/tsl';
import { sampleRayPath, validateShadowRadius } from './physics/math.ts';
import shaderSource from './shaders/main.wgsl?raw';

type IntegratorChoice = 'rk4' | 'euler';

interface SimulationParams {
  mass: number;
  diskBrightness: number;
  dopplerBeaming: boolean;
  integrator: IntegratorChoice;
  annotations: boolean;
  renderScale: number;
  autoScaleOrbit: boolean;
  maxSteps: number;
  stepScale: number;
}

const params: SimulationParams = {
  mass: 0.5, // rs = 2 * M = 1.0
  diskBrightness: 1.65,
  dopplerBeaming: true,
  integrator: 'rk4',
  annotations: false,
  renderScale: 0.75,
  autoScaleOrbit: true,
  maxSteps: 220,
  stepScale: 1.0,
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
    'background: #07090d',
    'color: #ECEEF2',
    'padding: 2rem',
    'text-align: center',
    'z-index: 9999',
  ].join(';');

  const title = document.createElement('h1');
  title.textContent = 'WebGPU Unavailable';
  title.style.cssText = 'margin: 0 0 0.75rem; font-size: 1.5rem; color: #F59E0B;';

  const msg = document.createElement('p');
  msg.textContent =
    'Singularity requires WebGPU (Chrome or Edge 113+ with hardware acceleration enabled) to run real-time General Relativistic ray tracing.';
  msg.style.cssText = 'max-width: 520px; line-height: 1.6; margin: 0 0 1rem; color: #7C8594; font-size: 0.95rem;';

  const detail = document.createElement('code');
  detail.textContent = reason;
  detail.style.cssText =
    'background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08); padding: 0.5rem 0.9rem; border-radius: 6px; font-size: 0.85rem; color: #ECEEF2;';

  overlay.append(title, msg, detail);
  document.body.appendChild(overlay);
}

function setSliderFill(input: HTMLInputElement): void {
  const min = Number(input.min);
  const max = Number(input.max);
  const val = Number(input.value);
  const pct = ((val - min) / Math.max(max - min, 0.0001)) * 100;
  input.style.background = `linear-gradient(to right, #F59E0B ${pct}%, rgba(255, 255, 255, 0.14) ${pct}%)`;
}

function updateLiveEquations(el: HTMLElement | null): void {
  if (!el) return;
  const rs = 2 * params.mass;
  const rPhoton = 1.5 * rs;
  const shadow = 2.598 * rs;
  const solverLabel = params.integrator === 'rk4' ? 'RK4 O(h⁴)' : 'Euler O(h)';
  el.innerHTML = [
    `<span class="eq-sym">r<sub>s</sub> = 2GM/c² =</span> <span class="eq-val">${rs.toFixed(2)}</span>  <span class="eq-sym">| r<sub>ph</sub> =</span> <span class="eq-val">${rPhoton.toFixed(2)}</span>`,
    `<span class="eq-sym">b<sub>c</sub> = (3√3/2) r<sub>s</sub> ≈</span> <span class="eq-val">${shadow.toFixed(2)}</span>`,
    `<span class="eq-sym">d²x/dλ² = -(3/2) r<sub>s</sub> (|x×v|²/r⁵) x</span>`,
    `<span class="eq-sym">Solver:</span> <span class="eq-val">${solverLabel}</span>  <span class="eq-sym">| h = 0.02r·</span><span class="eq-val">${params.stepScale.toFixed(2)}</span>`,
    `<span class="eq-sym">Beaming:</span> <span class="eq-val">${params.dopplerBeaming ? 'D³ ON' : 'OFF'}</span>`,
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

  // Subtle polar grid rings (0.06 white opacity)
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.06)';
  ctx.lineWidth = 1;
  for (const ringMul of [3, 6, 9]) {
    ctx.beginPath();
    ctx.arc(cx, cy, ringMul * rs * scale, 0, Math.PI * 2);
    ctx.stroke();
  }

  // 7 baseline sample light rays (subdued slate/amber)
  const impactFactors = [-5.2, -3.4, -2.2, 0.5, 2.2, 3.4, 5.2];
  for (const factor of impactFactors) {
    const b = factor * rs;
    const { points, outcome } = sampleRayPath(
      { x: b, y: 0, z: -12 * rs },
      { x: 0, y: 0, z: 1 },
      params.mass,
      340,
      params.stepScale
    );

    ctx.beginPath();
    for (let i = 0; i < points.length; i++) {
      const [sx, sy] = toScreen(points[i].x, points[i].z);
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.strokeStyle =
      outcome === 'captured' ? 'rgba(245, 158, 11, 0.45)' : 'rgba(236, 238, 242, 0.28)';
    ctx.lineWidth = 1.1;
    ctx.stroke();
  }

  // Highlighted interactive probe ray in warm amber (#F59E0B)
  if (probeImpactFactor !== null) {
    const b = probeImpactFactor * rs;
    const { points, outcome } = sampleRayPath(
      { x: b, y: 0, z: -12 * rs },
      { x: 0, y: 0, z: 1 },
      params.mass,
      460,
      params.stepScale
    );

    ctx.beginPath();
    for (let i = 0; i < points.length; i++) {
      const [sx, sy] = toScreen(points[i].x, points[i].z);
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.strokeStyle = '#F59E0B';
    ctx.lineWidth = 2.0;
    ctx.stroke();

    if (probeReadout) {
      const last = points[points.length - 1];
      const deflRad = Math.atan2(Math.abs(last.x - b), Math.max(last.z + 12 * rs, 0.001));
      const deflDeg = ((deflRad * 180) / Math.PI).toFixed(1);
      probeReadout.textContent =
        outcome === 'captured'
          ? `b = ${Math.abs(probeImpactFactor).toFixed(2)} r_s → CAPTURED (r < r_s)`
          : `b = ${Math.abs(probeImpactFactor).toFixed(2)} r_s → ESCAPED (Δφ ≈ ${deflDeg}°)`;
      probeReadout.style.color = '#ECEEF2';
    }
  }

  // Photon sphere (1.5 * rs)
  ctx.save();
  ctx.setLineDash([3, 3]);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.28)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(cx, cy, rPhoton * scale, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();

  // Crisp white/amber event horizon circle
  ctx.fillStyle = '#04050a';
  ctx.strokeStyle = '#ECEEF2';
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.arc(cx, cy, Math.max(rs * scale, 3), 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
}

interface AnnotationAnchor {
  label: string;
  sub: string;
  worldPos: THREE.Vector3;
  offsetX: number;
  offsetY: number;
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
      label: 'Event Horizon',
      sub: `r_s = ${rs.toFixed(2)}`,
      worldPos: new THREE.Vector3(0, 0, 0),
      offsetX: -145,
      offsetY: 110,
    },
    {
      label: 'Apparent Shadow',
      sub: `b_c ≈ ${(2.598 * rs).toFixed(2)} (2.6 r_s)`,
      worldPos: new THREE.Vector3(2.598 * rs, 0, 0),
      offsetX: 140,
      offsetY: 110,
    },
    {
      label: 'Lensed Secondary Disk',
      sub: 'Back of disk bent over shadow',
      worldPos: new THREE.Vector3(0, 2.75 * rs, 0),
      offsetX: 0,
      offsetY: -90,
    },
    {
      label: 'Doppler Boost (D³)',
      sub: 'Approaching plasma',
      worldPos: new THREE.Vector3(-4.8 * rs, 0, 0),
      offsetX: -115,
      offsetY: -100,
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
    const ly = Math.max(80, Math.min(h - 60, py + a.offsetY));

    svgHtml += `<line x1="${px.toFixed(1)}" y1="${py.toFixed(1)}" x2="${lx.toFixed(1)}" y2="${ly.toFixed(1)}" stroke="rgba(245,158,11,0.55)" stroke-width="1" stroke-dasharray="3 3" />`;
    svgHtml += `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="3" fill="#F59E0B" />`;
    labelsHtml += `<div class="anno-badge mono" style="left:${lx.toFixed(1)}px;top:${ly.toFixed(1)}px"><strong>${a.label}</strong><br/>${a.sub}</div>`;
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

  let activeScale = params.renderScale;
  const applyRenderScale = (scale: number) => {
    activeScale = scale;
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

  // Dynamic resolution scaling while orbiting
  let isOrbiting = false;
  controls.addEventListener('start', () => {
    isOrbiting = true;
    if (params.autoScaleOrbit && activeScale !== 0.5) {
      applyRenderScale(0.5);
    }
  });
  controls.addEventListener('end', () => {
    isOrbiting = false;
    if (params.autoScaleOrbit && activeScale !== params.renderScale) {
      applyRenderScale(params.renderScale);
    }
  });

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

  // Cached DOM references (updated at <= 5 Hz)
  const hudRoot = document.getElementById('hud-root');
  const showHudPill = document.getElementById('show-hud-pill');
  const hideHudBtn = document.getElementById('hide-hud-btn');
  const onboardingHint = document.getElementById('onboarding-hint');

  const hudFps = document.getElementById('hud-fps');
  const hudMs = document.getElementById('hud-ms');
  const hudRays = document.getElementById('hud-rays');
  const hudRs = document.getElementById('hud-rs');
  const hudPhoton = document.getElementById('hud-photon');
  const hudDist = document.getElementById('hud-dist');

  const annotationsSvg = document.getElementById('annotations-overlay') as SVGSVGElement | null;
  const annotationsLabels = document.getElementById('annotations-labels');

  // Physics & Geodesics drawer
  const physicsCard = document.getElementById('physics-card');
  const physicsHeader = document.getElementById('physics-header');
  const equationsEl = document.getElementById('live-equations');
  const minimapCanvas = document.getElementById('geodesic-minimap') as HTMLCanvasElement | null;
  const probeReadout = document.getElementById('probe-readout');
  const verifyShadowBtn = document.getElementById('verify-shadow-btn');
  const shadowBadge = document.getElementById('shadow-badge');

  let isDrawerOpen = false;
  let probeImpactFactor: number | null = null;

  const refreshDrawerIfOpen = () => {
    if (!isDrawerOpen) return;
    updateLiveEquations(equationsEl);
    drawGeodesicMiniMap(minimapCanvas, probeImpactFactor, probeReadout);
  };

  physicsHeader?.addEventListener('click', () => {
    isDrawerOpen = !isDrawerOpen;
    physicsCard?.setAttribute('data-collapsed', String(!isDrawerOpen));
    physicsHeader.setAttribute('aria-expanded', String(isDrawerOpen));
    refreshDrawerIfOpen();
  });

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
      probeReadout.textContent = 'Hover to probe ray impact parameter';
      probeReadout.style.color = '';
    }
    refreshDrawerIfOpen();
  });

  verifyShadowBtn?.addEventListener('click', () => {
    const res = validateShadowRadius(params.mass);
    if (shadowBadge) {
      shadowBadge.textContent = `${res.ratioToRs.toFixed(4)} r_s (${(res.relativeError * 100).toFixed(3)}% err) ✓`;
      shadowBadge.classList.add('verified');
    }
  });

  const syncMetricPill = () => {
    const rs = 2 * params.mass;
    if (hudRs) hudRs.textContent = rs.toFixed(2);
    if (hudPhoton) hudPhoton.textContent = (1.5 * rs).toFixed(2);
  };
  syncMetricPill();

  // Onboarding fade out
  canvas.addEventListener(
    'pointerdown',
    () => {
      onboardingHint?.classList.add('fade-out');
    },
    { once: true }
  );

  // HUD Hide/Show ([H])
  let hudHidden = false;
  const toggleHudVisibility = () => {
    hudHidden = !hudHidden;
    hudRoot?.classList.toggle('hud-hidden', hudHidden);
    showHudPill?.classList.toggle('visible', hudHidden);
  };
  hideHudBtn?.addEventListener('click', toggleHudVisibility);
  showHudPill?.addEventListener('click', toggleHudVisibility);
  window.addEventListener('keydown', (e) => {
    if (e.key === 'h' || e.key === 'H') {
      toggleHudVisibility();
    }
  });

  // Wire Custom Inspector Sliders
  const bindSlider = (
    sliderId: string,
    valId: string,
    decimals: number,
    onChange: (v: number) => void
  ) => {
    const slider = document.getElementById(sliderId) as HTMLInputElement | null;
    const valEl = document.getElementById(valId);
    if (!slider) return;
    setSliderFill(slider);
    slider.addEventListener('input', () => {
      const v = Number(slider.value);
      setSliderFill(slider);
      if (valEl) valEl.textContent = v.toFixed(decimals);
      onChange(v);
    });
  };

  bindSlider('slider-mass', 'val-mass', 2, (v) => {
    params.mass = v;
    syncMetricPill();
    refreshDrawerIfOpen();
  });
  bindSlider('slider-brightness', 'val-brightness', 2, (v) => {
    params.diskBrightness = v;
  });
  bindSlider('slider-steps', 'val-steps', 0, (v) => {
    params.maxSteps = v;
    refreshDrawerIfOpen();
  });
  bindSlider('slider-stepscale', 'val-stepscale', 2, (v) => {
    params.stepScale = v;
    refreshDrawerIfOpen();
  });

  // Segmented Controls
  const bindSegmented = (containerId: string, onSelect: (val: string) => void) => {
    const container = document.getElementById(containerId);
    if (!container) return;
    const buttons = Array.from(container.querySelectorAll<HTMLButtonElement>('button'));
    buttons.forEach((btn) => {
      btn.addEventListener('click', () => {
        buttons.forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        const val = btn.dataset.value ?? '';
        onSelect(val);
      });
    });
  };

  bindSegmented('seg-integrator', (val) => {
    params.integrator = val === 'euler' ? 'euler' : 'rk4';
    refreshDrawerIfOpen();
  });

  bindSegmented('seg-scale', (val) => {
    const parsed = Number(val);
    if (!Number.isNaN(parsed) && parsed > 0) {
      params.renderScale = parsed;
      if (!isOrbiting || !params.autoScaleOrbit) {
        applyRenderScale(params.renderScale);
      }
    }
  });

  // Toggles
  const dopplerToggle = document.getElementById('toggle-doppler') as HTMLInputElement | null;
  dopplerToggle?.addEventListener('change', () => {
    params.dopplerBeaming = dopplerToggle.checked;
    refreshDrawerIfOpen();
  });

  const annotationsToggle = document.getElementById('toggle-annotations') as HTMLInputElement | null;
  annotationsToggle?.addEventListener('change', () => {
    params.annotations = annotationsToggle.checked;
    if (annotationsSvg) {
      annotationsSvg.style.display = params.annotations ? 'block' : 'none';
    }
    if (annotationsLabels) {
      annotationsLabels.hidden = !params.annotations;
    }
  });

  const autoScaleToggle = document.getElementById('toggle-autoscale') as HTMLInputElement | null;
  autoScaleToggle?.addEventListener('change', () => {
    params.autoScaleOrbit = autoScaleToggle.checked;
    if (!params.autoScaleOrbit) {
      applyRenderScale(params.renderScale);
    }
  });

  // Camera Presets & Capture
  const setCameraPreset = (x: number, y: number, z: number) => {
    viewCamera.position.set(x, y, z);
    controls.target.set(0, 0, 0);
    controls.update();
  };
  document.getElementById('preset-edge')?.addEventListener('click', () => {
    setCameraPreset(0, 0.35, 13.5);
  });
  document.getElementById('preset-top')?.addEventListener('click', () => {
    setCameraPreset(0, 15.0, 0.01);
  });
  document.getElementById('preset-ring')?.addEventListener('click', () => {
    setCameraPreset(0, 1.4, 11.0);
  });
  document.getElementById('btn-capture')?.addEventListener('click', () => {
    renderer.render(scene, quadCamera);
    const link = document.createElement('a');
    link.download = `singularity-M${params.mass.toFixed(2)}.png`;
    link.href = canvas.toDataURL('image/png');
    link.click();
  });

  // Collapsible Engine & GPU section
  const engineSection = document.getElementById('engine-section');
  const engineHeader = document.getElementById('engine-header');
  engineHeader?.addEventListener('click', () => {
    const collapsed = engineSection?.getAttribute('data-collapsed') === 'true';
    engineSection?.setAttribute('data-collapsed', String(!collapsed));
    engineHeader.setAttribute('aria-expanded', String(collapsed));
  });

  window.addEventListener('resize', () => {
    applyRenderScale(isOrbiting && params.autoScaleOrbit ? 0.5 : params.renderScale);
    uResolution.value.set(window.innerWidth, window.innerHeight);
  });

  // Render loop: strictly decoupled from DOM mutations (telemetry throttled to 5 Hz / 200 ms)
  let frameCount = 0;
  let lastTelemetryTime = performance.now();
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
    const elapsed = now - lastTelemetryTime;
    if (elapsed >= 200) {
      const fps = Math.round((frameCount * 1000) / elapsed);
      const frameMs = elapsed / Math.max(frameCount, 1);
      const raysPerSecM = (canvas.width * canvas.height * fps) / 1_000_000;

      if (hudFps) hudFps.textContent = String(fps);
      if (hudMs) hudMs.textContent = `${frameMs.toFixed(1)} ms`;
      if (hudRays) hudRays.textContent = `${raysPerSecM.toFixed(1)} M/s`;
      if (hudDist) hudDist.textContent = viewCamera.position.distanceTo(controls.target).toFixed(2);

      frameCount = 0;
      lastTelemetryTime = now;
    }
  }

  animate();
}

init();
