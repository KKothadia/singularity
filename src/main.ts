import * as THREE from 'three';
import { WebGPURenderer } from 'three/webgpu';

async function init() {
  const canvas = document.createElement('canvas');
  document.body.appendChild(canvas);

  const renderer = new WebGPURenderer({ canvas, antialias: false });
  await renderer.init();
  renderer.setSize(window.innerWidth, window.innerHeight);

  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

  // Base full-screen plane (Volume 1); custom WGSL raytracer will be attached in Phase 2
  const geometry = new THREE.PlaneGeometry(2, 2);
  const material = new THREE.MeshBasicMaterial({ color: 0xff0000 });
  const mesh = new THREE.Mesh(geometry, material);
  scene.add(mesh);

  window.addEventListener('resize', () => {
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  function animate() {
    requestAnimationFrame(animate);
    renderer.render(scene, camera);
  }
  animate();
}

init();
