// Keep the same fill and key light when inspecting a part alone or on a bench.
export function lightScene(scene, THREE) {
  const colors = getComputedStyle(document.documentElement);
  scene.background = new THREE.Color(colors.getPropertyValue('--canvas').trim());
  scene.add(new THREE.HemisphereLight(0xffffff, 0xdbe6f2, 4.24));
  const sun = new THREE.DirectionalLight(0xffffff, 2.156);
  sun.position.set(-200, -300, 500);
  scene.add(sun);
}
