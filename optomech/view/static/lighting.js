// Keep the same fill and key light when inspecting a part alone or on a bench.
export function lightScene(scene, THREE) {
  const colors = getComputedStyle(document.documentElement);
  scene.background = new THREE.Color(colors.getPropertyValue('--canvas').trim());
  scene.add(new THREE.HemisphereLight(0xffffff, 0xdbe6f2, 4.24));
  const sun = new THREE.DirectionalLight(0xffffff, 2.156);
  sun.position.set(-200, -300, 500);
  scene.add(sun);
}

export function wavelengthRGB(nm) {
  if (nm < 380 || nm > 750) return [0.6, 0.6, 0.6];
  if (nm < 440) return [(440 - nm) / 60, 0, 1];
  if (nm < 490) return [0, (nm - 440) / 50, 1];
  if (nm < 510) return [0, 1, (510 - nm) / 20];
  if (nm < 580) return [(nm - 510) / 70, 0.9, 0];
  if (nm < 645) return [1, (645 - nm) / 65 * 0.85, 0];
  return [1, 0.08, 0.05];
}
