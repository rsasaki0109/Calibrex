// The simulator's auto camera (docs/app/sim-scene.js): where it looks from, and handing over the view.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const context = { window: {} };
vm.runInNewContext(readFileSync(new URL("../docs/app/sim-scene.js", import.meta.url), "utf8"), context);
const { prototype } = context.window.CalibrexSimScene;

function touring() {
  const scene = Object.create(prototype);
  Object.assign(scene, {
    mode: "lidar", previewing: false, extent: 12, center: [0, 0, 1.5], index: 0, pull: 0, target: null,
    data: [{ t: 0, p: [3, 2, 1] }], view: { yaw: -0.9, pitch: 0.55, distance: 6 },
    follow: { checked: true }, tourBox: { checked: false }, touring: false, played: 0, ran: 0,
    setPlaying(on) { this.played += on; }, run() { this.ran += 1; },
  });
  return scene;
}
const step = (scene, seconds) => { for (let t = 0; t < seconds - 1e-9; t += 1 / 60) scene.tourStep(1 / 60); };
const close = (a, b, tolerance) => assert.ok(Math.abs(a - b) <= tolerance, `${a} is not ${b}`);

test("it starts from the present view, rises over the whole scene and comes back to the rig", () => {
  const scene = touring(); scene.setTouring(true);
  assert.deepEqual([scene.played, scene.ran, scene.tourBox.checked], [1, 1, true]);
  step(scene, 1 / 60);
  close(scene.view.distance, 6, 0.01); close(scene.view.pitch, 0.55, 0.01);
  step(scene, 12);
  close(scene.view.distance, 1.1 * 12, 0.05); close(scene.pull, 1, 0.001); close(scene.target[0], 0, 0.05);
  step(scene, 12);
  close(scene.view.distance, 0.7, 0.01); close(scene.pull, 0, 0.001); close(scene.target[0], 3, 0.05);
  assert.ok(scene.view.yaw > 2);
});

test("no step of the tour jumps", () => {
  const scene = touring(); scene.setTouring(true); step(scene, 1 / 60);
  for (let k = 0; k < 60 * 30; k++) {
    const before = [scene.view.yaw, scene.view.pitch, Math.log(scene.view.distance), ...scene.target];
    scene.tourStep(1 / 60);
    [scene.view.yaw, scene.view.pitch, Math.log(scene.view.distance), ...scene.target].forEach((v, i) => close(v, before[i], 0.05));
  }
});

test("ending it leaves the view where it is, and says whether that follows the rig", () => {
  for (const [seconds, follows] of [[12, false], [24, true]]) {
    const scene = touring(); scene.setTouring(true); step(scene, seconds);
    const before = [scene.view.distance, scene.view.yaw, scene.pull, ...scene.target];
    scene.setTouring(false);
    assert.deepEqual([scene.view.distance, scene.view.yaw, scene.pull, ...scene.target], before);
    assert.equal(scene.follow.checked, follows); assert.equal(scene.tourBox.checked, false);
  }
});

test("before a run it circles the rig at rest without playing", () => {
  const scene = touring(); scene.previewing = true; scene.setTouring(true);
  assert.equal(scene.played, 0);
  step(scene, 12); close(scene.view.distance, 1.5 * 1.3, 0.01);
});
