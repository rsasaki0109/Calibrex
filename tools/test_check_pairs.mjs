import assert from "node:assert/strict";
import test from "node:test";
import "../docs/app/check-pairs.js";
const { pairChoice, planCounts, browserFailures, cliCommand, installCommand } = globalThis.CalibrexPairs;
const planned = (pair, reason) => ({ pair, status: "planned", reason });
const skipped = (pair, reason_code, reason = "") => ({ pair, status: "skipped", reason_code, reason });

test("every pair the plan can check is offered, the OpenCV ones unticked", () => {
  for (const name of ["radar-imu", "camera-lidar"]) {
    assert.deepEqual(pairChoice(name, [planned(name)], "check", false), { name, camera: false, enabled: true, checked: true, why: "" });
  }
  const stereo = pairChoice("camera-camera", [planned("camera-camera")], "check", false);
  assert.equal(stereo.enabled, true);
  assert.equal(stereo.checked, false);
});

test("a pair a run would skip says why, stays available and is not counted", () => {
  const slow = planned("imu-lidar", "a run would skip it: /imu runs at about 10.0 Hz, and imu-lidar needs at least 20 Hz");
  const choice = pairChoice("imu-lidar", [slow], "check", false);
  assert.equal(choice.enabled, true);
  assert.equal(choice.checked, false);
  assert.match(choice.why, /^would be skipped: \/imu runs at about 10/);
  assert.deepEqual(planCounts([slow, planned("radar-imu"), skipped("lidar-lidar", "missing_topic")]), { runnable: 1, slow: 1, skipped: 1 });
});

test("a pair that may give no verdict keeps its tick and says why", () => {
  const reason = "a run may skip it: in the first 30 s, /fix: fewer than two usable GNSS fixes";
  const choice = pairChoice("gnss-lidar", [planned("gnss-lidar", reason)], "check", false);
  assert.equal(choice.checked, true);
  assert.equal(choice.why, reason);
  assert.equal(planCounts([planned("gnss-lidar", reason)]).runnable, 1);
  assert.equal(pairChoice("gnss-lidar", [planned("gnss-lidar", reason), planned("gnss-lidar")], "check", false).why, "");
});

test("an estimate needs no calibration, but it needs the topics and the vehicle frame", () => {
  const none = (name) => [skipped(name, "no_candidate_calibration")];
  assert.equal(pairChoice("radar-imu", none("radar-imu"), "estimate", false).checked, true);
  assert.equal(pairChoice("radar-imu", none("radar-imu"), "check", false).enabled, false);
  assert.equal(pairChoice("imu-lidar", [skipped("imu-lidar", "missing_topic")], "estimate", false).enabled, false);
  assert.equal(pairChoice("imu-vehicle", none("imu-vehicle"), "estimate", false).why, "no_vehicle_frame");
  assert.equal(pairChoice("imu-vehicle", none("imu-vehicle"), "estimate", true).checked, true);
  assert.equal(pairChoice("camera-camera", [planned("camera-camera")], "estimate", false).enabled, false);
});

test("the command line is offered only for what the browser itself could not do", () => {
  const pairs = [
    skipped("camera-focal", "missing_dependency", "camera-imu gave no result for this camera"),
    skipped("camera-imu", "missing_dependency", "camera-imu needs OpenCV: pip install 'calibrex[opencv]'"),
    skipped("gnss-imu", "estimator_error", "RuntimeError"),
  ];
  assert.deepEqual(browserFailures(pairs), ["camera-imu", "gnss-imu"]);
  assert.equal(
    cliCommand("calibrex check rig --pairs imu-lidar,gnss-imu --max-duration-s 60 --output check.json --html check.html", ["gnss-imu"]),
    "calibrex check rig --max-duration-s 60 --pairs imu-lidar,gnss-lidar,gnss-imu --output check.json --html check.html",
  );
});

test("the install line names the camera extras when a camera pair can run", () => {
  assert.equal(installCommand([planned("radar-imu"), skipped("camera-imu", "missing_topic")]), "python -m pip install calibrex");
  assert.equal(installCommand([planned("camera-lidar")]), "python -m pip install 'calibrex[opencv,images]'");
});
