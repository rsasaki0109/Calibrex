// Which pairs the bag check page offers, and what it says about them. No DOM, so
// tools/test_check_pairs.mjs can test it; tests/unit/test_check_browser.py compares the lists with
// calibrex.check.browser.
"use strict";
(() => {
  // Estimators that need numpy, scipy and the bag only.
  const BROWSER_PAIRS = ["imu-lidar", "lidar-lidar", "camera-lidar", "lidar-vehicle", "imu-vehicle",
    "ins-lidar", "lidar-wheel_odometry", "gnss-lidar", "gnss-imu", "radar-imu"];
  // These also load OpenCV (opencv-python of Pyodide, about 50 MB) and are experimental here.
  const CAMERA_PAIRS = ["camera-imu", "camera-focal", "camera-camera"];
  const NOT_ESTIMATED = ["camera-focal", "camera-camera"];
  // How calibrex.check.plan_skips starts the reason of a planned pair that a run would skip.
  const WOULD_SKIP = "a run would skip it: ";
  // Pairs that are computed from the result of other pairs of the same run.
  const PREREQUISITES = { "camera-focal": ["camera-imu"], "gnss-imu": ["imu-lidar", "gnss-lidar"] };
  // A calibration file cannot help an estimate with these.
  const NO_ESTIMATE = ["missing_topic", "no_vehicle_frame"];

  const wouldSkip = (pair) => pair.status === "planned" && (pair.reason || "").startsWith(WOULD_SKIP);

  // Another note on a planned pair: it can be run, but may give no verdict.
  const uncertain = (pair) => pair.status === "planned" && Boolean(pair.reason) && !wouldSkip(pair);

  function planCounts(pairs) {
    const slow = pairs.filter(wouldSkip).length;
    const runnable = pairs.filter((pair) => pair.status === "planned").length - slow;
    return { runnable, slow, skipped: pairs.length - runnable - slow };
  }

  // One checkbox: `why` says what stops the pair, or what a run would say.
  function pairChoice(name, pairs, mode, hasVehicleFrame) {
    const records = pairs.filter((pair) => pair.pair === name);
    const planned = records.filter((pair) => pair.status === "planned");
    const camera = CAMERA_PAIRS.includes(name);
    const slow = planned.length > 0 && planned.every(wouldSkip);
    const doubtful = planned.length > 0 && planned.every((pair) => wouldSkip(pair) || uncertain(pair));
    let blocked = null;
    if (mode === "estimate" && NOT_ESTIMATED.includes(name)) blocked = "nothing to estimate";
    else if (!planned.length) {
      const codes = records.map((pair) => pair.reason_code);
      if (mode !== "estimate") blocked = codes[0] || "not applicable";
      else if (["lidar-vehicle", "imu-vehicle"].includes(name) && !hasVehicleFrame && !codes.includes("missing_topic")) blocked = "no_vehicle_frame";
      else if (!codes.length || codes.every((code) => NO_ESTIMATE.includes(code))) blocked = codes[0] || "not applicable";
    }
    return { name, camera, enabled: !blocked, checked: !blocked && !camera && !slow,
      why: blocked || (slow ? planned[0].reason.replace(WOULD_SKIP, "would be skipped: ") : doubtful ? planned.find(uncertain).reason : "") };
  }

  // Pairs that failed because of the browser: an estimator error or a package it does not have.
  // Another missing_dependency means that a prerequisite gave no result, which the CLI repeats.
  function browserFailures(pairs) {
    return [...new Set(pairs.filter((pair) => pair.reason_code === "estimator_error" ||
      (pair.reason_code === "missing_dependency" && /pip install/.test(pair.reason || ""))).map((pair) => pair.pair))];
  }

  // The same check on the command line, for those pairs and the ones they are computed from.
  function cliCommand(command, failing) {
    const wanted = [...new Set(failing.flatMap((name) => [...(PREREQUISITES[name] || []), name]))];
    return command.replace(/ --output .*$/, "").replace(/ --pairs \S+/, "") +
      " --pairs " + wanted.join(",") + " --output check.json --html check.html";
  }

  const installCommand = (pairs) => "python -m pip install " +
    (pairs.some((pair) => pair.pair.startsWith("camera-") && pair.status === "planned") ? "'calibrex[opencv,images]'" : "calibrex");

  globalThis.CalibrexPairs = { BROWSER_PAIRS, CAMERA_PAIRS, NOT_ESTIMATED, WOULD_SKIP, wouldSkip, uncertain,
    planCounts, pairChoice, browserFailures, cliCommand, installCommand };
})();
