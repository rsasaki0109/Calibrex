// 3D view of app/simulate.html: the simulated rig moving along its path, for each sensor pair.
//
// Dependency-free canvas renderer (perspective, drag to orbit, wheel or pinch to zoom; solid
// models are shaded, back-face culled and painted far to near).
//
// radar-imu (scene.kind "radar_velocity"): per radar scan, the IMU and the radar mounted with
// the true rotation, a ghost of the radar at the deployed one, and the radar-measured ego
// velocity turned into the world with each: v_world = R_world_imu R_imu_radar v_radar. The angle
// between the two arrows is the calibration error as the data sees it; it vanishes when the
// velocity lies along the error's rotation axis, which is why the check needs varied motion.
//
// lidar-lidar (scene.kind "lidar_clouds"): two spinning LiDARs at real size in the room they
// scan, and the keyframe clouds: the reference scan, and the second LiDAR's scan placed with the
// true extrinsic (teal) and with the deployed one (red). A wrong extrinsic shows as doubled walls.
//
// camera-lidar (scene.kind "camera_lidar"): a camera and a LiDAR at real size in the hall they
// see, the camera's view frustum (teal) and where the deployed extrinsic says it looks (dashed
// red), and below, the keyframe image with the LiDAR scan projected into it with the true (teal)
// and the deployed (red) extrinsic: a wrong rotation slides the points off the edges they belong to.
"use strict";
(() => {
  const quatToR = ([x, y, z, w]) => {
    const n = Math.hypot(x, y, z, w) || 1; x /= n; y /= n; z /= n; w /= n;
    return [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), 2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), 2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)];
  };
  const mul = (A, B) => Array.from({ length: 9 }, (_, n) => {
    const i = Math.floor(n / 3), j = n % 3;
    return A[3*i]*B[j] + A[3*i+1]*B[3+j] + A[3*i+2]*B[6+j];
  });
  const transpose = (R) => [R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]];
  const apply = (R, v) => [0, 1, 2].map((i) => R[3*i]*v[0] + R[3*i+1]*v[1] + R[3*i+2]*v[2]);
  const add = (a, b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
  const sub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
  const scale = (a, s) => [a[0]*s, a[1]*s, a[2]*s];
  const norm = (a) => Math.hypot(a[0], a[1], a[2]);
  const angleDeg = (a, b) => {
    const d = (a[0]*b[0] + a[1]*b[1] + a[2]*b[2]) / ((norm(a) * norm(b)) || 1);
    return Math.acos(Math.max(-1, Math.min(1, d))) * 180 / Math.PI;
  };
  const AXIS_COLORS = ["#ef4444", "#22c55e", "#3b82f6"];

  // Models are lists of faces {points, normal, color} in the sensor's frame, in metres at real
  // size. Boxes are {c: centre, h: half sizes, color, faces?: {"+x": color, ...}}.
  const BOX_FACES = [
    ["-x", [0, 1, 3, 2], [-1, 0, 0]], ["+x", [4, 6, 7, 5], [1, 0, 0]],
    ["-y", [0, 4, 5, 1], [0, -1, 0]], ["+y", [2, 3, 7, 6], [0, 1, 0]],
    ["-z", [0, 2, 6, 4], [0, 0, -1]], ["+z", [1, 5, 7, 3], [0, 0, 1]],
  ];
  const BOX_EDGES = [[0, 1], [1, 3], [3, 2], [2, 0], [4, 5], [5, 7], [7, 6], [6, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
  // Box corners: index = 4*(x>0) + 2*(y>0) + (z>0).
  const corners = (box) => Array.from({ length: 8 }, (_, i) => [0, 1, 2].map((a) => box.c[a] + (i & (4 >> a) ? box.h[a] : -box.h[a])));
  const boxFaces = (box) => {
    const c = corners(box);
    return BOX_FACES.map(([name, index, normal]) => ({ points: index.map((i) => c[i]), normal, color: (box.faces && box.faces[name]) || box.color }));
  };
  const boxEdges = (box) => { const c = corners(box); return BOX_EDGES.map(([a, b]) => [c[a], c[b]]); };
  // A cylinder about z (a spinning LiDAR's puck) as an n-sided prism.
  const prismRing = (r, z, n) => Array.from({ length: n }, (_, i) => [r * Math.cos(2 * Math.PI * i / n), r * Math.sin(2 * Math.PI * i / n), z]);
  const prismFaces = ({ r, h, n, side, cap }) => {
    const top = prismRing(r, h, n), bottom = prismRing(r, -h, n), faces = [];
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n, a = 2 * Math.PI * (i + 0.5) / n;
      faces.push({ points: [bottom[i], bottom[j], top[j], top[i]], normal: [Math.cos(a), Math.sin(a), 0], color: side });
    }
    faces.push({ points: top, normal: [0, 0, 1], color: cap }, { points: bottom.slice().reverse(), normal: [0, 0, -1], color: side });
    return faces;
  };
  const prismEdges = ({ r, h, n }) => {
    const top = prismRing(r, h, n), bottom = prismRing(r, -h, n), edges = [];
    for (let i = 0; i < n; i++) edges.push([top[i], top[(i + 1) % n]], [bottom[i], bottom[(i + 1) % n]]);
    for (let i = 0; i < n; i += n / 4) edges.push([top[i], bottom[i]]);
    return edges;
  };

  // The radar looks along its +x axis (the simulator's points lie at x = 1..12 m); the IMU's top is +z.
  const IMU_MODEL = [
    ...boxFaces({ c: [0, 0, 0], h: [0.02, 0.02, 0.0075], color: "#1e293b", faces: { "+z": "#334155" } }),
    ...boxFaces({ c: [0.013, 0.013, 0.0085], h: [0.004, 0.004, 0.001], color: "#f8fafc" }),  // pin-1 mark: +x +y corner
  ];
  const RADAR_HOUSING = { c: [-0.015, 0, 0], h: [0.015, 0.05, 0.035], color: "#cbd5e1", faces: { "+x": "#0d9488" } };  // radome at +x
  const RADAR_MODEL = [
    ...boxFaces(RADAR_HOUSING),
    ...boxFaces({ c: [-0.036, 0, -0.018], h: [0.006, 0.014, 0.009], color: "#475569" }),  // connector at the back
  ];
  const RADAR_FOV = { range: 2.5, azimuthDeg: 50, elevationDeg: 15 };  // range in axis lengths (drawn, not the real range)
  // A 16-beam spinning LiDAR, about 10 cm across; the cable leaves at -x, so the puck's heading shows.
  const PUCK = { r: 0.052, h: 0.036, n: 16, side: "#334155", cap: "#94a3b8" };
  const LIDAR_MODEL = [
    ...prismFaces(PUCK),
    ...prismFaces({ r: 0.0535, h: 0.009, n: 16, side: "#0f766e", cap: "#0f766e" }).filter((f) => f.normal[2] === 0),  // optical window band
    ...boxFaces({ c: [-0.062, 0, -0.025], h: [0.012, 0.008, 0.006], color: "#0f172a" }),  // cable gland at -x
  ];
  // A machine-vision camera in its optical frame (x right, y down, z forward): body, lens along +z.
  const offset = (faces, d) => faces.map((f) => ({ ...f, points: f.points.map((p) => add(p, d)) }));
  const CAMERA_BODY = { c: [0, 0, -0.025], h: [0.03, 0.03, 0.025], color: "#1e293b", faces: { "-y": "#475569" } };
  const CAMERA_MODEL = [
    ...boxFaces(CAMERA_BODY),
    ...offset(prismFaces({ r: 0.019, h: 0.012, n: 12, side: "#0f172a", cap: "#0d9488" }), [0, 0, 0.012]),  // lens, glass at +z
  ];
  const FRUSTUM_RANGE = 1.6;  // m, drawn
  const LIGHT = (() => { const l = [0.35, 0.25, 0.9], n = Math.hypot(...l); return l.map((v) => v / n); })();
  const shade = (hex, factor) => {
    const n = parseInt(hex.slice(1), 16), c = [n >> 16, (n >> 8) & 255, n & 255].map((v) => Math.round(Math.min(255, v * factor)));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  };
  const LEGENDS = {
    radar: `<span><i style="background:var(--accent)"></i>radar velocity, true mounting</span>
      <span><i style="background:var(--fail)"></i>radar velocity, deployed mounting</span>
      <span><i class="dash" style="--dash:var(--fail)"></i>radar at the deployed mounting</span>
      <span><i style="background:var(--accent);opacity:.35"></i>radar field of view</span>`,
    lidar: `<span><i style="background:var(--text)"></i>first LiDAR's scan</span>
      <span><i style="background:var(--accent)"></i>second LiDAR's scan, true extrinsic</span>
      <span><i style="background:var(--fail)"></i>second LiDAR's scan, deployed extrinsic</span>
      <span><i class="dash" style="--dash:var(--fail)"></i>second LiDAR at the deployed extrinsic</span>`,
    camera: `<span><i style="background:var(--muted)"></i>LiDAR scan</span>
      <span><i style="background:var(--accent);opacity:.5"></i>camera view, true extrinsic</span>
      <span><i class="dash" style="--dash:var(--fail)"></i>camera view, deployed extrinsic</span>
      <span>Image: <b style="color:var(--accent)">●</b> the scan's depth edges projected with the true extrinsic, <b style="color:var(--fail)">●</b> with the deployed one</span>`,
  };
  const AXES_LEGEND = `<span><b style="color:#ef4444">x</b> <b style="color:#22c55e">y</b> <b style="color:#3b82f6">z</b> axes · drag to orbit, scroll to zoom</span>`;

  class SimScene {
    constructor(root) {
      this.root = root;
      root.innerHTML = `
        <div class="scene-wrap"><canvas class="scene-canvas" role="img" aria-label="3D view of the simulated rig"></canvas>
          <div class="scene-readout" aria-live="off"></div></div>
        <div class="scene-controls">
          <button type="button" class="scene-play" aria-label="Play or pause">▶</button>
          <input type="range" class="scene-time" min="0" max="0" value="0" aria-label="Time in the recording">
          <label class="scene-follow"><input type="checkbox" class="scene-follow-box" checked> Follow the rig</label>
          <select class="scene-speed" aria-label="Playback speed"><option value="1">1×</option><option value="2" selected>2×</option><option value="5">5×</option></select>
        </div>
        <canvas class="scene-overlay" hidden role="img" aria-label="The camera image with the LiDAR scan projected into it"></canvas>
        <canvas class="scene-plot" height="70" role="img" aria-label="How far apart the two placements are over the recording"></canvas>
        <div class="scene-legend"></div>`;
      this.canvas = root.querySelector(".scene-canvas");
      this.plot = root.querySelector(".scene-plot");
      this.overlay = root.querySelector(".scene-overlay");
      this.readout = root.querySelector(".scene-readout");
      this.legend = root.querySelector(".scene-legend");
      this.time = root.querySelector(".scene-time");
      this.playButton = root.querySelector(".scene-play");
      this.speed = root.querySelector(".scene-speed");
      this.view = { yaw: -0.9, pitch: 0.55, distance: 6 };
      this.index = 0; this.playing = false; this.data = null; this.mode = "radar";
      this.legend.innerHTML = LEGENDS.radar + AXES_LEGEND;
      this.time.addEventListener("input", () => { this.index = Number(this.time.value); this.draw(); });
      this.playButton.addEventListener("click", () => this.setPlaying(!this.playing));
      this.follow = root.querySelector(".scene-follow-box");
      this.follow.addEventListener("change", () => {
        if (this.data) this.view.distance = this.defaultDistance();
        this.draw();
      });
      this.bindOrbit();
      new ResizeObserver(() => this.draw()).observe(this.canvas);
    }

    load(simulation) {
      const s = simulation.scene, truth = simulation.truth, deployed = simulation.deployed;
      this.Rtrue = quatToR(truth.rotation_quat_xyzw); this.Rdep = quatToR(deployed.rotation_quat_xyzw);
      this.lever = truth.translation_m; this.leverDeployed = deployed.translation_m;
      this.mode = { lidar_clouds: "lidar", camera_lidar: "camera" }[s.kind] || "radar";
      if (this.mode === "lidar") this.loadLidar(s); else if (this.mode === "camera") this.loadCamera(s); else this.loadRadar(s);
      this.overlay.hidden = this.mode !== "camera";
      this.legend.innerHTML = LEGENDS[this.mode] + AXES_LEGEND;
      this.view.distance = this.defaultDistance();
      this.time.max = String(this.data.length - 1);
      this.index = Math.min(this.index, this.data.length - 1);
      this.time.value = String(this.index);
      this.draw();
    }

    loadRadar(s) {
      this.data = s.times_s.map((t, i) => {
        const R = quatToR(s.imu_quat_xyzw[i]), p = s.imu_position_m[i], v = s.radar_velocity_mps[i];
        const vTrue = apply(mul(R, this.Rtrue), v), vDep = apply(mul(R, this.Rdep), v);
        return { t, p, R, path: add(p, apply(R, this.lever)), vTrue, vDep, value: angleDeg(vTrue, vDep), speed: norm(v) };
      });
      this.series = this.data.map((d) => [d.t, d.value]);
      this.plotLabel = (max) => `angle between the arrows (0 – ${max.toFixed(1)}°) over the recording`;
      const lo = [0, 1, 2].map((k) => Math.min(...this.data.map((d) => d.p[k])));
      const hi = [0, 1, 2].map((k) => Math.max(...this.data.map((d) => d.p[k])));
      this.center = lo.map((v, k) => (v + hi[k]) / 2);
      this.extent = Math.max(0.6, ...hi.map((v, k) => v - lo[k]));
      this.floor = lo[2] - 0.25 * this.extent;
      this.axisLength = Math.max(0.12, 0.12 * this.extent);
      // Sensors are a few centimetres across, the path metres: draw the rig (models, lever arm)
      // enlarged about the IMU so the radar is about 0.7 axis lengths wide. The path stays real.
      this.modelScale = Math.max(1, Math.round(7 * this.axisLength * 2) / 2);
    }

    loadLidar(s) {
      this.data = s.times_s.map((t, i) => {
        const R = quatToR(s.reference_quat_xyzw[i]), p = s.reference_position_m[i];
        return { t, p, R, path: p };
      });
      // Each keyframe: its pose sample, and how far the deployed placement moves the second
      // LiDAR's points from the true one (mean over the shown points): |(R_d - R_t) q + (t_d - t_t)|.
      const shift = sub(this.leverDeployed, this.lever);
      this.keyframes = s.keyframes.map((k) => {
        let sample = 0;
        this.data.forEach((d, i) => { if (Math.abs(d.t - k.time_s) < Math.abs(this.data[sample].t - k.time_s)) sample = i; });
        const gaps = k.target_points_m.map((q) => norm(add(sub(apply(this.Rdep, q), apply(this.Rtrue, q)), shift)));
        return { ...k, sample, value: 100 * gaps.reduce((a, b) => a + b, 0) / (gaps.length || 1) };
      });
      this.series = this.keyframes.map((k) => [k.time_s, k.value]);
      this.plotLabel = (max) => `how far the deployed extrinsic moves the second LiDAR's points (0 – ${max.toFixed(1)} cm, mean per keyframe)`;
      this.room = s.room; this.obstacles = s.obstacles;
      const [lo, hi] = s.room;
      this.center = lo.map((v, k) => (v + hi[k]) / 2);
      this.extent = Math.max(...hi.map((v, k) => v - lo[k]));
      this.floor = lo[2];
      this.axisLength = 0.25;
      this.modelScale = 1;  // the clouds start at the sensors: everything stays at real scale
    }

    loadCamera(s) {
      this.data = s.times_s.map((t, i) => {
        const R = quatToR(s.lidar_quat_xyzw[i]), p = s.lidar_position_m[i];
        return { t, p, R, path: p };
      });
      this.intrinsics = s.camera;
      // Where each placement puts the camera on the LiDAR: R_lidar_camera and its origin.
      const mount = (Rcl, t) => { const Rlc = transpose(Rcl); return { R: Rlc, origin: scale(apply(Rlc, t), -1) }; };
      this.mountTrue = mount(this.Rtrue, this.lever); this.mountDep = mount(this.Rdep, this.leverDeployed);
      const { width, height, fx, fy, cx, cy } = s.camera;
      const projectWith = (Rcl, t) => (q) => {
        const c = add(apply(Rcl, q), t);
        return c[2] > 0.3 ? [fx * c[0] / c[2] + cx, fy * c[1] / c[2] + cy, c[2]] : null;
      };
      const inImage = (uv) => uv && uv[0] >= 0 && uv[0] < width && uv[1] >= 0 && uv[1] < height;
      this.keyframes = s.keyframes.map((k) => {
        let sample = 0;
        this.data.forEach((d, i) => { if (Math.abs(d.t - k.time_s) < Math.abs(this.data[sample].t - k.time_s)) sample = i; });
        // The image as a canvas, and the scan's pixels with each extrinsic.
        const bytes = atob(k.image_mono8_base64), image = document.createElement("canvas");
        image.width = width; image.height = height;
        const ctx = image.getContext("2d"), pixels = ctx.createImageData(width, height);
        for (let i = 0; i < width * height; i++) {
          const v = bytes.charCodeAt(i);
          pixels.data[4*i] = pixels.data[4*i+1] = pixels.data[4*i+2] = v; pixels.data[4*i+3] = 255;
        }
        ctx.putImageData(pixels, 0, 0);
        // The scan (faint) and its depth-edge points, the ones the check scores against the image's edges.
        const uvScan = k.lidar_points_m.map(projectWith(this.Rtrue, this.lever)).filter(inImage);
        const uvTrue = k.lidar_edge_points_m.map(projectWith(this.Rtrue, this.lever));
        const uvDep = k.lidar_edge_points_m.map(projectWith(this.Rdep, this.leverDeployed));
        const gaps = [];
        uvTrue.forEach((a, i) => { const b = uvDep[i]; if (inImage(a) && b) gaps.push(Math.hypot(a[0]-b[0], a[1]-b[1])); });
        return { ...k, sample, image, uvScan, uvTrue: uvTrue.filter(inImage), uvDep: uvDep.filter(inImage),
          value: gaps.reduce((a, b) => a + b, 0) / (gaps.length || 1) };
      });
      this.series = this.keyframes.map((k) => [k.time_s, k.value]);
      this.plotLabel = (max) => `edge points moved by the deployed extrinsic (0 – ${max.toFixed(1)} px, mean per keyframe)`;
      this.room = s.room; this.obstacles = s.obstacles;
      const [lo, hi] = s.room;
      this.center = lo.map((v, k) => (v + hi[k]) / 2);
      this.extent = Math.max(...hi.map((v, k) => v - lo[k]));
      this.floor = lo[2];
      this.axisLength = 0.25;
      this.modelScale = 1;
    }

    setPlaying(on) {
      this.playing = on && !!this.data;
      this.playButton.textContent = this.playing ? "❚❚" : "▶";
      if (!this.playing) return;
      let last = performance.now(), clock = this.data[this.index].t;
      const step = (now) => {
        if (!this.playing) return;
        clock += (now - last) / 1000 * Number(this.speed.value); last = now;
        if (clock > this.data[this.data.length - 1].t) clock = this.data[0].t;
        while (this.index < this.data.length - 1 && this.data[this.index + 1].t <= clock) this.index++;
        if (this.data[this.index].t > clock) this.index = 0;
        this.time.value = String(this.index);
        this.draw();
        requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    }

    bindOrbit() {
      const pointers = new Map(); let pinch = null;
      this.canvas.addEventListener("pointerdown", (e) => { this.canvas.setPointerCapture(e.pointerId); pointers.set(e.pointerId, [e.clientX, e.clientY]); });
      this.canvas.addEventListener("pointermove", (e) => {
        if (!pointers.has(e.pointerId)) return;
        const [x0, y0] = pointers.get(e.pointerId); pointers.set(e.pointerId, [e.clientX, e.clientY]);
        if (pointers.size === 2) {
          const [a, b] = [...pointers.values()], d = Math.hypot(a[0]-b[0], a[1]-b[1]);
          if (pinch) this.zoom(pinch / d); pinch = d; return;
        }
        this.view.yaw -= (e.clientX - x0) * 0.01;
        this.view.pitch = Math.max(-1.45, Math.min(1.45, this.view.pitch + (e.clientY - y0) * 0.01));
        this.draw();
      });
      const up = (e) => { pointers.delete(e.pointerId); pinch = null; };
      this.canvas.addEventListener("pointerup", up); this.canvas.addEventListener("pointercancel", up);
      this.canvas.addEventListener("wheel", (e) => { e.preventDefault(); this.zoom(Math.exp(e.deltaY * 0.001)); }, { passive: false });
    }
    defaultDistance() {
      if (this.mode === "lidar" || this.mode === "camera") return this.follow.checked ? 3.5 : 1.1 * this.extent;
      return this.follow.checked ? 0.45 * this.modelScale : 1.25 * this.extent + 0.6;
    }
    zoom(factor) { this.view.distance = Math.max(0.15, Math.min(60, this.view.distance * factor)); this.draw(); }

    camera(width, height) {
      const { yaw, pitch, distance } = this.view;
      const c = this.follow.checked && this.data ? this.data[this.index].p : this.center || [0, 0, 0];
      const eye = [c[0] + distance * Math.cos(pitch) * Math.cos(yaw), c[1] + distance * Math.cos(pitch) * Math.sin(yaw), c[2] + distance * Math.sin(pitch)];
      const f = [c[0]-eye[0], c[1]-eye[1], c[2]-eye[2]], fl = norm(f); const fw = scale(f, 1 / fl);
      let r = [fw[1], -fw[0], 0]; const rl = norm(r) || 1; r = scale(r, 1 / rl);
      const u = [r[1]*fw[2] - r[2]*fw[1], r[2]*fw[0] - r[0]*fw[2], r[0]*fw[1] - r[1]*fw[0]];
      const focal = height / (2 * Math.tan(0.45));
      const project = (p) => {
        const d = [p[0]-eye[0], p[1]-eye[1], p[2]-eye[2]];
        const z = d[0]*fw[0] + d[1]*fw[1] + d[2]*fw[2];
        if (z < 0.05) return null;
        return [width / 2 + focal * (d[0]*r[0] + d[1]*r[1] + d[2]*r[2]) / z, height / 2 - focal * (d[0]*u[0] + d[1]*u[1] + d[2]*u[2]) / z, z];
      };
      project.eye = eye;
      return project;
    }

    draw() {
      const canvas = this.canvas, dpr = window.devicePixelRatio || 1;
      const width = canvas.clientWidth, height = canvas.clientHeight;
      if (!width || !height) return;
      if (canvas.width !== Math.round(width * dpr)) { canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr); }
      const g = canvas.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
      const css = getComputedStyle(this.root), color = (name) => css.getPropertyValue(name).trim();
      g.fillStyle = color("--bg"); g.fillRect(0, 0, width, height);
      if (!this.data) {
        g.fillStyle = color("--muted"); g.font = "14px Inter, sans-serif"; g.textAlign = "center";
        g.fillText("Run a check to see the rig in 3D.", width / 2, height / 2); this.drawPlot(); return;
      }
      const project = this.camera(width, height);
      const line = (a, b, stroke, lineWidth = 1, dash = []) => {
        const p = project(a), q = project(b); if (!p || !q) return;
        g.strokeStyle = stroke; g.lineWidth = lineWidth; g.setLineDash(dash);
        g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); g.stroke(); g.setLineDash([]);
      };
      const polygon = (points, fill, stroke, alpha = 1, dash = []) => {
        const q = points.map(project); if (q.some((v) => !v)) return;
        g.beginPath(); q.forEach((v, i) => (i ? g.lineTo(v[0], v[1]) : g.moveTo(v[0], v[1]))); g.closePath();
        g.globalAlpha = alpha; if (fill) { g.fillStyle = fill; g.fill(); }
        g.globalAlpha = 1; if (stroke) { g.strokeStyle = stroke; g.lineWidth = 1; g.setLineDash(dash); g.stroke(); g.setLineDash([]); }
      };
      // Solid models: back faces culled, the rest painted far to near with simple lighting.
      const faces = [];
      const addModel = (model, origin, R, k) => {
        for (const face of model) {
          const points = face.points.map((v) => add(origin, scale(apply(R, v), k))), n = apply(R, face.normal);
          const centre = scale(points.reduce(add), 1 / points.length), view = sub(centre, project.eye);
          if (n[0]*view[0] + n[1]*view[1] + n[2]*view[2] >= 0) continue;
          const projected = project(centre); if (!projected) continue;
          const light = 0.55 + 0.45 * Math.max(0, n[0]*LIGHT[0] + n[1]*LIGHT[1] + n[2]*LIGHT[2]);
          faces.push({ points, depth: projected[2], fill: shade(face.color, light) });
        }
      };
      const paintModels = () => faces.sort((a, b) => b.depth - a.depth).forEach((f) => polygon(f.points, f.fill, "rgba(15,23,42,.45)"));
      const ghost = (edges, origin, R, k) => edges.forEach(([a, b]) => line(add(origin, scale(apply(R, a), k)), add(origin, scale(apply(R, b), k)), color("--fail"), 1.5, [4, 3]));
      const axes = (origin, R, length) => {
        for (let axis = 0; axis < 3; axis++) {
          const e = [0, 0, 0]; e[axis] = 1;
          line(origin, add(origin, scale(apply(R, e), length)), AXIS_COLORS[axis], 1.5);
        }
      };
      // Floor grid.
      const step = Math.pow(10, Math.floor(Math.log10(this.extent))) / 2, half = Math.ceil(this.extent / step) * step;
      for (let s = -half; s <= half + 1e-9; s += step) {
        line([this.center[0]+s, this.center[1]-half, this.floor], [this.center[0]+s, this.center[1]+half, this.floor], color("--line"));
        line([this.center[0]-half, this.center[1]+s, this.floor], [this.center[0]+half, this.center[1]+s, this.floor], color("--line"));
      }
      // Path: the whole recording faint, the last few seconds strong, with a shadow on the floor.
      const current = this.data[this.index];
      for (let i = 1; i < this.data.length; i++) {
        const a = this.data[i-1], b = this.data[i], recent = i <= this.index && current.t - b.t < 4;
        line(a.path, b.path, recent ? color("--text") : color("--muted"), recent ? 2 : 1);
      }
      line([current.path[0], current.path[1], this.floor], current.path, color("--muted"), 1, [3, 4]);
      const context = { g, line, polygon, addModel, paintModels, ghost, axes, color, project, current };
      if (this.mode === "lidar") this.drawLidar(context);
      else if (this.mode === "camera") { this.drawCamera(context); this.drawOverlay(); }
      else this.drawRadar(context);
      this.drawPlot();
    }

    drawRadar({ line, polygon, addModel, paintModels, ghost, axes, color, project, current, g }) {
      // The rig, enlarged by k about the IMU: IMU and radar models, the mounting bar, the radar's
      // field of view, and a ghost of the radar where the deployed calibration puts it.
      const k = this.modelScale, L = this.axisLength;
      const Rradar = mul(current.R, this.Rtrue), Rghost = mul(current.R, this.Rdep);
      const radar = add(current.p, scale(apply(current.R, this.lever), k));
      const fov = (R, fill, stroke, alpha, dash) => {
        const range = RADAR_FOV.range * L, a = Math.tan(RADAR_FOV.azimuthDeg * Math.PI / 180), e = Math.tan(RADAR_FOV.elevationDeg * Math.PI / 180);
        const far = [[1, a, e], [1, -a, e], [1, -a, -e], [1, a, -e]].map((v) => add(radar, scale(apply(R, v), range)));
        for (let i = 0; i < 4; i++) polygon([radar, far[i], far[(i + 1) % 4]], fill, stroke, alpha, dash);
      };
      fov(Rradar, color("--accent"), null, 0.08);
      fov(Rghost, null, color("--fail"), 1, [4, 4]);
      line(current.p, radar, "#64748b", 5);  // mounting bar (the lever arm)
      addModel(IMU_MODEL, current.p, current.R, k);
      addModel(RADAR_MODEL, radar, Rradar, k);
      paintModels();
      ghost(boxEdges(RADAR_HOUSING), radar, Rghost, k);
      axes(current.p, current.R, L * 0.45);
      axes(radar, Rradar, L * 0.6);
      // Velocity arrows: 1 s of motion, from the radar.
      const arrow = (from, vector, stroke) => {
        const to = add(from, vector), p = project(from), q = project(to); if (!p || !q) return;
        line(from, to, stroke, 3);
        const angle = Math.atan2(q[1]-p[1], q[0]-p[0]), size = 9;
        g.fillStyle = stroke; g.beginPath(); g.moveTo(q[0], q[1]);
        g.lineTo(q[0] - size*Math.cos(angle - 0.4), q[1] - size*Math.sin(angle - 0.4));
        g.lineTo(q[0] - size*Math.cos(angle + 0.4), q[1] - size*Math.sin(angle + 0.4)); g.fill();
      };
      arrow(radar, current.vDep, color("--fail"));
      arrow(radar, current.vTrue, color("--accent"));
      this.readout.innerHTML = `t = ${current.t.toFixed(1)} s · radar speed ${current.speed.toFixed(2)} m/s<br>` +
        `angle between the arrows <b>${current.value.toFixed(2)}°</b><br><span style="opacity:.7">sensors and lever arm drawn ×${k}</span>`;
    }

    drawLidar({ g, line, addModel, paintModels, ghost, axes, color, project, current }) {
      // The room's outline: walls and the boxes the scans hit.
      const outline = (lo, hi, stroke) => boxEdges({ c: lo.map((v, k) => (v + hi[k]) / 2), h: lo.map((v, k) => (hi[k] - v) / 2) }).forEach(([a, b]) => line(a, b, stroke, 1));
      outline(this.room[0], this.room[1], color("--line"));
      this.obstacles.forEach(([lo, hi]) => outline(lo, hi, color("--muted")));
      // The latest keyframe at or before now, with the reference pose of its own scan.
      let keyframe = this.keyframes[0];
      for (const k of this.keyframes) if (k.time_s <= current.t + 1e-6) keyframe = k;
      const pose = this.data[keyframe.sample], Rw = pose.R, p = pose.p;
      const dots = (points, toWorld, fill, size) => {
        g.fillStyle = fill;
        for (const q of points) { const s = project(toWorld(q)); if (s) g.fillRect(s[0] - size / 2, s[1] - size / 2, size, size); }
      };
      dots(keyframe.reference_points_m, (q) => add(p, apply(Rw, q)), color("--text"), 2);
      dots(keyframe.target_points_m, (q) => add(p, apply(Rw, add(apply(this.Rtrue, q), this.lever))), color("--accent"), 2.5);
      dots(keyframe.target_points_m, (q) => add(p, apply(Rw, add(apply(this.Rdep, q), this.leverDeployed))), color("--fail"), 2);
      // The rig at the shown time: the reference LiDAR, the second one on its true extrinsic and a
      // ghost of it where the deployed extrinsic puts it.
      const R2 = mul(current.R, this.Rtrue), p2 = add(current.p, apply(current.R, this.lever));
      const Rg = mul(current.R, this.Rdep), pg = add(current.p, apply(current.R, this.leverDeployed));
      line(current.p, p2, "#64748b", 4);  // mounting bar
      addModel(LIDAR_MODEL, current.p, current.R, 1);
      addModel(LIDAR_MODEL, p2, R2, 1);
      paintModels();
      ghost(prismEdges(PUCK), pg, Rg, 1);
      axes(current.p, current.R, this.axisLength);
      axes(p2, R2, this.axisLength);
      this.readout.innerHTML = `t = ${current.t.toFixed(1)} s · clouds of the scan at ${keyframe.time_s.toFixed(1)} s<br>` +
        `deployed extrinsic moves the second LiDAR's points by <b>${keyframe.value.toFixed(1)} cm</b> (mean)<br><span style="opacity:.7">sensors at real size</span>`;
    }

    // The keyframe at or before the shown time.
    keyframeNow(current) {
      let keyframe = this.keyframes[0];
      for (const k of this.keyframes) if (k.time_s <= current.t + 1e-6) keyframe = k;
      return keyframe;
    }

    drawCamera({ g, line, polygon, addModel, paintModels, axes, color, project, current }) {
      const outline = (lo, hi, stroke) => boxEdges({ c: lo.map((v, k) => (v + hi[k]) / 2), h: lo.map((v, k) => (hi[k] - v) / 2) }).forEach(([a, b]) => line(a, b, stroke, 1));
      outline(this.room[0], this.room[1], color("--line"));
      this.obstacles.forEach(([lo, hi]) => outline(lo, hi, color("--muted")));
      const keyframe = this.keyframeNow(current), pose = this.data[keyframe.sample];
      g.fillStyle = color("--muted");
      for (const q of keyframe.lidar_points_m) {
        const s = project(add(pose.p, apply(pose.R, q))); if (s) g.fillRect(s[0] - 1, s[1] - 1, 2, 2);
      }
      // The camera on the LiDAR with each extrinsic: the true one solid, the deployed one a ghost.
      const placed = (m) => ({ R: mul(current.R, m.R), p: add(current.p, apply(current.R, m.origin)) });
      const camTrue = placed(this.mountTrue), camDep = placed(this.mountDep);
      const { width, height, fx, fy, cx, cy } = this.intrinsics;
      const frustum = (cam) => [[0, 0], [width, 0], [width, height], [0, height]].map(([u, v]) =>
        add(cam.p, apply(cam.R, scale([(u - cx) / fx, (v - cy) / fy, 1], FRUSTUM_RANGE))));
      const far = frustum(camTrue), ghost = frustum(camDep);
      for (let i = 0; i < 4; i++) polygon([camTrue.p, far[i], far[(i + 1) % 4]], color("--accent"), null, 0.1);
      polygon(far, null, color("--accent"));
      for (let i = 0; i < 4; i++) line(camDep.p, ghost[i], color("--fail"), 1.5, [4, 3]);
      polygon(ghost, null, color("--fail"), 1, [4, 3]);
      line(current.p, camTrue.p, "#64748b", 4);  // mounting bracket
      addModel(LIDAR_MODEL, current.p, current.R, 1);
      addModel(CAMERA_MODEL, camTrue.p, camTrue.R, 1);
      paintModels();
      axes(current.p, current.R, this.axisLength);
      axes(camTrue.p, camTrue.R, this.axisLength);
      this.readout.innerHTML = `t = ${current.t.toFixed(1)} s · image and scan at ${keyframe.time_s.toFixed(1)} s<br>` +
        `deployed extrinsic moves the edges by <b>${keyframe.value.toFixed(1)} px</b> (mean)<br><span style="opacity:.7">sensors at real size; camera axes: z forward</span>`;
    }

    // The keyframe image with the scan projected into it (faint), and its depth-edge points: teal with
    // the true extrinsic, red with the deployed one.
    drawOverlay() {
      const canvas = this.overlay, dpr = window.devicePixelRatio || 1, width = canvas.clientWidth;
      if (!width || !this.data) return;
      const { width: w, height: h } = this.intrinsics, height = Math.round(width * h / w);
      canvas.style.height = height + "px";
      if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
        canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
      }
      const g = canvas.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
      const keyframe = this.keyframeNow(this.data[this.index]), k = width / w;
      g.imageSmoothingEnabled = true; g.drawImage(keyframe.image, 0, 0, width, height);
      const css = getComputedStyle(this.root);
      const dots = (uv, fill, size) => { g.fillStyle = fill; for (const [u, v] of uv) g.fillRect(u * k - size / 2, v * k - size / 2, size, size); };
      dots(keyframe.uvScan, "rgba(250,204,21,.5)", 1.5);
      dots(keyframe.uvDep, css.getPropertyValue("--fail").trim(), 3.5);
      dots(keyframe.uvTrue, css.getPropertyValue("--accent").trim(), 3.5);
      g.fillStyle = "rgba(15,23,42,.7)"; g.fillRect(0, 0, width, 22);
      g.fillStyle = "#fff"; g.font = "12px Inter, sans-serif";
      g.fillText(`camera image at ${keyframe.time_s.toFixed(1)} s · LiDAR scan (faint) and its depth edges projected into it`, 8, 15);
    }

    // The plotted series over the recording, with the cursor at the shown time.
    drawPlot() {
      const canvas = this.plot, dpr = window.devicePixelRatio || 1, width = canvas.clientWidth, height = canvas.clientHeight;
      if (!width) return;
      if (canvas.width !== Math.round(width * dpr)) { canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr); }
      const g = canvas.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, width, height);
      const css = getComputedStyle(this.root);
      g.fillStyle = css.getPropertyValue("--muted"); g.font = "11px Inter, sans-serif";
      if (!this.data) return;
      const max = Math.max(0.5, ...this.series.map((v) => v[1]));
      const pad = 6, t0 = this.data[0].t, t1 = this.data[this.data.length - 1].t;
      const x = (t) => pad + (t - t0) / ((t1 - t0) || 1) * (width - 2 * pad), y = (v) => height - 14 - v / max * (height - 32);
      g.fillText(this.plotLabel(max), pad, 11);
      g.strokeStyle = css.getPropertyValue("--fail"); g.lineWidth = 1.5; g.beginPath();
      this.series.forEach(([t, v], i) => (i ? g.lineTo(x(t), y(v)) : g.moveTo(x(t), y(v)))); g.stroke();
      const c = this.data[this.index]; g.strokeStyle = css.getPropertyValue("--text"); g.lineWidth = 1;
      g.beginPath(); g.moveTo(x(c.t), 14); g.lineTo(x(c.t), height - 14); g.stroke();
      g.fillText(`${t0.toFixed(0)} s`, pad, height - 2); g.textAlign = "right"; g.fillText(`${t1.toFixed(0)} s`, width - pad, height - 2); g.textAlign = "left";
    }
  }
  window.CalibrexSimScene = SimScene;
})();
