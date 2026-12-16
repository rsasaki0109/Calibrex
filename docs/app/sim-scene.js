// 3D view of app/simulate.html: the simulated hand-held IMU + 4D radar rig moving along its path.
//
// Dependency-free canvas renderer (perspective, drag to orbit, wheel or pinch to zoom). For each
// radar scan of the reply's simulation.scene it draws the IMU pose, the radar mounted with the
// true rotation (solid axes) and with the deployed one (dashed axes), and the radar-measured ego
// velocity turned into the world with each: v_world = R_world_imu R_imu_radar v_radar. The angle
// between the two arrows is the calibration error as the data sees it; it vanishes when the
// velocity lies along the error's rotation axis, which is why the check needs varied motion.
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
  const apply = (R, v) => [0, 1, 2].map((i) => R[3*i]*v[0] + R[3*i+1]*v[1] + R[3*i+2]*v[2]);
  const add = (a, b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
  const scale = (a, s) => [a[0]*s, a[1]*s, a[2]*s];
  const norm = (a) => Math.hypot(a[0], a[1], a[2]);
  const angleDeg = (a, b) => {
    const d = (a[0]*b[0] + a[1]*b[1] + a[2]*b[2]) / ((norm(a) * norm(b)) || 1);
    return Math.acos(Math.max(-1, Math.min(1, d))) * 180 / Math.PI;
  };
  const AXIS_COLORS = ["#ef4444", "#22c55e", "#3b82f6"];

  // Sensor models in their own frames, in metres at real size (the page draws them enlarged).
  // A box is {c: centre, h: half sizes, color, faces?: {"+x": color, ...}}. The radar looks along
  // its +x axis (the simulator's points lie at x = 1..12 m), the IMU's top face is +z.
  const IMU_MODEL = [
    { c: [0, 0, 0], h: [0.02, 0.02, 0.0075], color: "#1e293b", faces: { "+z": "#334155" } },
    { c: [0.013, 0.013, 0.0085], h: [0.004, 0.004, 0.001], color: "#f8fafc" },  // pin-1 mark: +x +y corner
  ];
  const RADAR_MODEL = [
    { c: [-0.015, 0, 0], h: [0.015, 0.05, 0.035], color: "#cbd5e1", faces: { "+x": "#0d9488" } },  // housing, radome at +x
    { c: [-0.036, 0, -0.018], h: [0.006, 0.014, 0.009], color: "#475569" },  // connector at the back
  ];
  const RADAR_FOV = { range: 2.5, azimuthDeg: 50, elevationDeg: 15 };  // range in axis lengths (drawn, not the real range)
  // Box corners: index = 4*(x>0) + 2*(y>0) + (z>0); each face lists its corners and outward normal.
  const BOX_FACES = [
    ["-x", [0, 1, 3, 2], [-1, 0, 0]], ["+x", [4, 6, 7, 5], [1, 0, 0]],
    ["-y", [0, 4, 5, 1], [0, -1, 0]], ["+y", [2, 3, 7, 6], [0, 1, 0]],
    ["-z", [0, 2, 6, 4], [0, 0, -1]], ["+z", [1, 5, 7, 3], [0, 0, 1]],
  ];
  const BOX_EDGES = [[0, 1], [1, 3], [3, 2], [2, 0], [4, 5], [5, 7], [7, 6], [6, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
  const LIGHT = (() => { const l = [0.35, 0.25, 0.9], n = Math.hypot(...l); return l.map((v) => v / n); })();
  const shade = (hex, factor) => {
    const n = parseInt(hex.slice(1), 16), c = [n >> 16, (n >> 8) & 255, n & 255].map((v) => Math.round(Math.min(255, v * factor)));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  };
  // World corners of a model box: origin + k R (c + corner offset).
  const boxCorners = (box, origin, R, k) => Array.from({ length: 8 }, (_, i) => {
    const local = [0, 1, 2].map((a) => box.c[a] + (i & (4 >> a) ? box.h[a] : -box.h[a]));
    return add(origin, scale(apply(R, local), k));
  });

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
        <canvas class="scene-plot" height="70" role="img" aria-label="Angle between the two velocity arrows over the recording"></canvas>
        <div class="scene-legend">
          <span><i style="background:var(--accent)"></i>radar velocity, true mounting</span>
          <span><i style="background:var(--fail)"></i>radar velocity, deployed mounting</span>
          <span><i class="dash" style="--dash:var(--fail)"></i>radar at the deployed mounting</span>
          <span><i style="background:var(--accent);opacity:.35"></i>radar field of view</span>
          <span><b style="color:#ef4444">x</b> <b style="color:#22c55e">y</b> <b style="color:#3b82f6">z</b> axes · drag to orbit, scroll to zoom</span>
        </div>`;
      this.canvas = root.querySelector(".scene-canvas");
      this.plot = root.querySelector(".scene-plot");
      this.readout = root.querySelector(".scene-readout");
      this.time = root.querySelector(".scene-time");
      this.playButton = root.querySelector(".scene-play");
      this.speed = root.querySelector(".scene-speed");
      this.view = { yaw: -0.9, pitch: 0.55, distance: 6 };
      this.index = 0; this.playing = false; this.data = null;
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
      const s = simulation.scene, Rtrue = quatToR(simulation.truth.rotation_quat_xyzw);
      const Rdep = quatToR(simulation.deployed.rotation_quat_xyzw), lever = simulation.truth.translation_m;
      this.Rtrue = Rtrue; this.Rdep = Rdep;
      this.data = s.times_s.map((t, i) => {
        const Rwi = quatToR(s.imu_quat_xyzw[i]), p = s.imu_position_m[i], v = s.radar_velocity_mps[i];
        const vTrue = apply(mul(Rwi, Rtrue), v), vDep = apply(mul(Rwi, Rdep), v);
        return { t, p, Rwi, radar: add(p, apply(Rwi, lever)), vTrue, vDep, gap: angleDeg(vTrue, vDep), speed: norm(v) };
      });
      const lo = [0, 1, 2].map((k) => Math.min(...this.data.map((d) => d.p[k])));
      const hi = [0, 1, 2].map((k) => Math.max(...this.data.map((d) => d.p[k])));
      this.center = lo.map((v, k) => (v + hi[k]) / 2);
      this.extent = Math.max(0.6, ...hi.map((v, k) => v - lo[k]));
      this.floor = lo[2] - 0.25 * this.extent;
      this.axisLength = Math.max(0.12, 0.12 * this.extent);
      // Sensors are a few centimetres across, the path metres: draw the rig (models, lever arm)
      // enlarged about the IMU so the radar is about 0.7 axis lengths wide. The path stays real.
      this.modelScale = Math.max(1, Math.round(7 * this.axisLength * 2) / 2);
      this.lever = lever;
      this.view.distance = this.defaultDistance();
      this.maxGap = Math.max(0.5, ...this.data.map((d) => d.gap));
      this.time.max = String(this.data.length - 1);
      this.index = Math.min(this.index, this.data.length - 1);
      this.time.value = String(this.index);
      this.draw();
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
    defaultDistance() { return this.follow.checked ? 0.45 * this.modelScale : 1.25 * this.extent + 0.6; }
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
      const arrow = (from, vector, stroke) => {
        const to = add(from, vector), p = project(from), q = project(to); if (!p || !q) return;
        line(from, to, stroke, 3);
        const angle = Math.atan2(q[1]-p[1], q[0]-p[0]), size = 9;
        g.fillStyle = stroke; g.beginPath(); g.moveTo(q[0], q[1]);
        g.lineTo(q[0] - size*Math.cos(angle - 0.4), q[1] - size*Math.sin(angle - 0.4));
        g.lineTo(q[0] - size*Math.cos(angle + 0.4), q[1] - size*Math.sin(angle + 0.4)); g.fill();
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
        line(a.radar, b.radar, recent ? color("--text") : color("--muted"), recent ? 2 : 1);
      }
      line([current.radar[0], current.radar[1], this.floor], current.radar, color("--muted"), 1, [3, 4]);
      // The rig, enlarged by k about the IMU: IMU and radar models, the mounting bar, the radar's
      // field of view, and a ghost of the radar where the deployed calibration puts it.
      const k = this.modelScale, L = this.axisLength;
      const Rradar = mul(current.Rwi, this.Rtrue), Rghost = mul(current.Rwi, this.Rdep);
      const radar = add(current.p, scale(apply(current.Rwi, this.lever), k));
      const polygon = (points, fill, stroke, alpha = 1, dash = []) => {
        const q = points.map(project); if (q.some((v) => !v)) return;
        g.beginPath(); q.forEach((v, i) => (i ? g.lineTo(v[0], v[1]) : g.moveTo(v[0], v[1]))); g.closePath();
        g.globalAlpha = alpha; if (fill) { g.fillStyle = fill; g.fill(); }
        g.globalAlpha = 1; if (stroke) { g.strokeStyle = stroke; g.lineWidth = 1; g.setLineDash(dash); g.stroke(); g.setLineDash([]); }
      };
      const fov = (R, fill, stroke, alpha, dash) => {
        const range = RADAR_FOV.range * this.axisLength, a = Math.tan(RADAR_FOV.azimuthDeg * Math.PI / 180), e = Math.tan(RADAR_FOV.elevationDeg * Math.PI / 180);
        const far = [[1, a, e], [1, -a, e], [1, -a, -e], [1, a, -e]].map((v) => add(radar, scale(apply(R, v), range)));
        for (let i = 0; i < 4; i++) polygon([radar, far[i], far[(i + 1) % 4]], fill, stroke, alpha, dash);
      };
      fov(Rradar, color("--accent"), null, 0.08);
      fov(Rghost, null, color("--fail"), 1, [4, 4]);
      line(current.p, radar, "#64748b", 5);  // mounting bar (the lever arm)
      // Solid models: back faces culled, the rest painted far to near with simple lighting.
      const faces = [];
      const addModel = (model, origin, R) => {
        for (const box of model) {
          const corners = boxCorners(box, origin, R, k);
          for (const [name, index, normal] of BOX_FACES) {
            const points = index.map((i) => corners[i]), n = apply(R, normal);
            const centre = scale(points.reduce(add), 0.25), view = [0, 1, 2].map((a) => centre[a] - project.eye[a]);
            if (n[0]*view[0] + n[1]*view[1] + n[2]*view[2] >= 0) continue;
            const projected = project(centre); if (!projected) continue;
            const light = 0.55 + 0.45 * Math.max(0, n[0]*LIGHT[0] + n[1]*LIGHT[1] + n[2]*LIGHT[2]);
            faces.push({ points, depth: projected[2], fill: shade((box.faces && box.faces[name]) || box.color, light) });
          }
        }
      };
      addModel(IMU_MODEL, current.p, current.Rwi);
      addModel(RADAR_MODEL, radar, Rradar);
      faces.sort((a, b) => b.depth - a.depth).forEach((f) => polygon(f.points, f.fill, "rgba(15,23,42,.45)"));
      const ghost = boxCorners(RADAR_MODEL[0], radar, Rghost, k);
      for (const [a, b] of BOX_EDGES) line(ghost[a], ghost[b], color("--fail"), 1.5, [4, 3]);
      for (let axis = 0; axis < 3; axis++) {
        const e = [0, 0, 0]; e[axis] = 1;
        line(current.p, add(current.p, scale(apply(current.Rwi, e), L * 0.45)), AXIS_COLORS[axis], 1.5);
        line(radar, add(radar, scale(apply(Rradar, e), L * 0.6)), AXIS_COLORS[axis], 1.5);
      }
      // Velocity arrows: 1 s of motion, from the radar.
      arrow(radar, current.vDep, color("--fail"));
      arrow(radar, current.vTrue, color("--accent"));
      this.readout.innerHTML = `t = ${current.t.toFixed(1)} s · radar speed ${current.speed.toFixed(2)} m/s<br>` +
        `angle between the arrows <b>${current.gap.toFixed(2)}°</b><br><span style="opacity:.7">sensors and lever arm drawn ×${k}</span>`;
      this.drawPlot();
    }

    // The angle between the two arrows over the recording, with the cursor at the shown scan.
    drawPlot() {
      const canvas = this.plot, dpr = window.devicePixelRatio || 1, width = canvas.clientWidth, height = canvas.clientHeight;
      if (!width) return;
      if (canvas.width !== Math.round(width * dpr)) { canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr); }
      const g = canvas.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, width, height);
      const css = getComputedStyle(this.root);
      g.fillStyle = css.getPropertyValue("--muted"); g.font = "11px Inter, sans-serif";
      if (!this.data) return;
      const pad = 6, t0 = this.data[0].t, t1 = this.data[this.data.length - 1].t;
      const x = (t) => pad + (t - t0) / ((t1 - t0) || 1) * (width - 2 * pad), y = (v) => height - 14 - v / this.maxGap * (height - 32);
      g.fillText(`angle between the arrows (0 – ${this.maxGap.toFixed(1)}°) over the recording`, pad, 11);
      g.strokeStyle = css.getPropertyValue("--fail"); g.lineWidth = 1.5; g.beginPath();
      this.data.forEach((d, i) => (i ? g.lineTo(x(d.t), y(d.gap)) : g.moveTo(x(d.t), y(d.gap)))); g.stroke();
      const c = this.data[this.index]; g.strokeStyle = css.getPropertyValue("--text"); g.lineWidth = 1;
      g.beginPath(); g.moveTo(x(c.t), 14); g.lineTo(x(c.t), height - 14); g.stroke();
      g.fillText(`${t0.toFixed(0)} s`, pad, height - 2); g.textAlign = "right"; g.fillText(`${t1.toFixed(0)} s`, width - pad, height - 2); g.textAlign = "left";
    }
  }
  window.CalibrexSimScene = SimScene;
})();
