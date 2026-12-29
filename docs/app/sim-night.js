// A dark, solid look for the simulator's 3D scenes: the hall with lit floor, walls and boxes, point
// clouds coloured by height and hidden behind what stands in front of them, and the camera's picture
// on its image plane. Canvas only, no dependencies; sim-scene.js has the sensor models.
//
// Everything is in world coordinates (metres, z up). A view is { eye, target, up, fov } (fov: the
// vertical field of view in radians); haze (default 1) stretches how far one sees, for a view from afar.
"use strict";
(() => {
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const unit = (a) => scale(a, 1 / (Math.hypot(...a) || 1));
  const apply = (R, v) => [0, 1, 2].map((i) => R[3 * i] * v[0] + R[3 * i + 1] * v[1] + R[3 * i + 2] * v[2]);
  const mix = (a, b, t) => a + (b - a) * t;
  const mixRgb = (a, b, t) => [mix(a[0], b[0], t), mix(a[1], b[1], t), mix(a[2], b[2], t)];
  const rgb = (c, alpha = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${alpha})`;
  const hex = (h) => { const n = parseInt(h.slice(1), 16); return [n >> 16, (n >> 8) & 255, n & 255]; };

  const FOG = [7, 14, 26];
  const FOG_M = 26;             // m: how far the fog takes to swallow a surface
  const LIGHT = unit([0.35, 0.25, 0.9]);
  // Cloud colours by height: indigo floor, blue, pale gold ceiling. Teal and red are kept for the
  // true and the deployed calibration.
  const HEIGHT_COLORS = [[88, 80, 200], [74, 134, 246], [120, 200, 255], [240, 236, 190], [252, 211, 120]];
  const heightColor = (t) => {
    const x = Math.max(0, Math.min(0.9999, t)) * (HEIGHT_COLORS.length - 1), i = Math.floor(x);
    return mixRgb(HEIGHT_COLORS[i], HEIGHT_COLORS[i + 1], x - i);
  };
  const NEAR = 0.03;

  class NightRenderer {
    constructor(canvas) { this.canvas = canvas; this.g = canvas.getContext("2d"); }

    begin(view, width, height) {
      const g = this.g;
      this.width = width; this.height = height; this.eye = view.eye; this.haze = view.haze || 1;
      this.forward = unit(sub(view.target, view.eye));
      this.right = unit(cross(this.forward, view.up || [0, 0, 1]));
      this.upward = cross(this.right, this.forward);
      this.focal = height / (2 * Math.tan((view.fov || 0.9) / 2));
      const sky = g.createLinearGradient(0, 0, 0, height);
      sky.addColorStop(0, "#050a14"); sky.addColorStop(0.6, "#0a1626"); sky.addColorStop(1, "#0a1a26");
      g.globalAlpha = 1; g.globalCompositeOperation = "source-over"; g.fillStyle = sky; g.fillRect(0, 0, width, height);
    }
    toCamera(p) { const d = sub(p, this.eye); return [dot(d, this.right), dot(d, this.upward), dot(d, this.forward)]; }
    toScreen(c) { return [this.width / 2 + this.focal * c[0] / c[2], this.height / 2 - this.focal * c[1] / c[2]]; }
    project(p) { const c = this.toCamera(p); return c[2] > NEAR ? [...this.toScreen(c), c[2]] : null; }
    // Fades a colour into the fog with its distance (m).
    fog(color, distance) { return mixRgb(color, FOG, 1 - Math.exp(-((distance / (FOG_M * this.haze)) ** 1.6))); }

    // A polygon clipped at the near plane, so a floor that runs behind the viewer still draws.
    polygon(points, fill, stroke = null, lineWidth = 1, alpha = 1, dash = null) {
      const cam = points.map((p) => this.toCamera(p)), clipped = [];
      cam.forEach((a, i) => {
        const b = cam[(i + 1) % cam.length];
        if (a[2] > NEAR) clipped.push(a);
        if ((a[2] > NEAR) !== (b[2] > NEAR)) {
          const t = (NEAR - a[2]) / (b[2] - a[2]);
          clipped.push([mix(a[0], b[0], t), mix(a[1], b[1], t), NEAR]);
        }
      });
      if (clipped.length < 3) return;
      const g = this.g;
      g.globalAlpha = alpha; g.beginPath();
      clipped.forEach((c, i) => { const [x, y] = this.toScreen(c); if (i) g.lineTo(x, y); else g.moveTo(x, y); });
      g.closePath();
      if (fill) { g.fillStyle = fill; g.fill(); }
      if (stroke) { g.strokeStyle = stroke; g.lineWidth = lineWidth; g.setLineDash(dash || []); g.stroke(); g.setLineDash([]); }
      g.globalAlpha = 1;
    }
    line(a, b, stroke, lineWidth = 1, alpha = 1, dash = null) {
      let p = this.toCamera(a), q = this.toCamera(b);
      if (p[2] <= NEAR && q[2] <= NEAR) return;
      const cut = (x, y) => { const t = (NEAR - x[2]) / (y[2] - x[2]); return [mix(x[0], y[0], t), mix(x[1], y[1], t), NEAR]; };
      if (p[2] <= NEAR) p = cut(p, q); else if (q[2] <= NEAR) q = cut(q, p);
      const g = this.g, s = this.toScreen(p), e = this.toScreen(q);
      g.globalAlpha = alpha; g.strokeStyle = stroke; g.lineWidth = lineWidth; g.setLineDash(dash || []); g.lineCap = "round";
      g.beginPath(); g.moveTo(s[0], s[1]); g.lineTo(e[0], e[1]); g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
    }

    // The hall: a floor with a metre grid and the walls seen from inside. walls: false draws a floor only.
    room([lo, hi], { walls = true } = {}) {
      const inside = [
        { points: [[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]]], normal: [0, 0, 1], color: [20, 36, 54] },
        { points: [[lo[0], lo[1], lo[2]], [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], lo[1], lo[2]]], normal: [0, 1, 0], color: [22, 38, 58] },
        { points: [[lo[0], hi[1], lo[2]], [lo[0], hi[1], hi[2]], [hi[0], hi[1], hi[2]], [hi[0], hi[1], lo[2]]], normal: [0, -1, 0], color: [19, 33, 51] },
        { points: [[lo[0], lo[1], lo[2]], [lo[0], hi[1], lo[2]], [lo[0], hi[1], hi[2]], [lo[0], lo[1], hi[2]]], normal: [1, 0, 0], color: [26, 44, 66] },
        { points: [[hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [hi[0], hi[1], hi[2]], [hi[0], lo[1], hi[2]]], normal: [-1, 0, 0], color: [26, 44, 66] },
      ];
      for (const wall of inside) {
        if ((!walls && !wall.normal[2]) || dot(wall.normal, sub(this.eye, wall.points[0])) <= 0) continue;
        let fill = rgb(wall.color);
        if (!walls) {   // an open floor fades into the dark around the middle of the picture
          const { g, width, height } = this;
          fill = g.createRadialGradient(width / 2, height / 2, 0, width / 2, height / 2, height * 0.95);
          fill.addColorStop(0, rgb([24, 44, 66])); fill.addColorStop(1, "rgba(7,16,30,0)");
        }
        this.polygon(wall.points, fill, walls ? "rgba(120,160,200,.25)" : null, 1);
      }
      if (this.eye[2] <= lo[2]) return;
      const grid = (a, b) => {
        for (let i = 0; i < 12; i++) {
          const p = a.map((v, k) => mix(v, b[k], i / 12)), q = a.map((v, k) => mix(v, b[k], (i + 1) / 12));
          const away = Math.hypot(...sub(scale(add(p, q), 0.5), this.eye));
          this.line(p, q, "#7fb2dc", 1, 0.3 * Math.exp(-((away / (11 * this.haze)) ** 1.5)));
        }
      };
      for (let x = Math.ceil(lo[0]); x <= hi[0]; x++) grid([x, lo[1], lo[2]], [x, hi[1], lo[2]]);
      for (let y = Math.ceil(lo[1]); y <= hi[1]; y++) grid([lo[0], y, lo[2]], [hi[0], y, lo[2]]);
    }

    // Solid boxes, far to near. The ones that would hide `keep` (the rig) are drawn as faint glass.
    boxes(list, keep = null) {
      this.solids = [];
      const order = list.map((box) => ({ box, distance: Math.hypot(...sub(scale(add(box[0], box[1]), 0.5), this.eye)) })).sort((a, b) => b.distance - a.distance);
      for (const { box: [lo, hi] } of order) {
        const glass = keep && this.hits(lo.map((v) => v - 0.25), hi.map((v) => v + 0.25), this.eye, keep) < 1;
        if (!glass) this.solids.push([lo, hi]);
        for (let axis = 0; axis < 3; axis++) for (const side of [0, 1]) {
          const at = side ? hi[axis] : lo[axis];
          if (side ? this.eye[axis] <= at : this.eye[axis] >= at) continue;
          const [u, v] = [(axis + 1) % 3, (axis + 2) % 3];
          const points = [[lo[u], lo[v]], [hi[u], lo[v]], [hi[u], hi[v]], [lo[u], hi[v]]].map(([p, q]) => { const c = [0, 0, 0]; c[axis] = at; c[u] = p; c[v] = q; return c; });
          const normal = [0, 0, 0]; normal[axis] = side ? 1 : -1;
          const distance = Math.hypot(...sub(scale(add(points[0], points[2]), 0.5), this.eye));
          const lit = 0.55 + 0.6 * Math.max(0, dot(normal, LIGHT)) + 0.14 * Math.abs(normal[0]);
          this.polygon(points, rgb(this.fog(scale([58, 84, 116], lit), distance)), rgb(this.fog([140, 180, 220], distance), 0.55), 1, glass ? 0.12 : 1);
        }
      }
    }
    // Where the segment from a to b enters a box, as a fraction of its length (Infinity: it misses).
    hits(lo, hi, a, b) {
      let enter = 0, leave = 1;
      for (let k = 0; k < 3; k++) {
        const d = b[k] - a[k];
        if (Math.abs(d) < 1e-9) { if (a[k] < lo[k] || a[k] > hi[k]) return Infinity; continue; }
        const t0 = (lo[k] - a[k]) / d, t1 = (hi[k] - a[k]) / d;
        enter = Math.max(enter, Math.min(t0, t1)); leave = Math.min(leave, Math.max(t0, t1));
        if (enter > leave) return Infinity;
      }
      return enter;
    }

    // Points as [x, y, z] coloured by height; what a solid box hides is left out. style(i) may give a
    // brightness (0 hides the point), for the wave a new scan arrives with. color replaces the height
    // colours; slack (m) is how far behind a box's face a point still shows, for a cloud placed with a
    // wrong calibration; cutaway (a room's corners) leaves out the points of the walls seen from outside.
    cloud(points, [zLow, zHigh], { size = 0.022, alpha = 0.8, style = null, stride = 1, color = null, slack = 0.06, cutaway = null } = {}) {
      const open = [];
      if (cutaway) for (let k = 0; k < 3; k++) {
        if (this.eye[k] < cutaway[0][k]) open.push([k, 1, cutaway[0][k] + 0.5]);
        if (this.eye[k] > cutaway[1][k]) open.push([k, -1, cutaway[1][k] - 0.5]);
      }
      const fixed = color && hex(color);
      const g = this.g, solids = this.solids || [], { eye, forward: f, right: r, upward: u, focal, width, height } = this;
      for (let i = 0; i < points.length; i += stride) {
        const bright = style ? style(i) : 1; if (bright <= 0) continue;
        const p = points[i]; if (open.some(([k, side, at]) => side * (p[k] - at) < 0)) continue;
        const dx = p[0] - eye[0], dy = p[1] - eye[1], dz = p[2] - eye[2];
        const z = dx * f[0] + dy * f[1] + dz * f[2]; if (z < 0.15) continue;
        const x = width / 2 + focal * (dx * r[0] + dy * r[1] + dz * r[2]) / z, y = height / 2 - focal * (dx * u[0] + dy * u[1] + dz * u[2]) / z;
        if (x < -4 || y < -4 || x > width + 4 || y > height + 4) continue;
        const range = Math.hypot(dx, dy, dz), limit = 1 - slack / range;
        let hidden = false;
        for (let k = 0; k < solids.length && !hidden; k++) hidden = this.hits(solids[k][0], solids[k][1], eye, p) < limit;
        if (hidden) continue;
        const d = Math.max(1.3, Math.min(7, size * focal / z)) * (bright > 1 ? 1.35 : 1);
        const c = fixed || heightColor((p[2] - zLow) / (zHigh - zLow));
        g.globalAlpha = Math.min(1, alpha * bright * Math.exp(-((range / (24 * this.haze)) ** 2)));
        g.fillStyle = rgb(bright > 1 ? mixRgb(c, [255, 255, 255], Math.min(0.75, bright - 1)) : c);
        g.fillRect(x - d / 2, y - d / 2, d, d);
      }
      g.globalAlpha = 1;
    }

    // Sensor models: { model, origin, R (row-major), size }.
    models(list, alpha = 1) {
      const faces = [];
      for (const { model, origin, R, size = 1 } of list) for (const face of model) {
        const points = face.points.map((v) => add(origin, scale(apply(R, v), size))), n = apply(R, face.normal);
        const centre = scale(points.reduce(add), 1 / points.length);
        if (dot(n, sub(centre, this.eye)) >= 0) continue;
        const depth = this.toCamera(centre)[2]; if (depth < NEAR) continue;
        const rim = Math.max(0, 1 - Math.abs(dot(n, unit(sub(centre, this.eye))))) ** 3;
        const lit = 0.62 + 0.75 * Math.max(0, dot(n, LIGHT)) + 0.7 * rim;
        const paint = (h) => rgb(mixRgb(scale(hex(h), lit), [150, 210, 255], 0.1 + 0.18 * rim).map((v) => Math.min(255, v)));
        const lift = scale(face.normal, 2e-4);
        faces.push({ points, depth, fill: paint(face.color), smooth: face.smooth,
          decals: (face.decals || []).map((d) => ({ points: d.points.map((v) => add(origin, scale(apply(R, add(v, lift)), size))), fill: paint(d.color) })) });
      }
      faces.sort((a, b) => b.depth - a.depth).forEach((f) => {
        this.polygon(f.points, f.fill, f.smooth ? f.fill : "rgba(5,10,20,.5)", 0.7, alpha);
        for (const d of f.decals) this.polygon(d.points, d.fill, d.fill, 0.4, alpha);
      });
    }

    // A picture on a flat plate with corners [top left, top right, bottom right, bottom left].
    picture(image, plate, alpha = 1, cells = 14) {
      const g = this.g, at = (s, t) => add(add(plate[0], scale(sub(plate[1], plate[0]), s)), scale(sub(plate[3], plate[0]), t));
      const w = image.width / cells, h = image.height / cells;
      g.save(); g.globalAlpha = alpha; g.imageSmoothingEnabled = true;
      for (let i = 0; i < cells; i++) for (let j = 0; j < cells; j++) {
        const a = this.project(at(i / cells, j / cells)), b = this.project(at((i + 1) / cells, j / cells)), c = this.project(at(i / cells, (j + 1) / cells));
        if (!a || !b || !c) continue;
        g.setTransform((b[0] - a[0]) / w, (b[1] - a[1]) / w, (c[0] - a[0]) / h, (c[1] - a[1]) / h, a[0], a[1]);
        // About a screen pixel of overlap hides the seams between the cells of an opaque picture.
        const px = alpha < 1 ? 0 : 1.2, wide = px * w / (Math.hypot(b[0] - a[0], b[1] - a[1]) || 1), tall = px * h / (Math.hypot(c[0] - a[0], c[1] - a[1]) || 1);
        g.drawImage(image, i * w, j * h, w, h, 0, 0, w + wide, h + tall);
      }
      g.restore();
    }
    // An arrow from a to b with a flat head of `head` pixels.
    arrow(a, b, color, lineWidth = 4, head = 16, alpha = 1) {
      const p = this.project(a), q = this.project(b); if (!p || !q) return;
      const g = this.g, t = Math.atan2(q[1] - p[1], q[0] - p[0]), long = Math.hypot(q[0] - p[0], q[1] - p[1]), h = Math.min(head, long * 0.6);
      const x = q[0] - h * 0.8 * Math.cos(t), y = q[1] - h * 0.8 * Math.sin(t);
      g.globalAlpha = alpha; g.strokeStyle = g.fillStyle = color; g.lineWidth = lineWidth; g.lineCap = "round";
      g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(x, y); g.stroke();
      g.beginPath(); g.moveTo(q[0], q[1]);
      for (const side of [0.45, -0.45]) g.lineTo(q[0] - h * Math.cos(t + side), q[1] - h * Math.sin(t + side));
      g.closePath(); g.fill(); g.globalAlpha = 1;
    }
    dot(p, radius, color, alpha = 1, glow = 0) {
      const s = this.project(p); if (!s) return;
      const g = this.g;
      if (glow) { g.globalAlpha = alpha * 0.28; g.fillStyle = color; g.beginPath(); g.arc(s[0], s[1], radius * glow, 0, 7); g.fill(); }
      g.globalAlpha = alpha; g.fillStyle = color; g.beginPath(); g.arc(s[0], s[1], radius, 0, 7); g.fill(); g.globalAlpha = 1;
    }
  }
  window.CalibrexNight = { NightRenderer, heightColor };
})();
