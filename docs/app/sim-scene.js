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
  const IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  // scipy's Rotation.from_euler("xyz", degrees): extrinsic x, then y, then z, so R = Rz · Ry · Rx.
  const eulerXYZ = (deg) => {
    const [x, y, z] = deg.map((v) => v * Math.PI / 180), c = Math.cos, s = Math.sin;
    const Rx = [1, 0, 0, 0, c(x), -s(x), 0, s(x), c(x)];
    const Ry = [c(y), 0, s(y), 0, 1, 0, -s(y), 0, c(y)];
    const Rz = [c(z), -s(z), 0, s(z), c(z), 0, 0, 0, 1];
    return mul(Rz, mul(Ry, Rx));
  };
  // Where an extrinsic T_camera_lidar puts the camera on the LiDAR: R_lidar_camera and its origin.
  const cameraMount = (Rcl, t) => { const Rlc = transpose(Rcl); return { R: Rlc, origin: scale(apply(Rlc, t), -1) }; };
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

  // Building blocks for the detailed models. Every part is built in its own frame and placed
  // with a rotation R (row-major 3x3) and an offset t. A face may carry flat decals (printed or
  // inset details: antenna patches, LEDs, holes) painted right after it; smooth faces (curved
  // sides) are drawn without outlines so a cylinder reads as one surface.
  const I3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const Z_TO_X = [0, 0, 1, 0, 1, 0, -1, 0, 0];    // a part built about +z, pointing along +x
  const Z_TO_NX = [0, 0, -1, 0, 1, 0, 1, 0, 0];   // ... along -x
  const place = (faces, R = I3, t = [0, 0, 0]) => faces.map((f) => ({
    ...f, points: f.points.map((p) => add(apply(R, p), t)), normal: apply(R, f.normal),
    decals: f.decals && f.decals.map((d) => ({ ...d, points: d.points.map((p) => add(apply(R, p), t)) })),
  }));
  // A cylinder or cone about z from z0 (radius r0) to z1 (radius r1); n sides, rotated by phase.
  // stripes alternates the side colours (a knurled ring); caps: null leaves an end open.
  const cylinder = ({ r, r0 = r, r1 = r, z0, z1, n = 24, phase = 0, side, top = side, bottom = side, smooth = true, stripes = null, topDecals = null }) => {
    const ring = (radius, z) => Array.from({ length: n }, (_, i) => {
      const a = phase + 2 * Math.PI * i / n; return [radius * Math.cos(a), radius * Math.sin(a), z];
    });
    const lo = ring(r0, z0), hi = ring(r1, z1), faces = [], slope = (r0 - r1) / (z1 - z0);
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n, a = phase + 2 * Math.PI * (i + 0.5) / n, m = Math.hypot(1, slope);
      faces.push({ points: [lo[i], lo[j], hi[j], hi[i]], normal: [Math.cos(a) / m, Math.sin(a) / m, slope / m],
        color: stripes ? stripes[i % stripes.length] : side, smooth: smooth && !stripes });
    }
    if (top) faces.push({ points: hi, normal: [0, 0, 1], color: top, decals: topDecals || undefined });
    if (bottom) faces.push({ points: lo.slice().reverse(), normal: [0, 0, -1], color: bottom });
    return faces;
  };
  // Flat decals in a plane spanned by unit vectors u and v about a centre.
  const disc = (c, u, v, r, color, n = 16) => ({ color, points: Array.from({ length: n }, (_, i) => {
    const a = 2 * Math.PI * i / n; return add(c, add(scale(u, r * Math.cos(a)), scale(v, r * Math.sin(a))));
  }) });
  const rect = (c, u, v, hu, hv, color) => ({ color, points: [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => add(c, add(scale(u, a * hu), scale(v, b * hv)))) });
  const arrow = (c, u, v, length, width, color) => ({ color, points: [
    add(c, scale(v, -width / 2)), add(c, add(scale(u, length * 0.62), scale(v, -width / 2))), add(c, add(scale(u, length * 0.62), scale(v, -width * 1.4))),
    add(c, scale(u, length)), add(c, add(scale(u, length * 0.62), scale(v, width * 1.4))), add(c, add(scale(u, length * 0.62), scale(v, width / 2))), add(c, scale(v, width / 2)),
  ] });
  // Decals on one face of a box built by boxFaces.
  const withDecals = (faces, name, decals) => {
    const normal = { "-x": [-1, 0, 0], "+x": [1, 0, 0], "-y": [0, -1, 0], "+y": [0, 1, 0], "-z": [0, 0, -1], "+z": [0, 0, 1] }[name];
    return faces.map((f) => (f.normal.every((v, i) => v === normal[i]) ? { ...f, decals: [...(f.decals || []), ...decals] } : f));
  };
  const X = [1, 0, 0], Y = [0, 1, 0], Z = [0, 0, 1];

  // The IMU: a 4 x 4 mm-class MEMS package (drawn at 4 cm, like an evaluation module) with
  // gull-wing leads on a green breakout board. Its top is +z; the board's silkscreen shows the
  // x (red) and y (green) axes, and the white dot is pin 1 at the +x +y corner.
  const IMU_MODEL = (() => {
    const parts = [];
    const board = boxFaces({ c: [0, 0, -0.0083], h: [0.032, 0.032, 0.0008], color: "#166534" });
    const holes = [];
    for (const [x, y] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
      holes.push(disc([0.027 * x, 0.027 * y, -0.0075], X, Y, 0.0028, "#e5e7eb"), disc([0.027 * x, 0.027 * y, -0.0075], X, Y, 0.0015, "#0f172a"));
    }
    parts.push(...withDecals(board, "+z", [
      ...holes,
      arrow([-0.03, -0.024, -0.0075], X, Y, 0.012, 0.0012, "#ef4444"),
      arrow([-0.03, -0.024, -0.0075], Y, scale(X, -1), 0.012, 0.0012, "#22c55e"),
    ]));
    parts.push(...withDecals(
      boxFaces({ c: [0, 0, 0], h: [0.02, 0.02, 0.0075], color: "#1e293b", faces: { "+z": "#334155" } }), "+z", [
        disc([0.013, 0.013, 0.0075], X, Y, 0.0025, "#f8fafc"),                // pin-1 mark: +x +y corner
        rect([-0.002, -0.004, 0.0075], X, Y, 0.011, 0.0012, "#64748b"),       // laser-etched marking
        rect([-0.004, -0.009, 0.0075], X, Y, 0.009, 0.0012, "#64748b"),
      ]));
    for (let i = 0; i < 6; i++) {
      const s = -0.0145 + i * 0.0058;
      for (const [c, h] of [[[0.0225, s, -0.0055], [0.0025, 0.0011, 0.0007]], [[-0.0225, s, -0.0055], [0.0025, 0.0011, 0.0007]],
                            [[s, 0.0225, -0.0055], [0.0011, 0.0025, 0.0007]], [[s, -0.0225, -0.0055], [0.0011, 0.0025, 0.0007]]]) {
        parts.push(...boxFaces({ c, h, color: "#cbd5e1" }));
      }
    }
    return parts;
  })();

  // The 4D radar: aluminium housing, radome at +x with its transmit (amber) and receive (teal)
  // patch antennas, a finned heat sink and the connector with its cable at the back, and two
  // mounting tabs.
  const RADAR_HOUSING = { c: [-0.015, 0, 0], h: [0.015, 0.05, 0.035], color: "#cbd5e1", faces: { "+x": "#0d9488" } };  // radome at +x
  const RADAR_MODEL = (() => {
    const patches = [];
    for (let i = 0; i < 3; i++) patches.push(rect([0, -0.03 + i * 0.012, 0.022], Y, Z, 0.0035, 0.0045, "#fbbf24"));   // TX
    for (let i = 0; i < 4; i++) for (let j = 0; j < 2; j++) patches.push(rect([0, 0.004 + i * 0.011, -0.004 - j * 0.017], Y, Z, 0.0032, 0.0055, "#5eead4"));  // RX
    patches.push(rect([0, -0.018, -0.012], Y, Z, 0.018, 0.012, "#115e59"));  // RF shield
    const housing = withDecals(boxFaces(RADAR_HOUSING), "+x", patches);
    const parts = [...withDecals(housing, "+z", [disc([-0.022, -0.038, 0.035], X, Y, 0.002, "#22c55e")])];  // status LED
    // bezel around the radome
    for (const [c, h] of [[[0.001, 0, 0.0335], [0.002, 0.05, 0.0015]], [[0.001, 0, -0.0335], [0.002, 0.05, 0.0015]],
                          [[0.001, 0.0485, 0], [0.002, 0.0015, 0.032]], [[0.001, -0.0485, 0], [0.002, 0.0015, 0.032]]]) {
      parts.push(...boxFaces({ c, h, color: "#94a3b8" }));
    }
    for (let i = 0; i < 7; i++) parts.push(...boxFaces({ c: [-0.034, -0.039 + i * 0.013, 0.012], h: [0.004, 0.0013, 0.02], color: "#64748b" }));  // heat-sink fins
    parts.push(...withDecals(boxFaces({ c: [-0.036, 0, -0.018], h: [0.006, 0.014, 0.009], color: "#475569" }), "-x",   // connector at the back
      [rect([-0.042, 0, -0.018], Y, Z, 0.01, 0.005, "#0f172a")]));
    parts.push(...place(cylinder({ r: 0.0045, z0: 0, z1: 0.02, n: 12, side: "#111827" }), Z_TO_NX, [-0.042, 0, -0.018]));  // cable
    for (const y of [1, -1]) {
      parts.push(...withDecals(boxFaces({ c: [-0.026, 0.057 * y, 0], h: [0.004, 0.007, 0.02], color: "#94a3b8" }), "+x",
        [disc([-0.022, 0.058 * y, 0.01], Y, Z, 0.0022, "#334155"), disc([-0.022, 0.058 * y, -0.01], Y, Z, 0.0022, "#334155")]));
    }
    return parts;
  })();
  const RADAR_FOV = { range: 2.5, azimuthDeg: 50, elevationDeg: 15 };  // range in axis lengths (drawn, not the real range)

  // A 16-beam spinning LiDAR, about 10 cm across: base flange, ribbed aluminium body, the dark
  // optical window band, a chamfered top cap with an arrow along +x, a status LED at +x and the
  // cable gland and cable at -x, so the puck's heading shows.
  const PUCK = { r: 0.052, h: 0.036, n: 16, side: "#334155", cap: "#94a3b8" };  // the ghost's outline
  const LIDAR_MODEL = [
    ...cylinder({ r: 0.0545, z0: -0.036, z1: -0.031, n: 32, side: "#1f2937" }),
    ...cylinder({ r: 0.052, z0: -0.031, z1: -0.009, n: 32, side: "#475569", top: null, bottom: null }),
    ...cylinder({ r: 0.0528, z0: -0.026, z1: -0.0245, n: 32, side: "#334155", top: null, bottom: null }),
    ...cylinder({ r: 0.0528, z0: -0.019, z1: -0.0175, n: 32, side: "#334155", top: null, bottom: null }),
    ...cylinder({ r: 0.0512, z0: -0.009, z1: 0.012, n: 32, side: "#134e4a", top: null, bottom: null }),   // optical window band
    ...cylinder({ r: 0.0512, z0: -0.0015, z1: 0.0005, n: 32, side: "#2dd4bf", top: null, bottom: null }), // glint on the window
    ...cylinder({ r: 0.052, z0: 0.012, z1: 0.03, n: 32, side: "#64748b", top: null, bottom: null }),
    ...cylinder({ r0: 0.052, r1: 0.046, z0: 0.03, z1: 0.036, n: 32, side: "#94a3b8", top: "#94a3b8", topDecals: [
      disc([0, 0, 0.036], X, Y, 0.032, "#7b8ba1", 32),
      disc([0, 0, 0.036], X, Y, 0.029, "#94a3b8", 32),
      arrow([-0.012, 0, 0.036], X, Y, 0.026, 0.004, "#0d9488"),
    ] }),
    ...boxFaces({ c: [0.0522, 0, -0.02], h: [0.0012, 0.004, 0.0022], color: "#22c55e" }),               // status LED at +x
    ...place(cylinder({ r: 0.0075, z0: 0, z1: 0.012, n: 12, side: "#0f172a" }), Z_TO_NX, [-0.051, 0, -0.022]),  // cable gland
    ...place(cylinder({ r: 0.0042, z0: 0.012, z1: 0.06, n: 10, side: "#111827" }), Z_TO_NX, [-0.051, 0, -0.022]),  // cable
  ];

  // A forward-looking solid-state LiDAR (Livox Avia class, about 9 x 6 x 6 cm) looking along +x:
  // a dark housing with the optical window on its +x face, an arrow along +x and a status LED on
  // top, cooling fins and the cable at the back (-x).
  const SOLID_STATE_HOUSING = { c: [-0.0325, 0, 0], h: [0.0325, 0.0455, 0.0306], color: "#374151", faces: { "+x": "#1f2937" } };
  const SOLID_STATE_MODEL = (() => {
    const housing = withDecals(boxFaces(SOLID_STATE_HOUSING), "+x", [
      rect([0, 0, 0.002], Y, Z, 0.037, 0.024, "#0f172a"),      // window frame
      rect([0, 0, 0.002], Y, Z, 0.034, 0.021, "#134e4a"),      // optical window
      rect([0, -0.02, 0.013], Y, Z, 0.009, 0.0025, "#2dd4bf"), // glint
    ]);
    const parts = [...withDecals(housing, "+z", [
      arrow([-0.05, 0, 0.0306], X, Y, 0.032, 0.004, "#0d9488"),
      disc([-0.012, -0.036, 0.0306], X, Y, 0.002, "#22c55e"),  // status LED
    ])];
    for (let i = 0; i < 7; i++) parts.push(...boxFaces({ c: [-0.069, -0.036 + i * 0.012, 0], h: [0.004, 0.0015, 0.026], color: "#4b5563" }));  // fins
    parts.push(...place(cylinder({ r: 0.0045, z0: 0, z1: 0.05, n: 10, side: "#111827" }), Z_TO_NX, [-0.073, 0, -0.015]));  // cable
    return parts;
  })();
  const FOV_RANGE = 1.2;  // m, drawn: how far the solid-state LiDAR's field-of-view cone reaches

  // A machine-vision camera in its optical frame (x right, y down, z forward): chamfered body with
  // cooling fins on top (-y), a silver C-mount, a lens with a knurled focus ring and blue-coated
  // glass at +z, a mounting plate underneath (+y), and the GigE port and status LED at the back.
  const CAMERA_MODEL = (() => {
    const back = -0.05;
    const parts = [
      ...cylinder({ r: 0.0325, z0: back, z1: -0.004, n: 8, phase: Math.PI / 8, side: "#1f2937", top: "#111827", bottom: "#334155", smooth: false }),
    ];
    // back panel details (the bottom cap faces -z)
    const backFace = parts[parts.length - 1];
    backFace.decals = [
      rect([0.008, 0.006, back], X, Y, 0.008, 0.006, "#0f172a"),         // GigE port
      rect([0.008, 0.006, back], X, Y, 0.006, 0.0035, "#facc15"),
      disc([-0.012, -0.012, back], X, Y, 0.0022, "#22c55e"),             // status LED
      disc([-0.012, 0.012, back], X, Y, 0.0035, "#0f172a"),              // power / IO
      rect([-0.002, -0.018, back], X, Y, 0.012, 0.002, "#94a3b8"),       // label
    ];
    for (let i = 0; i < 5; i++) parts.push(...boxFaces({ c: [-0.016 + i * 0.008, -0.0322, -0.027], h: [0.0012, 0.0022, 0.02], color: "#374151" }));  // fins
    parts.push(...withDecals(boxFaces({ c: [0, 0.0316, -0.027], h: [0.02, 0.0016, 0.021], color: "#6b7280" }), "+y",
      [disc([0, 0.0332, -0.027], X, Z, 0.003, "#1f2937"), disc([0, 0.0332, -0.012], X, Z, 0.0018, "#1f2937"), disc([0, 0.0332, -0.042], X, Z, 0.0018, "#1f2937")]));  // mounting plate
    parts.push(
      ...cylinder({ r: 0.0225, z0: -0.004, z1: 0.0, n: 24, side: "#d1d5db", top: null, bottom: null }),         // C-mount
      ...cylinder({ r: 0.019, z0: 0.0, z1: 0.034, n: 24, side: "#111827", top: null, bottom: null }),          // lens barrel
      ...cylinder({ r: 0.0207, z0: 0.008, z1: 0.019, n: 36, stripes: ["#1f2937", "#030712"], top: null, bottom: null }),  // focus ring
      ...cylinder({ r: 0.0198, z0: 0.023, z1: 0.026, n: 24, side: "#4b5563", top: null, bottom: null }),         // aperture ring
      ...cylinder({ r0: 0.019, r1: 0.0215, z0: 0.034, z1: 0.039, n: 24, side: "#111827", top: "#0c4a6e", bottom: null, topDecals: [
        disc([0, 0, 0.039], X, Y, 0.0175, "#0f172a", 24),
        disc([0, 0, 0.039], X, Y, 0.0155, "#155e75", 24),
        disc([0, 0, 0.039], X, Y, 0.009, "#0e7490", 24),
        disc([-0.006, -0.006, 0.039], X, Y, 0.0025, "#a5f3fc", 12),  // reflection
      ] }),
    );
    return parts;
  })();
  const FRUSTUM_RANGE = 1.6;  // m, drawn
  const LIGHT = (() => { const l = [0.35, 0.25, 0.9], n = Math.hypot(...l); return l.map((v) => v / n); })();
  const shade = (hex, factor) => {
    const n = parseInt(hex.slice(1), 16), c = [n >> 16, (n >> 8) & 255, n & 255].map((v) => Math.round(Math.min(255, v * factor)));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  };
  // The page's language (sim-i18n.js); English where a page does not load it, as in the videos.
  const tr = (text, values = {}) => window.CalibrexI18n ? window.CalibrexI18n.tr(text, values) : text.replace(/\{(\w+)\}/g, (_, name) => values[name]);
  const LEGENDS = {
    radar: () => `<span><i style="background:var(--accent)"></i>${tr("radar velocity, true mounting")}</span>
      <span><i style="background:var(--fail)"></i>${tr("radar velocity, deployed mounting")}</span>
      <span><i class="dash" style="--dash:var(--fail)"></i>${tr("radar at the deployed mounting")}</span>
      <span><i style="background:var(--accent);opacity:.35"></i>${tr("radar field of view")}</span>`,
    lidar: () => `<span><i style="background:var(--text)"></i>${tr("first LiDAR's scan")}</span>
      <span><i style="background:var(--accent)"></i>${tr("second LiDAR's scan, true extrinsic")}</span>
      <span><i style="background:var(--fail)"></i>${tr("second LiDAR's scan, deployed extrinsic")}</span>
      <span><i class="dash" style="--dash:var(--fail)"></i>${tr("second LiDAR at the deployed extrinsic")}</span>`,
    camera: () => `<span><i style="background:var(--muted)"></i>${tr("LiDAR scan")}<span class="night-only">${tr(", coloured by height")}</span></span>
      <span><i style="background:var(--accent);opacity:.5"></i>${tr("camera view, true extrinsic")}</span>
      <span><i class="dash" style="--dash:var(--fail)"></i>${tr("camera view, deployed extrinsic")}</span>
      <span>${tr("Image: {teal} the scan's depth edges projected with the true extrinsic, {red} with the deployed one", { teal: '<b style="color:var(--accent)">●</b>', red: '<b style="color:var(--fail)">●</b>' })}</span>`,
  };
  // Before a run there are no scans or arrows: just the sensors and the deployed mounting.
  const PREVIEW_LEGENDS = {
    radar: () => `<span><i style="background:var(--accent);opacity:.35"></i>${tr("radar field of view, true mounting")}</span>
      <span><i class="dash" style="--dash:var(--fail)"></i>${tr("radar and its field of view at the deployed mounting")}</span>`,
    lidar: () => `<span><i class="dash" style="--dash:var(--fail)"></i>${tr("second LiDAR at the deployed extrinsic")}</span>`,
    camera: () => `<span><i style="background:var(--accent);opacity:.5"></i>${tr("camera view, true extrinsic")}</span>
      <span><i class="dash" style="--dash:var(--fail)"></i>${tr("camera view, deployed extrinsic")}</span>`,
  };
  // Added to the lidar legends when the second LiDAR is a solid-state one.
  const FOV_LEGEND = () => `<span><i style="background:var(--accent);opacity:.35"></i>${tr("solid-state LiDAR's field of view (dashed red: deployed)")}</span>`;
  const AXES_LEGEND = () => `<span><b style="color:#ef4444">x</b> <b style="color:#22c55e">y</b> <b style="color:#3b82f6">z</b> ${tr("axes · drag to orbit, scroll to zoom")}</span>`;

  // The palette of the night view; the clouds are coloured by height there, or as below.
  const NIGHT_COLORS = { "--bg": "#071020", "--panel": "#0b1a2c", "--text": "#dbeafe", "--muted": "#8ba6bd", "--line": "#2b4560", "--accent": "#2dd4bf", "--fail": "#ff5a52" };

  class SimScene {
    constructor(root) {
      this.root = root;
      root.innerHTML = `
        <div class="scene-wrap"><canvas class="scene-canvas" role="img" data-i18n-aria aria-label="3D view of the simulated rig"></canvas>
          <div class="scene-readout" aria-live="off"></div>
          <button type="button" class="scene-full-button" data-i18n>Full screen</button></div>
        <div class="scene-controls">
          <button type="button" class="scene-play" data-i18n-aria aria-label="Play or pause">▶</button>
          <input type="range" class="scene-time" min="0" max="0" value="0" data-i18n-aria aria-label="Time in the recording">
          <label class="scene-follow"><input type="checkbox" class="scene-follow-box" checked> <span data-i18n>Follow the rig</span></label>
          <label class="scene-follow"><input type="checkbox" class="scene-tour-box"> <span data-i18n>Auto camera</span></label>
          <label class="scene-follow"><input type="checkbox" class="scene-night-box"> <span data-i18n>Night view</span></label>
          <select class="scene-speed" data-i18n-aria aria-label="Playback speed"><option value="1">1×</option><option value="2" selected>2×</option><option value="5">5×</option></select>
        </div>
        <canvas class="scene-overlay" hidden role="img" data-i18n-aria aria-label="The camera image with the LiDAR scan projected into it"></canvas>
        <canvas class="scene-plot" height="70" role="img" data-i18n-aria aria-label="How far apart the two placements are over the recording"></canvas>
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
      this.setLegend();
      this.time.addEventListener("input", () => { this.index = Number(this.time.value); this.target = null; this.draw(); });
      this.playButton.addEventListener("click", () => this.setPlaying(!this.playing));
      this.follow = root.querySelector(".scene-follow-box");
      // Where the view looks: 0 at the rig, 1 at the middle of the scene. The auto camera moves between.
      this.pull = 0; this.target = null; this.touring = false;
      this.follow.addEventListener("change", () => {
        const follow = this.follow.checked;
        this.setTouring(false); this.follow.checked = follow; this.pull = follow ? 0 : 1; this.target = null;
        if (this.data) this.view.distance = this.defaultDistance();
        this.draw();
      });
      // Night view (sim-night.js): the same scene, dark and solid. The choice is kept on this device.
      this.nightBox = root.querySelector(".scene-night-box");
      try { this.nightBox.checked = localStorage.getItem("calibrex-sim-night") === "1"; } catch { /* storage is off */ }
      this.nightBox.addEventListener("change", () => {
        try { localStorage.setItem("calibrex-sim-night", this.nightBox.checked ? "1" : "0"); } catch { /* storage is off */ }
        this.setPalette(); this.draw();
      });
      this.setPalette();
      this.tourBox = root.querySelector(".scene-tour-box");
      this.tourBox.addEventListener("change", () => this.setTouring(this.tourBox.checked));
      this.fullButton = root.querySelector(".scene-full-button");
      this.fullButton.addEventListener("click", () => this.setFull(!this.full));
      document.addEventListener("fullscreenchange", () => { if (!document.fullscreenElement) this.setFull(false); });
      document.addEventListener("keydown", (e) => { if (e.key === "Escape" && this.full) this.setFull(false); });
      this.bindOrbit();
      new ResizeObserver(() => this.draw()).observe(this.canvas);
    }

    get night() { return this.nightBox.checked && !!window.CalibrexNight; }
    // The legend's swatches read the same variables as the drawing, so both follow the switch.
    setPalette() {
      const legend = { "--accent": NIGHT_COLORS["--accent"], "--fail": NIGHT_COLORS["--fail"], "--text": "#a9c3e4" };  // on the page's own background
      for (const [el, colors] of [[this.canvas, NIGHT_COLORS], [this.readout, NIGHT_COLORS], [this.legend, legend]]) {
        for (const name of Object.keys(NIGHT_COLORS)) if (this.night && colors[name]) el.style.setProperty(name, colors[name]); else el.style.removeProperty(name);
      }
      this.legend.classList.toggle("night", this.night);
      this.root.classList.toggle("scene-night", this.night);  // the page's own colours change in full screen only
    }

    setLegend() {
      const legends = this.previewing ? PREVIEW_LEGENDS : LEGENDS;
      this.legend.innerHTML = legends[this.mode]() + (this.mode === "lidar" && this.fovDeg ? FOV_LEGEND() : "") + AXES_LEGEND();
    }
    // Another language: the page writes its marked texts, and this the rest of the view.
    relabel() {
      this.setLegend();
      this.fullButton.textContent = this.full ? tr("Exit full screen") : tr("Full screen");
      this.draw();
    }

    load(simulation) {
      const s = simulation.scene, truth = simulation.truth, deployed = simulation.deployed;
      this.setPreviewing(false); this.pair = simulation.pair;
      this.Rtrue = quatToR(truth.rotation_quat_xyzw); this.Rdep = quatToR(deployed.rotation_quat_xyzw);
      this.lever = truth.translation_m; this.leverDeployed = deployed.translation_m;
      this.mode = { lidar_clouds: "lidar", camera_lidar: "camera" }[s.kind] || "radar";
      if (this.mode === "lidar") this.loadLidar(s); else if (this.mode === "camera") this.loadCamera(s); else this.loadRadar(s);
      this.overlay.hidden = this.mode !== "camera";
      this.setLegend();
      this.view.distance = this.defaultDistance(); this.target = null;
      if (!this.touring) this.pull = this.follow.checked ? 0 : 1;
      this.time.max = String(this.data.length - 1);
      this.index = Math.min(this.index, this.data.length - 1);
      this.time.value = String(this.index);
      if (this.touring) this.setPlaying(true);
      this.draw();
    }

    loadRadar(s) {
      this.data = s.times_s.map((t, i) => {
        const R = quatToR(s.imu_quat_xyzw[i]), p = s.imu_position_m[i], v = s.radar_velocity_mps[i];
        const vTrue = apply(mul(R, this.Rtrue), v), vDep = apply(mul(R, this.Rdep), v);
        return { t, p, R, path: add(p, apply(R, this.lever)), vTrue, vDep, value: angleDeg(vTrue, vDep), speed: norm(v) };
      });
      this.series = this.data.map((d) => [d.t, d.value]);
      this.plotLabel = (max) => tr("angle between the arrows (0 – {max}°) over the recording", { max: max.toFixed(1) });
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
      const scanner = s.target_scanner || { model: "spinning" };
      this.fovDeg = scanner.model === "solid-state" ? scanner.fov_deg : null;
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
      this.plotLabel = (max) => tr("how far the deployed extrinsic moves the second LiDAR's points (0 – {max} cm, mean per keyframe)", { max: max.toFixed(1) });
      this.room = s.room; this.obstacles = s.obstacles;
      const [lo, hi] = s.room;
      this.center = lo.map((v, k) => (v + hi[k]) / 2);
      this.extent = Math.max(...hi.map((v, k) => v - lo[k]));
      if (this.extent > 30) {
        // A long corridor: frame the stretch the rig walks, not the whole of it.
        const xs = this.data.map((d) => d.p[0]);
        this.center = [(Math.min(...xs) + Math.max(...xs)) / 2, this.center[1], this.center[2]];
        this.extent = Math.max(...xs) - Math.min(...xs) + 8;
      }
      this.floor = lo[2];
      this.axisLength = 0.15;
      this.modelScale = 1;  // the clouds start at the sensors: everything stays at real scale
    }

    loadCamera(s) {
      this.data = s.times_s.map((t, i) => {
        const R = quatToR(s.lidar_quat_xyzw[i]), p = s.lidar_position_m[i];
        return { t, p, R, path: p };
      });
      this.intrinsics = s.camera;
      this.mountTrue = cameraMount(this.Rtrue, this.lever); this.mountDep = cameraMount(this.Rdep, this.leverDeployed);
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
      this.plotLabel = (max) => tr("edge points moved by the deployed extrinsic (0 – {max} px, mean per keyframe)", { max: max.toFixed(1) });
      this.room = s.room; this.obstacles = s.obstacles;
      const [lo, hi] = s.room;
      this.center = lo.map((v, k) => (v + hi[k]) / 2);
      this.extent = Math.max(...hi.map((v, k) => v - lo[k]));
      this.floor = lo[2];
      this.axisLength = 0.15;
      this.modelScale = 1;
    }

    // Before a run: the rig at rest, its sensors on the true mounting and a ghost on the deployed one
    // the page's sliders set. rig: { pair, rotation_quat_xyzw, translation_m (the true extrinsic, as
    // the run's simulation.truth), turn, error_deg, error_m, camera }. turn says how the error turns
    // the truth: "left" E · truth (about the parent's axes), "right" truth · E⁻¹ (radar-imu).
    preview(rig) {
      const E = eulerXYZ(rig.error_deg);
      this.Rtrue = quatToR(rig.rotation_quat_xyzw);
      this.Rdep = rig.turn === "right" ? mul(this.Rtrue, transpose(E)) : mul(E, this.Rtrue);
      this.lever = rig.translation_m; this.leverDeployed = add(rig.translation_m, rig.error_m || [0, 0, 0]);
      const mode = { "lidar-lidar": "lidar", "camera-lidar": "camera" }[rig.pair] || "radar";
      const fresh = !this.previewing || this.pair !== rig.pair;
      this.mode = mode; this.pair = rig.pair; this.setPreviewing(true);
      this.data = [{ t: 0, p: [0, 0, 0], R: IDENTITY, path: [0, 0, 0] }];
      this.index = 0; this.keyframes = null; this.series = [];
      // Frame the whole rig: the middle between the first sensor and the second.
      const second = mode === "camera" ? cameraMount(this.Rtrue, this.lever).origin : this.lever;
      this.center = scale(second, 0.5);
      if (mode === "radar") { this.extent = 0.6; this.floor = -0.15; this.axisLength = 0.12; this.modelScale = 1; }
      else { this.extent = 2; this.floor = -0.4; this.axisLength = 0.15; this.modelScale = 1; }
      if (mode === "camera") {
        this.intrinsics = rig.camera;
        this.mountTrue = cameraMount(this.Rtrue, this.lever); this.mountDep = cameraMount(this.Rdep, this.leverDeployed);
      }
      if (mode === "lidar") this.fovDeg = rig.scanner2 === "solid-state" ? rig.fov_deg : null;
      this.setLegend();
      if (fresh) { this.view.distance = this.defaultDistance(); this.target = null; }
      this.draw();
    }
    setPreviewing(on) {
      this.previewing = on;
      if (on) this.setPlaying(false);
      this.overlay.hidden = on || this.mode !== "camera";
      this.plot.hidden = on;
      this.time.disabled = on; this.playButton.disabled = on;
    }

    setPlaying(on) {
      this.playing = on && !!this.data;
      this.playButton.textContent = this.playing ? "❚❚" : "▶";
      if (this.playing) { this.clock = this.data[this.index].t; this.run(); }
    }

    // The auto camera circles the rig, rises over the whole scene and comes back, as in the videos.
    // Taking the view in hand (drag, wheel, pinch) ends it where it is.
    setTouring(on) {
      if (on === this.touring) return;
      this.touring = on; this.tourBox.checked = on;
      if (!on) { this.follow.checked = this.pull < 0.5; return; }
      this.tour = { seconds: 0, from: { ...this.view, pull: this.pull } };
      if (!this.previewing) this.setPlaying(true);
      this.run();
    }
    tourStep(dt) {
      const tour = this.tour; tour.seconds += dt;
      const wave = (1 - Math.cos(2 * Math.PI * tour.seconds / 24)) / 2, ease = (x) => { const c = Math.min(1, Math.max(0, x)); return c * c * (3 - 2 * c); };
      const near = this.defaultDistance(true), far = this.previewing ? 1.5 * near : this.defaultDistance(false);
      const arrive = ease(tour.seconds / 2), mix = (a, b, t) => a + (b - a) * t;
      this.view.yaw += 0.16 * dt;
      this.view.pitch = mix(tour.from.pitch, mix(0.32, 0.95, wave), arrive);
      this.view.distance = Math.exp(mix(Math.log(tour.from.distance), mix(Math.log(near), Math.log(far), wave), arrive));
      this.pull = mix(tour.from.pull, wave, arrive);
      // Follow a smoothed rig, so its sway does not shake the picture.
      const goal = this.goal(), k = 1 - Math.exp(-dt / 0.4);
      this.target = (this.target || goal).map((v, axis) => v + (goal[axis] - v) * k);
    }

    // One loop drives the playback and the auto camera.
    run() {
      if (this.running) return;
      this.running = true;
      let last = performance.now();
      const step = (now) => {
        if (!this.playing && !this.touring) { this.running = false; return; }
        const dt = Math.max(0, now - last) / 1000; last = now;
        if (this.playing) {
          this.clock += dt * Number(this.speed.value);
          if (this.clock > this.data[this.data.length - 1].t) { this.clock = this.data[0].t; this.target = null; }
          while (this.index < this.data.length - 1 && this.data[this.index + 1].t <= this.clock) this.index++;
          if (this.data[this.index].t > this.clock) this.index = 0;
          this.time.value = String(this.index);
        }
        if (this.touring && this.data) this.tourStep(Math.min(dt, 0.1));
        else this.target = null;
        this.draw();
        requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    }

    // Full screen: the 3D view with its controls. Where the browser has no full screen for a page's
    // part (iPhones), the view fills the window instead.
    get full() { return this.root.classList.contains("scene-full"); }
    setFull(on) {
      if (on === this.full) return;
      this.root.classList.toggle("scene-full", on);
      document.documentElement.classList.toggle("scene-full-open", on);
      this.fullButton.textContent = on ? tr("Exit full screen") : tr("Full screen");
      if (on && this.root.requestFullscreen) this.root.requestFullscreen().catch(() => { /* fills the window */ });
      if (!on && document.fullscreenElement) document.exitFullscreen().catch(() => { /* already out */ });
      this.draw();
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
        this.setTouring(false);
        this.view.yaw -= (e.clientX - x0) * 0.01;
        this.view.pitch = Math.max(-1.45, Math.min(1.45, this.view.pitch + (e.clientY - y0) * 0.01));
        this.draw();
      });
      const up = (e) => { pointers.delete(e.pointerId); pinch = null; };
      this.canvas.addEventListener("pointerup", up); this.canvas.addEventListener("pointercancel", up);
      this.canvas.addEventListener("wheel", (e) => { e.preventDefault(); this.zoom(Math.exp(e.deltaY * 0.001)); }, { passive: false });
    }
    defaultDistance(near = this.follow.checked) {
      if (this.previewing) return { radar: 0.55, lidar: 1.3, camera: 1.0 }[this.mode];
      if (this.mode === "lidar") return near ? 0.7 : 1.1 * this.extent;
      if (this.mode === "camera") return near ? 0.75 : 1.1 * this.extent;
      return near ? 0.45 * this.modelScale : 1.25 * this.extent + 0.6;
    }
    zoom(factor) { this.setTouring(false); this.view.distance = Math.max(0.15, Math.min(60, this.view.distance * factor)); this.draw(); }

    // The point the view turns about, before the auto camera's smoothing.
    goal() {
      const middle = this.center || [0, 0, 0];
      if (!this.data || this.previewing) return middle;
      return this.data[this.index].p.map((v, axis) => v + (middle[axis] - v) * this.pull);
    }
    camera(width, height) {
      const { yaw, pitch, distance } = this.view;
      const c = this.target || this.goal();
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
      project.eye = eye; project.target = c;
      return project;
    }

    draw() {
      const canvas = this.canvas, dpr = window.devicePixelRatio || 1;
      const width = canvas.clientWidth, height = canvas.clientHeight;
      if (!width || !height) return;
      if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) { canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr); }
      const g = canvas.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
      const css = getComputedStyle(canvas), color = (name) => css.getPropertyValue(name).trim();
      g.fillStyle = color("--bg"); g.fillRect(0, 0, width, height);
      this.solid = null;
      if (!this.data) {
        g.fillStyle = color("--muted"); g.font = "14px Inter, sans-serif"; g.textAlign = "center";
        g.fillText(tr("Run a check to see the rig in 3D."), width / 2, height / 2); this.drawPlot(); return;
      }
      const project = this.camera(width, height);
      const line = (a, b, stroke, lineWidth = 1, dash = []) => {
        const p = project(a), q = project(b); if (!p || !q) return;
        g.strokeStyle = stroke; g.lineWidth = lineWidth; g.setLineDash(dash);
        g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); g.stroke(); g.setLineDash([]);
      };
      const polygon = (points, fill, stroke, alpha = 1, dash = [], strokeWidth = 1) => {
        const q = points.map(project); if (q.some((v) => !v)) return;
        g.beginPath(); q.forEach((v, i) => (i ? g.lineTo(v[0], v[1]) : g.moveTo(v[0], v[1]))); g.closePath();
        g.globalAlpha = alpha; if (fill) { g.fillStyle = fill; g.fill(); }
        g.globalAlpha = 1; if (stroke) { g.strokeStyle = stroke; g.lineWidth = strokeWidth; g.setLineDash(dash); g.stroke(); g.setLineDash([]); }
      };
      // Solid models: back faces culled, the rest painted far to near with simple lighting.
      const faces = [];
      const addModel = (model, origin, R, k) => {
        for (const face of model) {
          const points = face.points.map((v) => add(origin, scale(apply(R, v), k))), n = apply(R, face.normal);
          const centre = scale(points.reduce(add), 1 / points.length), view = sub(centre, project.eye);
          if (n[0]*view[0] + n[1]*view[1] + n[2]*view[2] >= 0) continue;
          const projected = project(centre); if (!projected) continue;
          const key = Math.max(0, n[0]*LIGHT[0] + n[1]*LIGHT[1] + n[2]*LIGHT[2]);
          const fillLight = Math.max(0, -(n[0]*LIGHT[0] + n[1]*LIGHT[1]) * 0.6 - n[2] * 0.2);
          const light = 0.5 + 0.5 * key + 0.18 * fillLight;
          const lift = scale(face.normal, 2e-4);  // decals sit just above their face
          const decals = (face.decals || []).map((d) => ({ points: d.points.map((v) => add(origin, scale(apply(R, add(v, lift)), k))), fill: shade(d.color, light) }));
          faces.push({ points, depth: projected[2], fill: shade(face.color, light), smooth: face.smooth, decals });
        }
      };
      // Curved sides are drawn edge to edge in their own colour (no seams); flat faces get a
      // thin outline. Decals are painted right after their face.
      const paintModels = () => faces.sort((a, b) => b.depth - a.depth).forEach((f) => {
        polygon(f.points, f.fill, f.smooth ? f.fill : "rgba(15,23,42,.35)", 1, [], 0.6);
        for (const d of f.decals) polygon(d.points, d.fill, d.fill, 1, [], 0.4);
      });
      const ghost = (edges, origin, R, k) => edges.forEach(([a, b]) => line(add(origin, scale(apply(R, a), k)), add(origin, scale(apply(R, b), k)), color("--fail"), 1.5, [4, 3]));
      const axes = (origin, R, length) => {
        for (let axis = 0; axis < 3; axis++) {
          const e = [0, 0, 0]; e[axis] = 1;
          line(origin, add(origin, scale(apply(R, e), length)), AXIS_COLORS[axis], 1.5);
        }
      };
      if (this.night) {
        // The same view through the night renderer: a lit floor, and the hall or room as solids.
        const { NightRenderer } = window.CalibrexNight, span = 6 * this.extent;
        const solid = this.nightRenderer || (this.nightRenderer = new NightRenderer(canvas));
        solid.begin({ eye: project.eye, target: project.target, up: [0, 0, 1], fov: 0.9, haze: Math.max(1, this.view.distance / 8) }, width, height);
        const inside = !this.previewing && this.mode !== "radar";
        if (inside) { solid.room(this.room); solid.boxes(this.obstacles, this.data[this.index].p); }
        else { solid.room([[this.center[0] - span, this.center[1] - span, this.floor], [this.center[0] + span, this.center[1] + span, this.floor + 1]], { walls: false }); solid.solids = []; }
        this.solid = solid;
      }
      // Floor grid.
      const step = Math.pow(10, Math.floor(Math.log10(this.extent))) / 2, half = Math.ceil(this.extent / step) * step;
      if (!this.solid) for (let s = -half; s <= half + 1e-9; s += step) {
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
      else if (this.mode === "camera") { this.drawCamera(context); if (!this.previewing) this.drawOverlay(); }
      else this.drawRadar(context);
      if (this.previewing) {
        this.readout.innerHTML = tr("Preview · dashed red: the deployed mounting the sliders set") + "<br>" +
          `<span style="opacity:.7">${tr("run the check to simulate the recording")}</span>`;
      }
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
      if (this.previewing) return;
      arrow(radar, current.vDep, color("--fail"));
      arrow(radar, current.vTrue, color("--accent"));
      this.readout.innerHTML = tr("t = {t} s · radar speed {speed} m/s", { t: current.t.toFixed(1), speed: current.speed.toFixed(2) }) + "<br>" +
        `${tr("angle between the arrows <b>{angle}°</b>", { angle: current.value.toFixed(2) })}<br><span style="opacity:.7">${tr("sensors and lever arm drawn ×{k}", { k })}</span>`;
    }

    drawLidar({ g, line, polygon, addModel, paintModels, ghost, axes, color, project, current }) {
      let keyframe = null;
      if (!this.previewing) {
        // The room's outline: walls and the boxes the scans hit.
        const outline = (lo, hi, stroke) => boxEdges({ c: lo.map((v, k) => (v + hi[k]) / 2), h: lo.map((v, k) => (hi[k] - v) / 2) }).forEach(([a, b]) => line(a, b, stroke, 1));
        if (!this.solid) {
          outline(this.room[0], this.room[1], color("--line"));
          this.obstacles.forEach(([lo, hi]) => outline(lo, hi, color("--muted")));
        }
        // The latest keyframe at or before now, with the reference pose of its own scan.
        keyframe = this.keyframeNow(current);
        const pose = this.data[keyframe.sample], Rw = pose.R, p = pose.p;
        const dots = (points, toWorld, fill, size) => {
          if (this.solid) { this.solid.cloud(points.map(toWorld), [0, 1], { color: fill, size: 0.012 * size, slack: 0.5 }); return; }
          g.fillStyle = fill;
          for (const q of points) { const s = project(toWorld(q)); if (s) g.fillRect(s[0] - size / 2, s[1] - size / 2, size, size); }
        };
        dots(keyframe.reference_points_m, (q) => add(p, apply(Rw, q)), color("--text"), 2);
        dots(keyframe.target_points_m, (q) => add(p, apply(Rw, add(apply(this.Rtrue, q), this.lever))), color("--accent"), 2.5);
        dots(keyframe.target_points_m, (q) => add(p, apply(Rw, add(apply(this.Rdep, q), this.leverDeployed))), color("--fail"), 2);
      }
      // The rig at the shown time: the reference LiDAR, the second one on its true extrinsic and a
      // ghost of it where the deployed extrinsic puts it.
      const R2 = mul(current.R, this.Rtrue), p2 = add(current.p, apply(current.R, this.lever));
      const Rg = mul(current.R, this.Rdep), pg = add(current.p, apply(current.R, this.leverDeployed));
      line(current.p, p2, "#64748b", 4);  // mounting bar
      if (this.fovDeg) {
        // The solid-state LiDAR's circular field of view about its +x axis, true and deployed.
        const half = this.fovDeg * Math.PI / 360, n = 36;
        const rim = (R, origin) => Array.from({ length: n }, (_, i) => {
          const a = 2 * Math.PI * i / n;
          return add(origin, apply(R, scale([Math.cos(half), Math.sin(half) * Math.cos(a), Math.sin(half) * Math.sin(a)], FOV_RANGE)));
        });
        const far = rim(R2, p2), off = rim(Rg, pg);
        for (let i = 0; i < n; i++) polygon([p2, far[i], far[(i + 1) % n]], color("--accent"), null, 0.06);
        polygon(far, null, color("--accent"));
        for (let i = 0; i < n; i += n / 4) line(pg, off[i], color("--fail"), 1.5, [4, 3]);
        polygon(off, null, color("--fail"), 1, [4, 3]);
      }
      addModel(LIDAR_MODEL, current.p, current.R, 1);
      addModel(this.fovDeg ? SOLID_STATE_MODEL : LIDAR_MODEL, p2, R2, 1);
      paintModels();
      ghost(this.fovDeg ? boxEdges(SOLID_STATE_HOUSING) : prismEdges(PUCK), pg, Rg, 1);
      axes(current.p, current.R, this.axisLength);
      axes(p2, R2, this.axisLength);
      if (!keyframe) return;
      this.readout.innerHTML = tr("t = {t} s · clouds of the scan at {at} s", { t: current.t.toFixed(1), at: keyframe.time_s.toFixed(1) }) + "<br>" +
        `${tr("deployed extrinsic moves the second LiDAR's points by <b>{cm} cm</b> (mean)", { cm: keyframe.value.toFixed(1) })}<br><span style="opacity:.7">${tr("sensors at real size")}</span>`;
    }

    // The keyframe at or before the shown time.
    keyframeNow(current) {
      let keyframe = this.keyframes[0];
      for (const k of this.keyframes) if (k.time_s <= current.t + 1e-6) keyframe = k;
      return keyframe;
    }

    drawCamera({ g, line, polygon, addModel, paintModels, axes, color, project, current }) {
      const keyframe = this.previewing ? null : this.keyframeNow(current);
      if (keyframe) {
        const outline = (lo, hi, stroke) => boxEdges({ c: lo.map((v, k) => (v + hi[k]) / 2), h: lo.map((v, k) => (hi[k] - v) / 2) }).forEach(([a, b]) => line(a, b, stroke, 1));
        if (!this.solid) {
          outline(this.room[0], this.room[1], color("--line"));
          this.obstacles.forEach(([lo, hi]) => outline(lo, hi, color("--muted")));
        }
        const pose = this.data[keyframe.sample];
        g.fillStyle = color("--muted");
        // At night the scan is coloured by height, and the hall hides what is behind its boxes.
        if (this.solid) this.solid.cloud(keyframe.lidar_points_m.map((q) => add(pose.p, apply(pose.R, q))), [this.room[0][2], this.room[1][2] * 0.75], { size: 0.03 });
        else for (const q of keyframe.lidar_points_m) {
          const s = project(add(pose.p, apply(pose.R, q))); if (s) g.fillRect(s[0] - 1, s[1] - 1, 2, 2);
        }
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
      if (!keyframe) return;
      this.readout.innerHTML = tr("t = {t} s · image and scan at {at} s", { t: current.t.toFixed(1), at: keyframe.time_s.toFixed(1) }) + "<br>" +
        `${tr("deployed extrinsic moves the edges by <b>{px} px</b> (mean)", { px: keyframe.value.toFixed(1) })}<br><span style="opacity:.7">${tr("sensors at real size; camera axes: z forward")}</span>`;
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
      g.fillText(tr("camera image at {t} s · LiDAR scan (faint) and its depth edges projected into it", { t: keyframe.time_s.toFixed(1) }), 8, 15);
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
  // The sensor models, for the night renderer (sim-night.js) and the videos.
  SimScene.MODELS = { lidar: LIDAR_MODEL, solidState: SOLID_STATE_MODEL, camera: CAMERA_MODEL, imu: IMU_MODEL, radar: RADAR_MODEL };
  window.CalibrexSimScene = SimScene;
})();
