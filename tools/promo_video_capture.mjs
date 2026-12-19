// Capture the frames of the Calibrex promo video from the running simulator (tools/promo_video.py).
//
// Usage: node tools/promo_video_capture.mjs BASE_URL OUT_DIR
// BASE_URL serves docs/ (so BASE_URL + "app/simulate.html" is the simulator). Writes PNG frames
// and capture.json (per frame: the file and how long it is shown, plus the check results the
// video shows) into OUT_DIR. Every verdict in the video is what the page's real `calibrex check`
// returned; the title and end cards are the only frames not taken from the page.
import { mkdirSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const [base, out] = process.argv.slice(2);
if (!base || !out) { console.error("usage: node tools/promo_video_capture.mjs BASE_URL OUT_DIR"); process.exit(2); }
mkdirSync(out, { recursive: true });

const FRAME = 1000 / 30;
const SITE = "rsasaki0109.github.io/Calibrex/sim/";
const VIEW = { width: 1280, height: 1000 };
const browser = await chromium.launch();
const context = await browser.newContext({ viewport: VIEW, deviceScaleFactor: 3 });
const page = await context.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });

// The "camera": a 16:9 box on the page, in page coordinates, that each frame shows. Frames are
// clipped screenshots of it at 3x, so a box narrower than the viewport zooms in and stays sharp;
// tools/promo_video.py scales every frame to 1920x1080 and draws the caption.
const frames = [];
let n = 0;
let cam = { x: 0, y: 0, w: 1280 };
let text = { caption: "", sub: "" };
const height = (w) => (w * 9) / 16;
const shot = async (ms = FRAME) => {
  const h = height(cam.w);
  const scroll = await page.evaluate(([y, h, vh]) => {
    const max = document.documentElement.scrollHeight - vh;
    scrollTo(0, Math.max(0, Math.min(max, y - (vh - h) / 2)));
    return scrollY;
  }, [cam.y, h, VIEW.height]);
  const file = `frame-${String(n++).padStart(5, "0")}.png`;
  await page.screenshot({ path: join(out, file), clip: { x: cam.x, y: cam.y - scroll, width: cam.w, height: h } });
  frames.push({ file, ms: Math.round(ms), ...text });
};
// at: "bottom" or "top", where tools/promo_video.py draws the caption.
const say = (caption, sub = "", at = "bottom") => { text = { caption, sub, at }; };
const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);
const move = async (to, steps = 18) => {
  const from = { ...cam };
  for (let i = 1; i <= steps; i++) {
    const e = ease(i / steps);
    cam = { x: from.x + (to.x - from.x) * e, y: from.y + (to.y - from.y) * e, w: from.w + (to.w - from.w) * e };
    await shot();
  }
};
const box = (selector) => page.$eval(selector, (el) => {
  const r = el.getBoundingClientRect();
  return { x: r.left + scrollX, y: r.top + scrollY, w: r.width, h: r.height };
});
// A camera box of width w centred on an element's middle, with its top at the element's top - pad.
const around = (b, w, pad = 24) => ({ x: Math.max(0, Math.min(VIEW.width - w, b.x + b.w / 2 - w / 2)), y: b.y - pad, w });

const CARD_CSS = `
  body { margin: 0; }
  main { width: 1280px; height: 720px; display: grid; place-items: center; text-align: center;
    background: radial-gradient(1200px 600px at 50% 0%, #134e4a 0%, #0f172a 60%); color: #f8fafc;
    font-family: Inter, system-ui, sans-serif; }
  .brand { display: inline-flex; gap: 16px; align-items: center; font-size: 30px; font-weight: 700; color: #5eead4; }
  h1 { font-size: 64px; line-height: 1.08; margin: 26px 0 18px; letter-spacing: -0.02em; }
  p { font-size: 26px; color: #cbd5e1; margin: 8px 0; }
  .url { display: inline-block; margin-top: 26px; padding: 14px 28px; border-radius: 14px; background: #14b8a6;
    color: #04211e; font-size: 30px; font-weight: 700; }
  small { display: block; margin-top: 28px; font-size: 17px; color: #94a3b8; }`;
const card = async (html, ms, fadeFrames = 12) => {
  await page.setContent(`<!doctype html><style>${CARD_CSS}</style><main><div id="c" style="opacity:0">${html}</div></main>`);
  await page.evaluate(() => document.fonts.ready);
  cam = { x: 0, y: 0, w: 1280 };
  say("");
  for (let i = 1; i <= fadeFrames; i++) {
    await page.$eval("#c", (el, o) => { el.style.opacity = String(o); el.style.transform = `translateY(${(1 - o) * 14}px)`; }, ease(i / fadeFrames));
    await shot();
  }
  await shot(ms - fadeFrames * FRAME);
};

// The pointer drawn over the page where the video "clicks" and "drags".
const POINTER = `
  #promo-pointer { position: absolute; z-index: 9998; width: 22px; height: 22px; margin: -11px 0 0 -11px; border-radius: 50%;
    border: 3px solid #0f172a; background: rgba(20, 184, 166, 0.6); box-shadow: 0 0 0 6px rgba(20, 184, 166, 0.18);
    display: none; pointer-events: none; }`;
const pointer = (x, y) => page.evaluate(([px, py]) => {
  let el = document.getElementById("promo-pointer");
  if (!el) {
    const style = document.createElement("style"); style.textContent = POINTER_CSS; document.head.append(style);
    el = document.createElement("div"); el.id = "promo-pointer"; document.body.append(el);
  }
  if (px === null) { el.style.display = "none"; return; }
  Object.assign(el.style, { display: "block", left: `${px}px`, top: `${py}px` });
}, [x, y]);
const view = (v) => page.evaluate((v) => { Object.assign(scene.view, v); scene.draw(); }, v);
const result = () => page.evaluate(() => ({
  verdict: document.querySelector(".verdict-badge")?.textContent.trim() ?? null,
  truth: document.querySelector(".truth")?.textContent.replace(/\s+/g, " ").trim() ?? null,
  axes: [...document.querySelectorAll(".axis-head")].map((h) => h.textContent.replace(/\s+/g, " ").trim()),
}));
const pythonReady = () => page.waitForFunction(() => !document.getElementById("run").disabled, null, { timeout: 300000 });

// 1. Title card.
await card(`<div class="brand">◈ Calibrex</div>
  <h1>Is your robot's calibration<br>still right?</h1>
  <p>Break it in the browser. Watch the check catch it.</p>`, 3200);

// 2. One link opens the simulator; the rig is in 3D the moment the page opens.
await page.goto(`${base}app/simulate.html#pair=camera-lidar`);
await page.waitForSelector("#scene canvas");
await page.addStyleTag({ content: "::-webkit-scrollbar { display: none; }" });
await page.evaluate((css) => { window.POINTER_CSS = css; }, POINTER);
cam = { x: 0, y: 0, w: 1280 };
say("One link. No install.", SITE);
await shot(2400);
const sceneBox = await box("#scene");
const rig = { x: 170, y: sceneBox.y - 70, w: 940 };
say("The camera + LiDAR rig in 3D, the moment the page opens");
await move(rig, 22);
// Closer than the page's default framing, so the sensor models fill the frame.
const start = await page.evaluate(() => ({ ...scene.view }));
for (let i = 1; i <= 75; i++) {
  await view({
    yaw: start.yaw + 0.9 * Math.sin((i / 75) * Math.PI), pitch: start.pitch + 0.12 * Math.sin((i / 75) * 2 * Math.PI),
    distance: start.distance * (1 - 0.4 * ease(Math.min(1, i / 30))),
  });
  await shot();
}
await view({ ...start, distance: start.distance * 0.6 });

// 3. Drag the pitch error: the dashed red ghost (the deployed mounting) turns away from the truth.
say("Tilt the deployed camera by 4°", "dashed red: where the calibration file says the camera looks");
const slider = await page.$eval("#pitch_error_deg", (el) => {
  const r = el.getBoundingClientRect();
  return { x: r.left + scrollX, y: r.top + scrollY + r.height / 2, w: r.width, min: Number(el.min), max: Number(el.max) };
});
const thumb = (v) => slider.x + 8 + ((v - slider.min) / (slider.max - slider.min)) * (slider.w - 16);
const setPitch = (v) => page.$eval("#pitch_error_deg", (el, v) => { el.value = v; el.dispatchEvent(new Event("input")); }, v);
await setPitch(0);
for (let i = 1; i <= 12; i++) { await pointer(thumb(0) - 70 + 70 * ease(i / 12), slider.y + 18 - 18 * ease(i / 12)); await shot(); }
for (let i = 1; i <= 45; i++) {
  const v = Math.round(4 * (1 - (1 - i / 45) ** 2) * 10) / 10;
  await setPitch(v);
  await pointer(thumb(v), slider.y);
  await shot();
}
await setPitch(4);
await shot(1000);
await pointer(null);

// 4. Run the real check under Pyodide.
await pythonReady();
const runBox = await box("#run");
say("Run the real calibrex check", "in your browser, under Pyodide: nothing is uploaded");
await move({ x: 150, y: runBox.y - 300, w: 760 }, 18);
const run = { x: runBox.x + runBox.w / 2, y: runBox.y + runBox.h / 2 };
for (let i = 1; i <= 10; i++) { await pointer(run.x - 60 + 60 * ease(i / 10), run.y + 50 - 50 * ease(i / 10)); await shot(); }
const t0 = Date.now();
await page.click("#run");
await shot(200);
await pointer(null);
while (await page.$eval("#run", (el) => el.textContent !== "Run check")) {
  await shot(150);
  await page.waitForTimeout(250);
}
const seconds = (Date.now() - t0) / 1000;
const camera = await result();
say("FAIL: the check caught the 4° pitch error", `and the page grades it against the injected truth · real run ${seconds.toFixed(1)} s, sped up`);
await move(around(await box("section[aria-labelledby=result-title]"), 760), 20);
await shot(3600);

// 5. Replay the simulated recording in 3D.
say("Replay the simulated recording", "teal: the true extrinsic · red: the deployed one, off by 4°");
await move(around(await box("#scene"), 900, 12), 20);
const count = await page.evaluate(() => scene.data.length);
const replay = await page.evaluate(() => ({ ...scene.view }));
for (let i = 0; i < 90; i++) {
  await page.evaluate((k) => { scene.index = k; scene.time.value = String(k); scene.draw(); }, Math.min(count - 1, Math.floor((i / 90) * count)));
  await view({ yaw: replay.yaw - 0.5 + (i / 90) * 1.0 });
  await shot();
}

// 6. Sweep two axes on a 5 x 5 grid: every cell is a real check, graded against the truth.
say("Sweep two axes: 25 real checks", "pitch × yaw error, 0–2° each, every cell graded against the injected truth", "top");
await page.evaluate(() => { document.getElementById("sweep-box").open = true; });
await page.click("#presets >> text=Correct");
await page.selectOption("#sweep-axis", "pitch_error_deg");
await page.fill("#sweep-max", "2");
await page.selectOption("#sweep-axis2", "yaw_error_deg");
await page.fill("#sweep-max2", "2");
await page.selectOption("#sweep-steps", "5");
const sweepBox = await box("#sweep-box");
await move({ x: 150, y: sweepBox.y + sweepBox.h - 330, w: 700 }, 20);
const go = await box("#sweep-run");
for (let i = 1; i <= 10; i++) { await pointer(go.x + go.w / 2 - 60 + 60 * ease(i / 10), go.y + go.h / 2 + 50 - 50 * ease(i / 10)); await shot(); }
const g0 = Date.now();
await page.click("#sweep-run");
await shot(200);
await pointer(null);
await page.waitForFunction(() => !document.getElementById("sweep-card").hidden, null, { timeout: 300000 });
await page.waitForSelector("#sweep-plot svg");
// Frame the sweep card from its title to the bottom of the heatmap, leaving the bottom fifth
// of the frame for the caption. Measured live: the heatmap and the Runs list above it grow.
const gridCam = async () => {
  const card0 = await box("#sweep-card");
  const plot = await box("#sweep-plot");
  const span = (plot.y + plot.h - card0.y + 30) / 0.8;
  return around(card0, Math.min(VIEW.width, Math.max(640, (span * 16) / 9)), 16);
};
await move(await gridCam(), 20);
let done = -1;
while (!/^Sweep (done|stopped|failed)/.test(await page.textContent("#status"))) {
  const cells = await page.$$eval("#sweep-table tbody tr", (r) => r.length);
  // Each run also lands in the Runs list above the sweep card, so follow the card down.
  if (cells !== done) { done = cells; cam = await gridCam(); await shot(240); }
  await page.waitForTimeout(120);
}
const gridSeconds = (Date.now() - g0) / 1000;
const summary = (await page.textContent("#sweep-summary")).replace(/\s+/g, " ").trim();
const tally = (await page.textContent("#sweep-summary .truth")).replace(/\s+/g, " ").trim();
const rows = await page.$$eval("#sweep-table tbody tr", (r) => r.map((row) => [...row.cells].map((c) => c.textContent.trim())));
cam = await gridCam();
say(`${tally} against the injected truth`, `real runs ${gridSeconds.toFixed(0)} s, sped up · simulated data, not accuracy evidence`, "top");
await shot(3800);

// 7. End card.
await card(`<div class="brand">◈ Calibrex</div>
  <h1>Check your calibration<br>before you trust it.</h1>
  <p>Open-source calibration checks for robots: camera · LiDAR · radar · IMU</p>
  <div class="url">${SITE}</div>
  <small>github.com/rsasaki0109/Calibrex · simulated data; every verdict shown came from a real calibrex check run</small>`, 4400);

const status = await page.evaluate(() => document.title);
writeFileSync(join(out, "capture.json"), JSON.stringify({
  base, frames, errors, status,
  results_shown: {
    camera_lidar_pitch_4deg: { ...camera, seconds },
    camera_lidar_pitch_yaw_grid_5x5_0_to_2deg: { summary, rows, seconds: gridSeconds },
  },
}, null, 1));
await browser.close();
if (errors.length) { console.error("page errors:", errors); process.exit(1); }
console.log(`captured ${frames.length} frames into ${out}`);
