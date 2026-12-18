// Capture the raw frames of the simulator README GIF from the running page (tools/simulator_gif.py).
//
// Usage: node tools/simulator_gif_capture.mjs URL OUT_DIR
// Writes PNG clips and capture.json (per frame: the clips, and the check results shown) into
// OUT_DIR. Every number in the GIF comes from a real `calibrex check` run in the page.
import { mkdirSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const [url, out] = process.argv.slice(2);
if (!url || !out) { console.error("usage: node tools/simulator_gif_capture.mjs URL OUT_DIR"); process.exit(2); }
mkdirSync(out, { recursive: true });

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 1, colorScheme: "dark" });
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
await page.goto(url);
await page.waitForFunction(() => !document.getElementById("run").disabled, null, { timeout: 300000 });

const frames = [];
let n = 0;
const clip = async (selector) => {
  const name = `clip-${String(n++).padStart(4, "0")}.png`;
  await (await page.$(selector)).screenshot({ path: join(out, name) });
  return name;
};
const run = async () => {
  await page.click("#run");
  await page.waitForFunction(() => document.getElementById("run").textContent === "Run check", null, { timeout: 300000 });
};
const result = () => page.evaluate(() => {
  const badge = document.querySelector(".verdict-badge");
  const heads = [...document.querySelectorAll(".axis-head")].map((h) => h.textContent.replace(/\s+/g, " ").trim());
  return { verdict: badge ? badge.textContent.trim() : null, axes: heads };
});
const view = (v) => page.evaluate((v) => { Object.assign(scene.view, v); scene.draw(); }, v);
const at = (index) => page.evaluate((i) => {
  scene.index = Math.min(i, scene.data.length - 1); scene.time.value = String(scene.index); scene.draw();
}, index);

// Act 1: camera + LiDAR, pitch 4 deg. The rig walks; the image overlay shows the depth edges
// placed with the true (teal) and the deployed (red) extrinsic.
await page.click("text=Camera + LiDAR");
await page.click("#presets >> text=Pitch 2°");
await page.$eval("#pitch_error_deg", (el) => { el.value = 4; el.dispatchEvent(new Event("input")); });
await run();
const camera = await result();
await page.$eval("section[aria-labelledby=scene-title]", (el) => el.scrollIntoView());
await page.evaluate(() => { scene.readout.style.display = "none"; });
const count = await page.evaluate(() => scene.data.length);
for (let i = 0; i < count; i += Math.ceil(count / 6)) {
  await at(i);
  await view({ yaw: -2.3 + 0.03 * i, pitch: 0.3, distance: 0.55 });
  frames.push({ act: "camera", scene: await clip(".scene-canvas"), overlay: await clip(".scene-overlay"), result: camera });
}

// Act 2: the same rig up close, orbiting: the camera and the LiDAR at real size, the camera's true
// view (teal) and where the deployed extrinsic says it looks (dashed red).
await at(6);
for (let i = 0; i < 8; i++) {
  await view({ yaw: -2.6 + (2 * Math.PI / 8) * i, pitch: 0.5, distance: 0.55 });
  frames.push({ act: "rig", scene: await clip(".scene-canvas"), result: camera });
}
await page.evaluate(() => { scene.readout.style.display = ""; });

// Act 3: sweep the camera's pitch from 0 to 10 deg in 7 steps: one frame per finished step.
await page.click("text=Camera + LiDAR");
await page.evaluate(() => { document.getElementById("sweep-box").open = true; });
await page.click("#presets >> text=Correct");
await page.selectOption("#sweep-axis", "pitch_error_deg");
await page.fill("#sweep-max", "10");
await page.selectOption("#sweep-steps", "7");
await page.click("#sweep-run");
for (let step = 1; step <= 7; step++) {
  await page.waitForFunction((s) => document.querySelectorAll("#sweep-table tbody tr").length >= s, step, { timeout: 300000 });
  await page.$eval("#sweep-card", (el) => el.scrollIntoView());
  const rows = await page.$$eval("#sweep-table tbody tr", (r) => r.map((row) => [...row.cells].map((c) => c.textContent.trim())));
  frames.push({ act: "sweep", plot: await clip("#sweep-plot svg"), rows, summary: (await page.textContent("#sweep-summary")).trim() });
}
await page.waitForFunction(() => /^Sweep (done|stopped|failed)/.test(document.getElementById("status").textContent), null, { timeout: 300000 });

const version = await page.evaluate(() => document.getElementById("status").textContent);
writeFileSync(join(out, "capture.json"), JSON.stringify({ url, frames, errors, status: version }, null, 1));
await browser.close();
if (errors.length) { console.error("page errors:", errors); process.exit(1); }
console.log(`captured ${frames.length} frames into ${out}`);
