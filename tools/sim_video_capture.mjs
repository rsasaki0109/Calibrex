// Draw the frames of the 3D simulation video (tools/sim_video.py runs several of these).
//
// Usage: node tools/sim_video_capture.mjs BASE_URL DATA.json OUT_DIR en|ja WORKER WORKERS [STEP]
// BASE_URL serves docs/. The worker draws every WORKERS-th frame, starting at WORKER, of every
// STEP-th frame of the video, as OUT_DIR/00000.jpg ...; worker 0 also writes stage.json.
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const { chromium } = createRequire(import.meta.url)("playwright");
const [base, data, out, lang, worker, workers, step = "1"] = process.argv.slice(2);
const here = dirname(fileURLToPath(import.meta.url));
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
await page.route("**/stage.html", (r) => r.fulfill({ contentType: "text/html", body: readFileSync(join(here, "sim_video_stage.html")) }));
await page.route("**/stage-data.json", (r) => r.fulfill({ contentType: "application/json", body: readFileSync(data) }));
await page.goto(new URL("stage.html", base).href);
const stage = await page.evaluate((l) => setup(l), lang);
if (worker === "0") writeFileSync(join(out, "stage.json"), JSON.stringify(stage));
for (let frame = Number(worker) * Number(step); frame < stage.frames; frame += Number(workers) * Number(step)) {
  await page.evaluate((f) => render(f), frame);
  await page.screenshot({ path: join(out, `${String(frame).padStart(5, "0")}.jpg`), type: "jpeg", quality: 95 });
  if (errors.length) break;
}
await browser.close();
if (errors.length) { console.error(errors.join("\n")); process.exit(1); }
