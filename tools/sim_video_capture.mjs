// Draw the frames of the 3D simulation video (tools/sim_video.py runs several of these).
//
// Usage: node tools/sim_video_capture.mjs BASE_URL DATA.json OUT_DIR en|ja WORKER WORKERS [bare SCENE:FRAME,...]
// BASE_URL serves docs/. The worker draws every WORKERS-th frame of the video, starting at WORKER, as
// OUT_DIR/00000.jpg ...; worker 0 also writes stage.json. With `bare` it draws only the frames listed (each
// a scene and a frame of it), numbered as listed and without words, as PNG, and errors-WORKER.json with
// the calibration error (deg) drawn in each.
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const { chromium } = createRequire(import.meta.url)("playwright");
const [base, data, out, lang, worker, workers, bare, picks] = process.argv.slice(2);
const here = dirname(fileURLToPath(import.meta.url));
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
await page.route("**/stage.html", (r) => r.fulfill({ contentType: "text/html", body: readFileSync(join(here, "sim_video_stage.html")) }));
await page.route("**/stage-data.json", (r) => r.fulfill({ contentType: "application/json", body: readFileSync(data) }));
await page.goto(new URL("stage.html", base).href);
const stage = await page.evaluate((l) => setup(l.lang, l.bare), { lang, bare: bare === "bare" });
if (worker === "0") writeFileSync(join(out, "stage.json"), JSON.stringify(stage));
const frames = bare === "bare"
  ? picks.split(",").map((pick) => { const [name, at] = pick.split(":"); return stage.scenes.find((s) => s.name === name).start + Number(at); })
  : Array.from({ length: stage.frames }, (_, k) => k);
const drawn = {}, kind = bare === "bare" ? { type: "png" } : { type: "jpeg", quality: 95 };
for (let k = Number(worker); k < frames.length && !errors.length; k += Number(workers)) {
  drawn[k] = await page.evaluate((f) => render(f), frames[k]);
  await page.screenshot({ path: join(out, `${String(k).padStart(5, "0")}.${bare === "bare" ? "png" : "jpg"}`), ...kind });
}
if (bare === "bare") writeFileSync(join(out, `errors-${worker}.json`), JSON.stringify(drawn));
await browser.close();
if (errors.length) { console.error(errors.join("\n")); process.exit(1); }
