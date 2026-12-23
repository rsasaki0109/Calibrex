// Capture the frames of the Calibrex promo video from the running simulator (tools/promo_video.py).
//
// Usage: node tools/promo_video_capture.mjs BASE_URL OUT_DIR [en|ja]
// The language picks the captions and the cards' text; the simulator page itself stays in English.
// BASE_URL serves docs/ (so BASE_URL + "app/simulate.html" is the simulator). Writes PNG frames
// and capture.json (per frame: the file and how long it is shown, plus the check results the
// video shows) into OUT_DIR. Every verdict in the video is what the page's real `calibrex check`
// returned; the title and end cards are the only frames not taken from the page.
import { mkdirSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const [base, out, lang = "en"] = process.argv.slice(2);
if (!base || !out || !["en", "ja"].includes(lang)) { console.error("usage: node tools/promo_video_capture.mjs BASE_URL OUT_DIR [en|ja]"); process.exit(2); }
mkdirSync(out, { recursive: true });

const FRAME = 1000 / 30;
const SITE = "rsasaki0109.github.io/Calibrex/sim/";
// Every caption and card line, by language. The tally comes from the page ("✓ 25 of 25 right").
const right = (tally) => { const [, a, b] = tally.match(/(\d+) of (\d+) right/); return { a, b }; };
const TEXT = {
  en: {
    title: `<h1>Is your robot's calibration<br>still right?</h1><p>Break it in the browser. Watch the check catch it.</p>`,
    link: "One link. No install.",
    rig: "The camera + LiDAR rig in 3D, the moment the page opens",
    tilt: ["Put the camera's calibration 4° off in pitch", "the camera stays put; dashed red: where the calibration file says it looks"],
    hookTilt: ["A 4° tilt.", "in the camera's calibration file"],
    run: ["Run the real calibrex check", "in your browser, under Pyodide: nothing is uploaded"],
    fail: (s) => ["FAIL: the check caught the 4° pitch error", `and the page grades it against the injected truth · real run ${s} s, sped up`],
    hookCaught: ["Caught.", "by the real calibrex check, in your browser"],
    replay: ["Replay the simulated recording", "teal: the true extrinsic · red: the deployed one, off by 4°"],
    sweep: ["Sweep two axes: 25 real checks", "pitch × yaw error, 0–1.6° each, every cell graded against the injected truth"],
    tally: (t, s) => [`${t}: no error missed, no false alarm`, `simulated, nearly noise-free data: not accuracy evidence · real runs ${s} s, sped up`],
    hookTally: (t) => [`${t.replace(/^✓\s*/, "")}.`, "no error missed, no false alarm (simulated data)"],
    pair: ["Two LiDARs, too. Solid-state included", "the second one: a solid-state LiDAR with a 70° view"],
    corridor: ["An empty 80 m corridor: too little to go on", "move along it, and the scans look almost the same"],
    unseen: (n, of, axes) => ["It won't guess.", `${n} of ${of} axes judged. Along the corridor (${axes}) it says "not judged" (simulated data)`],
    clock: (ms, axis, was, now) => ["It was the clocks.", `The mounting is right. Undo a ${ms} ms clock offset: ${axis} error ${was}° → ${now}° (simulated)`],
    end: `<h1>Check your calibration<br>before you trust it.</h1>
  <p>Open-source calibration checks for robots: camera · LiDAR · radar · IMU</p>`,
    endNote: "simulated data; every verdict shown came from a real calibrex check run",
  },
  ja: {
    title: `<h1>そのロボットのキャリブレーション、<br>まだ合っていますか？</h1><p>ブラウザで壊して、チェックが見抜くのを見る。</p>`,
    link: "リンクを開くだけ。インストール不要。",
    rig: "開いた瞬間、カメラ + LiDAR のリグが 3D で表示",
    tilt: ["カメラのキャリブレーションを pitch 方向に 4° ずらす", "カメラ自体は動かない。赤い点線：キャリブレーションファイル上の向き"],
    hookTilt: ["4° のずれ。", "カメラのキャリブレーションファイルに"],
    run: ["本物の calibrex check を実行", "ブラウザ内の Pyodide で動作。データはどこにも送られない"],
    fail: (s) => ["FAIL：pitch の 4° のずれを検出", `注入した真値と照合して採点 · 実際の実行 ${s} 秒（早送り）`],
    hookCaught: ["見抜いた。", "本物の calibrex check が、ブラウザの中で"],
    replay: ["シミュレーションした記録を再生", "青緑：真の外部パラメータ · 赤：4° ずれた運用中のもの"],
    sweep: ["2 軸スイープ：25 回の本物のチェック", "pitch × yaw の誤差をそれぞれ 0〜1.6°、全セルを注入した真値と照合"],
    tally: (t, s) => { const { a, b } = right(t); return [`✓ ${b} 件中 ${a} 件正解：見逃しゼロ、誤検知ゼロ`, `シミュレーションのほぼノイズなしのデータで、精度の証拠ではない · 実際の実行 ${s} 秒（早送り）`]; },
    hookTally: (t) => { const { a, b } = right(t); return [`${a} / ${b} 正解。`, "見逃しゼロ、誤検知ゼロ（シミュレーションデータ）"]; },
    pair: ["LiDAR 同士の組も。solid-state にも対応", "2 台目：視野 70° の solid-state LiDAR"],
    corridor: ["何もない 80 m の廊下。手がかりが足りない場所", "前後に動いても、スキャンの見え方はほとんど変わらない"],
    unseen: (n, of, axes) => ["見えない軸は、判定しない。", `${of} 軸中 ${n} 軸だけを判定。廊下の向き（${axes}）は「判定していない」と表示（シミュレーション）`],
    clock: (ms, axis, was, now) => ["ずれていたのは、時計。", `取り付けは正しい。${ms} ms の時刻ずれを直すと、${axis} の誤差は ${was}° → ${now}°（シミュレーション）`],
    end: `<h1>信じる前に、<br>キャリブレーションをチェック。</h1>
  <p>ロボット向けオープンソースのキャリブレーションチェック：カメラ · LiDAR · レーダー · IMU</p>`,
    endNote: "シミュレーションデータ。表示した判定はすべて本物の calibrex check の実行結果",
  },
}[lang];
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
// The cold open is captured along the way (it needs the results) and played first.
const frames = [];
const hook = [];
let into = frames;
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
  into.push({ file, ms: Math.round(ms), ...text });
};
// at: "bottom" or "top", where tools/promo_video.py draws the caption; "punch" draws it large,
// for the cold open.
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
    font-family: Inter, "Noto Sans CJK JP", "IPAPGothic", system-ui, sans-serif; }
  .brand { display: inline-flex; gap: 16px; align-items: center; font-size: 30px; font-weight: 700; color: #5eead4; }
  h1 { font-size: 64px; line-height: 1.08; margin: 26px 0 18px; letter-spacing: -0.02em; }
  p { font-size: 26px; color: #cbd5e1; margin: 8px 0; }
  .url { display: inline-block; margin-top: 26px; padding: 14px 28px; border-radius: 14px; background: #14b8a6;
    color: #04211e; font-size: 30px; font-weight: 700; }
  small { display: block; margin-top: 28px; font-size: 17px; color: #94a3b8; }`;
// A decorative wall of tiles in the verdict colours behind the title and end cards. The tiles carry
// no words: they are not verdicts, so the end card's "every verdict shown" stays true. The wall
// sweeps in from the centre over the card's first `reveal` frames.
const MOSAIC_CSS = `
  #wall { position: fixed; inset: -20px; display: grid; grid-template-columns: repeat(17, 1fr); gap: 8px; padding: 8px; }
  #wall i { border-radius: 10px; opacity: 0; display: grid; place-items: center; font: 700 15px Inter, sans-serif;
    color: rgba(255, 255, 255, 0.85); font-style: normal; }
  #shade { position: fixed; inset: 0; background: radial-gradient(760px 420px at 50% 50%, rgba(15, 23, 42, 0.94) 30%, rgba(15, 23, 42, 0.55) 100%); }
  #c { position: relative; }`;
const mosaicCard = async (html, ms, reveal = 36) => {
  await page.setContent(`<!doctype html><style>${CARD_CSS}${MOSAIC_CSS}</style><main><div id="wall"></div><div id="shade"></div><div id="c" style="opacity:0">${html}</div></main>`);
  await page.evaluate(() => {
    const colors = ["#2f8f5b", "#2f8f5b", "#c26a2e", "#c8423f", "#c8423f", "#c8423f"];
    const wall = document.getElementById("wall");
    for (let k = 0; k < 17 * 10; k++) {
      const tile = document.createElement("i");
      const col = colors[(k * 7 + ((k * k) % 11)) % colors.length];
      tile.style.background = col;
      const x = (k % 17) - 8, y = Math.floor(k / 17) - 4.5;
      tile.dataset.d = String(Math.hypot(x, y * 1.4) / 11);
      wall.append(tile);
    }
    return document.fonts.ready;
  });
  cam = { x: 0, y: 0, w: 1280 };
  say("");
  const step = (t) => page.evaluate((t) => {
    for (const tile of document.querySelectorAll("#wall i")) {
      const a = Math.max(0, Math.min(1, (t * 1.5 - Number(tile.dataset.d)) * 4));
      tile.style.opacity = String(a * 0.9); tile.style.transform = `scale(${0.6 + 0.4 * a})`;
    }
    const c = document.getElementById("c"), o = Math.max(0, Math.min(1, (t - 0.25) / 0.5));
    const e = o < 0.5 ? 2 * o * o : 1 - (-2 * o + 2) ** 2 / 2;
    c.style.opacity = String(e); c.style.transform = `scale(${0.94 + 0.06 * e})`;
  }, t);
  for (let i = 1; i <= reveal; i++) { await step(i / reveal); await shot(); }
  await shot(ms - reveal * FRAME);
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
// Cold-open shots: the page's readout hidden, frames into the hook bucket, the caption drawn large.
const punch = async (caption, sub, body) => {
  const keep = { cam: { ...cam }, text };
  await page.evaluate(() => { scene.readout.style.display = "none"; });
  into = hook;
  say(caption, sub, "punch");
  await body();
  into = frames;
  ({ cam, text } = { cam: keep.cam, text: keep.text });
  await page.evaluate(() => { scene.readout.style.display = ""; });
};
const pythonReady = () => page.waitForFunction(() => !document.getElementById("run").disabled, null, { timeout: 300000 });

// 1. Title card (after the cold open, which is captured below and played first).
await mosaicCard(`<div class="brand">◈ Calibrex</div>
  ${TEXT.title}`, 2900);

// 2. One link opens the simulator; the rig is in 3D the moment the page opens.
await page.goto(`${base}app/simulate.html#pair=camera-lidar`);
await page.waitForSelector("#scene canvas");
await page.addStyleTag({ content: "::-webkit-scrollbar { display: none; }" });
await page.evaluate((css) => { window.POINTER_CSS = css; }, POINTER);
cam = { x: 0, y: 0, w: 1280 };
say(TEXT.link, SITE);
await shot(1800);
const sceneBox = await box("#scene");
const rig = { x: 170, y: sceneBox.y - 70, w: 940 };
say(TEXT.rig);
await move(rig, 22);
// Closer than the page's default framing, so the sensor models fill the frame.
const start = await page.evaluate(() => ({ ...scene.view }));
for (let i = 1; i <= 60; i++) {
  await view({
    yaw: start.yaw + 0.9 * Math.sin((i / 60) * Math.PI), pitch: start.pitch + 0.12 * Math.sin((i / 60) * 2 * Math.PI),
    distance: start.distance * (1 - 0.4 * ease(Math.min(1, i / 30))),
  });
  await shot();
}
await view({ ...start, distance: start.distance * 0.6 });

// 3. Drag the pitch error: the dashed red ghost (the deployed mounting) turns away from the truth.
say(...TEXT.tilt);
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

// Cold open, shot 1: up close on the rig, the deployed camera tips 4° away from the truth.
await punch(...TEXT.hookTilt, async () => {
  const canvas = await box("#scene canvas");
  cam = { x: canvas.x + canvas.w / 2 - 260, y: canvas.y + canvas.h / 2 - 150, w: 520 };
  const v0 = await page.evaluate(() => ({ ...scene.view }));
  for (let i = 0; i < 44; i++) {
    const t = Math.max(0, Math.min(1, (i - 8) / 22));
    await setPitch(Math.round(4 * ease(t) * 10) / 10);
    await view({ yaw: v0.yaw + 0.35 - 0.012 * i, distance: v0.distance * (0.8 - 0.004 * i) });
    await shot();
  }
  await view(v0);
  await setPitch(4);
});

// 4. Run the real check under Pyodide.
await pythonReady();
const runBox = await box("#run");
say(...TEXT.run);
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
say(...TEXT.fail(seconds.toFixed(1)));
await move(around(await box("section[aria-labelledby=result-title]"), 760), 20);
await shot(3000);

// Cold open, shot 2: push in on the verdict.
await punch(...TEXT.hookCaught, async () => {
  const banner = await box("#result .truth");
  for (let i = 0; i < 40; i++) {
    const w = 680 - 160 * ease(i / 39);
    cam = { x: banner.x + banner.w / 2 - w / 2, y: banner.y - 24, w };
    await shot();
  }
});

// 5. Replay the simulated recording in 3D.
say(...TEXT.replay);
await move(around(await box("#scene"), 900, 12), 20);
const count = await page.evaluate(() => scene.data.length);
const replay = await page.evaluate(() => ({ ...scene.view }));
for (let i = 0; i < 75; i++) {
  await page.evaluate((k) => { scene.index = k; scene.time.value = String(k); scene.draw(); }, Math.min(count - 1, Math.floor((i / 75) * count)));
  await view({ yaw: replay.yaw - 0.5 + (i / 75) * 1.0 });
  await shot();
}

// 6. Sweep two axes on a 5 x 5 grid: every cell is a real check, graded against the truth.
// The grid steps (0, 0.4, 0.8, 1.2, 1.6 deg against a 0.5 deg tolerance) keep every cell at least
// 0.1 deg (over 3 sigma) away from the pass / warn / fail boundaries at 0.5 and 1.0 deg, so a
// right verdict never hangs on which side of a boundary the estimate lands.
say(...TEXT.sweep, "top");
await page.evaluate(() => { document.getElementById("sweep-box").open = true; });
await page.click("#presets >> text=Correct");
await page.selectOption("#sweep-axis", "pitch_error_deg");
await page.fill("#sweep-max", "1.6");
await page.selectOption("#sweep-axis2", "yaw_error_deg");
await page.fill("#sweep-max2", "1.6");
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
say(...TEXT.tally(tally, gridSeconds.toFixed(0)), "top");
await shot(3400);

// Cold open, shot 3: pull back from the middle of the graded heatmap.
await punch(...TEXT.hookTally(tally), async () => {
  const plot = await box("#sweep-plot svg");
  const full = await gridCam();
  for (let i = 0; i < 44; i++) {
    const e = ease(i / 43), w = 440 + (full.w - 440) * e;
    const cx = plot.x + plot.w / 2 + (full.x + full.w / 2 - plot.x - plot.w / 2) * e;
    const cy = plot.y + plot.h / 2 - 40 + (full.y + height(full.w) / 2 - plot.y - plot.h / 2 + 40) * e;
    cam = { x: cx - w / 2, y: cy - height(w) / 2, w };
    await shot();
  }
});

// 7. Two LiDARs, the second one solid-state: a preview of the rig, no check run.
// A fresh page for each scene, so nothing is left over from the one before.
const open = async (hash) => {
  await page.goto("about:blank");
  await page.goto(`${base}app/simulate.html#pair=lidar-lidar&${hash}`);
  await page.waitForSelector("#scene canvas");
  await page.addStyleTag({ content: "::-webkit-scrollbar { display: none; }" });
  await page.waitForTimeout(500);
};
// A camera box of width w centred on the 3D view, `dy` below its middle.
const onScene = async (w, dy) => {
  const canvas = await box("#scene canvas");
  return { x: canvas.x + canvas.w / 2 - w / 2, y: canvas.y + canvas.h / 2 - height(w) / 2 + dy, w };
};
await open("scanner2=solid-state");
await page.evaluate(() => { scene.readout.style.display = "none"; });
say(...TEXT.pair);
cam = await onScene(640, 45);
const pairView = await page.evaluate(() => ({ ...scene.view }));
for (let i = 0; i < 90; i++) {
  await view({ yaw: pairView.yaw + 0.55 - 0.5 * ease(i / 89), distance: pairView.distance * (0.95 - 0.15 * ease(i / 89)) });
  await shot();
}

// 8. A correct mounting in an empty corridor: the axis along it is left unjudged. The wait for
// the run is cut, not sped up (so is the next one).
const simulated = async (hash) => {
  await open(`${hash}&duration_s=20&run=check`);
  const start = Date.now();
  await page.waitForFunction(() => runs.length === 1, null, { timeout: 300000 });
  await page.waitForTimeout(500);
  return { ...await result(), settings: hash, seconds: (Date.now() - start) / 1000 };
};
const corridor = await simulated("place=corridor");
corridor.not_judged = (await page.textContent("#result")).match(/Not judged: ([^.]+)\./)[1];
const [, judged, of] = corridor.verdict.match(/(\d+)\/(\d+)/);
await page.evaluate(() => { scene.readout.style.display = "none"; });
say(...TEXT.corridor);
cam = await onScene(700, 30);
const scans = await page.evaluate(() => scene.data.length);
for (let i = 0; i < 110; i++) {
  await page.evaluate((k) => { scene.index = k; scene.draw(); }, Math.floor(scans * (0.3 + 0.25 * (i / 110))));
  await view({ distance: 2.6, yaw: Math.PI + 0.22 - 0.2 * ease(i / 109), pitch: 0.16 });
  await shot();
}
// Large captions, as in the cold open, over the page's own words.
const words = async (b, wide, narrow) => {
  for (let i = 0; i < 24; i++) {
    const w = wide + (narrow - wide) * ease(i / 23);
    cam = { x: b.x + b.w / 2 - w / 2, y: b.y - 22, w };
    await shot();
  }
};
say(...TEXT.unseen(judged, of, corridor.not_judged), "punch");
await words(await box("#result .truth"), 700, 620);
await shot(2600);

// 9. A correct mounting and clocks 100 ms apart: check names the clocks.
const clock = await simulated("offset_s=0.1");
clock.time_offset = await page.evaluate(() => pairOf(runs[0]).time_offset);
const [, moved, now, was] = clock.time_offset.note.match(/the (\w+) error reads ([+-][\d.]+) deg instead of ([+-][\d.]+[0-9])/);
const plain = (v) => (Number(v) === 0 ? "0.00" : v.replace("-", "−"));
say(...TEXT.clock(Math.round(Math.abs(clock.time_offset.estimate_s) * 1000), moved, plain(was), plain(now)), "punch");
const said = await page.evaluateHandle(() => [...document.querySelectorAll("#result p.synthetic")].find((p) => p.textContent.startsWith("Clock offset")));
const saidBox = await said.evaluate((el) => { const r = el.getBoundingClientRect(); return { x: r.left + scrollX, y: r.top + scrollY, w: r.width, h: r.height }; });
await words(saidBox, saidBox.w + 120, saidBox.w + 40);
await shot(4000);

// 10. End card.
await mosaicCard(`<div class="brand">◈ Calibrex</div>
  ${TEXT.end}
  <div class="url">${SITE}</div>
  <small>github.com/rsasaki0109/Calibrex · ${TEXT.endNote}</small>`, 4200, 30);

const status = await page.evaluate(() => document.title);
writeFileSync(join(out, "capture.json"), JSON.stringify({
  base, lang, frames: [...hook, ...frames], errors, status,
  results_shown: {
    camera_lidar_pitch_4deg: { ...camera, seconds },
    camera_lidar_pitch_yaw_grid_5x5_0_to_1p6deg: { summary, rows, seconds: gridSeconds },
    lidar_lidar_empty_corridor: corridor,
    lidar_lidar_clock_offset_100ms: clock,
  },
}, null, 1));
await browser.close();
if (errors.length) { console.error("page errors:", errors); process.exit(1); }
console.log(`captured ${hook.length + frames.length} frames into ${out}`);
