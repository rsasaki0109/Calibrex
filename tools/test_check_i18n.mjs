// The Japanese of the bag check page (docs/app/check-i18n.js), of the IMU calibration page
// (imu-i18n.js) and of the sentences of calibrex check
// (check-sentences-ja.js, check-reasons-ja.js) keeps up with the English of the page, its scripts and Python.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const read = (path) => readFileSync(new URL(`../${path}`, import.meta.url), "utf8");
const page = read("docs/app/check.html");
const DICTIONARIES = ["sim-i18n", "check-i18n", "imu-i18n", "check-sentences-ja", "check-reasons-ja"];
function load(...names) {
  const context = vm.createContext({});
  context.window = context;
  for (const name of names) vm.runInContext(read(`docs/app/${name}.js`), context);
  return context;
}
const context = load("i18n", "check-i18n", "check-sentences-ja", "check-reasons-ja", "check-pairs", "check-dashboard");
const imuPage = read("docs/app/index.html"), imuI18n = load("i18n", "imu-i18n", "check-reasons-ja").CalibrexI18n;
let I18n = context.CalibrexI18n;
const onImuPage = (run) => { const kept = I18n; I18n = imuI18n; try { return run(); } finally { I18n = kept; } };
const inJapanese = (run) => { I18n.lang = "ja"; try { return run(); } finally { I18n.lang = "en"; } };
const squeeze = (text) => text.replace(/\s+/g, " ").trim();
const decode = (text) => text.replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&#10;/g, "\n").replace(/&amp;/g, "&");

// Names, formats and units that stay as they are.
const SAME = new Set(["Calibrex", "GitHub", "LiDAR 2", "cm", "deg", "m/s²", "NTU VIRAL · tnp_01", "NTU VIRAL tnp_01 ·", "CC BY-NC-SA 4.0",
  "base_link", "/cam0/image_raw", "/ouster/points=os_sensor /camera/image_raw=camera_optical", "/oxts/twist=wheel", "roll", "imu-lidar", "a ↔ b",
  "pass", "imu-lidar (a / b)"]);

// What stays English of a piece of HTML, by the rules of CalibrexI18n.watch(): an element whose HTML
// is a key is one text; else each text node and label is one.
function untranslated(html) {
  const left = [], stack = [{ tag: "", start: 0, skip: false }];
  const VOID = /^(img|input|br|meta|link|path|polyline|circle)$/;
  const shown = (text) => { const core = squeeze(decode(text)); return /[A-Za-z]{2}/.test(core) && !SAME.has(core) && I18n.trText(core) === core ? [core] : []; };
  let at = 0;
  for (const m of html.matchAll(/<!--[\s\S]*?-->|<(\/?)([a-z][\w-]*)((?:\s+[\w-]+(?:="[^"]*")?)*)\s*(\/?)>/gi)) {
    const top = stack.at(-1);
    if (!top.skip) left.push(...shown(html.slice(at, m.index)).map((text) => ({ text, at })));
    at = m.index + m[0].length;
    if (!m[2]) continue;
    if (m[1]) {
      assert.equal(m[2], top.tag, `closing tag at ${html.slice(m.index - 60, at)}`);
      stack.pop();
      if (Object.hasOwn(I18n.JA, squeeze(html.slice(top.start, m.index)))) while (left.length && left.at(-1).at >= top.start) left.pop();
      continue;
    }
    if (!top.skip) for (const label of m[3].matchAll(/\s(?:aria-label|placeholder|title)="([^"]*)"/g)) left.push(...shown(label[1]).map((text) => ({ text, at: m.index })));
    const skip = top.skip || /^(script|style|code|pre|textarea|iframe)$/.test(m[2]) || m[3].includes("data-verbatim");
    if (!m[4] && !VOID.test(m[2])) stack.push({ tag: m[2], start: at, skip });
  }
  assert.equal(stack.length, 1);
  return left.map((one) => one.text);
}

test("every text written in the page has a Japanese one", () => {
  const body = page.slice(page.indexOf("<header"), page.indexOf("</main>") + "</main>".length);
  assert.ok(Object.hasOwn(I18n.JA, page.match(/<title>(.*)<\/title>/)[1]));
  assert.deepEqual(inJapanese(() => untranslated(body)), []);
  const changed = body.replace("Choose files…", "Pick files").replace("A bare <code>.mcap</code> works too.", "A bare <code>.mcap</code> is fine.");
  const left = inJapanese(() => untranslated(changed));
  assert.equal(left.length, 6, left.join("\n"));  // the button, and the sentence in its pieces
});

test("so has every text of the IMU calibration page, and what a run writes there", () => {
  onImuPage(() => {
    const body = imuPage.slice(imuPage.indexOf("<header"), imuPage.indexOf("</main>") + "</main>".length);
    assert.ok(Object.hasOwn(I18n.JA, imuPage.match(/<title>(.*)<\/title>/)[1]));
    assert.deepEqual(inJapanese(() => untranslated(body)), []);
    for (const m of imuPage.matchAll(/(?:log\(|textContent = )"([^"]+\.|[^"]+…)"/g)) inJapanese(() => assert.notEqual(I18n.trText(m[1]), m[1], m[1]));
    for (const m of imuPage.matchAll(/<th>([^<$]+)<\/th>/g)) assert.ok(Object.hasOwn(I18n.JA, m[1]), m[1]);
    inJapanese(() => {
      assert.equal(I18n.trText("Error: PythonError: ValueError: IMU CSV line 3: expected 7 columns, got 6"), "エラー: IMU CSV の 3 行目は 6 列です(7 列必要です)");
      assert.equal(I18n.trText("yaw is reported as estimated but a known-bad 0.5 deg shift is not detected on held-out windows (delta chi-square 3.1)"),
        "yaw は推定できましたが、わざと 0.5 deg ずらしても、検証用に取り分けたデータで見分けられませんでした(カイ二乗の差 3.1)");
    });
  });
});

test("so have the running view, the results and the choices of pairs", () => {
  const live = new context.CalibrexDashboard.LiveRun();
  const views = [live.html()];
  for (const event of [{ event: "pair_started", label: "imu-lidar (a / b)" }, { event: "stage", text: "clock offset probe" },
    { event: "tick", done: 1, total: null, elapsed_s: 1 }, { event: "tick", done: 3, total: 9, elapsed_s: 2 },
    { event: "metric", step: 0, name: "deg", unit: "deg", value: 2 }, { event: "metric", step: 1, name: "deg", unit: "deg", value: 1 },
    { event: "pair_finished", label: "imu-lidar (a / b)", status: "pass" }]) { live.consume(event); views.push(live.html()); }
  const pair = { pair: "imu-lidar", sensors: ["a", "b"], status: "pass", axes: [{ name: "roll", status: "pass", candidate_error: 1, tolerance: 2, ratio: 0.5, unit: "m" }],
    unchecked_axes: [{ name: "roll", reason: "not constrained by the data (reported std 1 deg)" }] };
  const artifact = { pairs: [pair, { ...pair, status: "skipped", axes: [], unchecked_axes: [], reason: null }] };
  views.push(context.CalibrexDashboard.resultHTML(artifact, "check"), context.CalibrexDashboard.resultHTML(artifact, "estimate"));
  for (const view of views) assert.deepEqual(inJapanese(() => untranslated(view)), []);
  const { BROWSER_PAIRS, CAMERA_PAIRS, pairChoice } = context.CalibrexPairs;
  for (const code of ["missing_topic", "no_vehicle_frame", "frame_not_in_tree", "frames_not_connected", "degenerate_frames", "no_candidate_calibration", "method_not_wired", null]) {
    for (const mode of ["check", "estimate"]) for (const name of [...BROWSER_PAIRS, ...CAMERA_PAIRS]) {
      const { why } = pairChoice(name, code ? [{ pair: name, status: "skipped", reason_code: code }] : [], mode, false);
      if (why) inJapanese(() => assert.notEqual(I18n.trText(why), why, why));
    }
  }
});

test("no text is translated twice, and markup and placeholders are kept", () => {
  for (const name of DICTIONARIES) {
    const keys = [...read(`docs/app/${name}.js`).matchAll(/^ {2}("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'):/gm)].map((m) => m[1]);
    assert.ok(keys.length > 30, `${name}: ${keys.length}`);
    assert.deepEqual(keys.filter((key, i) => keys.indexOf(key) !== i), [], name);
  }
  const tags = (text) => (text.match(/<[a-z/][^>]*>/g) || []).sort();
  const holes = (text) => [...new Set([...text.matchAll(/\{(\w+)\}/g)].map((m) => m[1]))].sort();
  for (const [en, ja] of [I18n, imuI18n].flatMap((page) => Object.entries(page.JA))) assert.deepEqual(tags(ja), tags(en), en);
  for (const [en, ja] of [I18n, imuI18n].flatMap((page) => Object.entries(page.CHECK_JA))) {
    assert.deepEqual(holes(ja), holes(en).filter((name) => name !== "axes"), en);
    assert.equal(en.match(/\{\w+\}/g)?.length ?? 0, holes(en).length, `a placeholder twice: ${en}`);
  }
});

test("sentences come out with their values, and joined ones part by part", () => {
  inJapanese(() => {
    for (const [en, ja] of [
      ["2/5 finished; Worker 1: imu-lidar (a / b)", "5 個中 2 個完了 / ワーカー 1: imu-lidar (a / b)"],
      ["Worker 2: rotation estimation [12/40 msgs (30%), 3 s, eta 7 s]", "ワーカー 2: 向きを推定中 [12/40 件(30%)、経過 3 s、残り約 7 s]"],
      ["a run would skip it: it is computed from gnss-lidar, which would be skipped", "実行してもスキップされます: 計算のもとになる gnss-lidar がスキップされるためです"],
      ["Candidate calibration from the frame tree, not a measured result or a quality verdict. 2 omitted frame(s).", "フレームの木にある設定値です。測定結果でも、良し悪しの判定でもありません。省いたフレーム 2 個。"],
      ["read 1 tf_static message(s) from 1 topic(s); something new", "tf_static のメッセージ 1 件を 1 個のトピックから読みました; something new"],
      ["/camera/image_raw", "/camera/image_raw"],
    ]) assert.equal(I18n.trText(en), ja);
  });
});

test("the English is still what the page, its scripts and Python write", () => {
  const files = [];
  const walk = (dir, kind) => { for (const e of readdirSync(new URL(`../${dir}`, import.meta.url), { withFileTypes: true })) {
    if (e.isDirectory()) walk(`${dir}/${e.name}`, kind); else if (kind.test(e.name)) files.push(`${dir}/${e.name}`); } };
  walk("src/calibrex", /\.py$/); walk("docs/app", /\.(js|html)$/); walk("docs/app/samples", /^evidence_.*\.json$/);
  // Adjacent string literals joined, so that a sentence broken over lines reads as one.
  const written = files.filter((name) => !DICTIONARIES.some((d) => name.endsWith(`/${d}.js`)))
    .map((name) => decode(read(name)).replace(/["'`]\s*\+?\s*\n\s*f?["'`]/g, "").replace(/\\n|\s+/g, " ")).join("\n");
  // Put together from words in the scripts, written by Pyodide, or written with \\u escapes in the data.
  const COMPOSED = ["translation not closed: {pairs} do not estimate it", "turned by an undetermined rotation deg about its own axes",
    "PythonError: {rest}", "Candidate lever forward", "Candidate lever right", "comparison demo view", "Higher camera RMS {n} deg/s", "Lower camera RMS {n} deg/s",
    "Forward range / left distance · colour = reported relative speed", "{n} / {m} points in depth range · {k} outside depth range. White ring: selected match."];
  const stale = [];
  for (const text of [I18n, imuI18n].flatMap((page) => [...Object.keys(page.JA), ...Object.keys(page.CHECK_JA)])) {
    // Some sentences are put together from pieces, so compare them three words at a time.
    const runs = decode(text).split(/\{\w+\}/).flatMap((part) => {
      const words = part.trim().split(/\s+/).filter(Boolean);
      return words.length < 3 ? [words.join(" ")].filter((w) => w.length > 3) : words.slice(2).map((_, i) => words.slice(i, i + 3).join(" "));
    });
    const found = runs.filter((run) => written.includes(run)).length;
    if (found < 0.7 * runs.length && !COMPOSED.includes(text)) stale.push(`${found} of ${runs.length}: ${text}`);
  }
  assert.deepEqual(stale, []);
});
