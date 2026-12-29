// The simulator's Japanese (docs/app/sim-i18n.js) keeps up with the English of the page, of the 3D
// view and of calibrex check.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const read = (path) => readFileSync(new URL(`../${path}`, import.meta.url), "utf8");
const page = read("docs/app/simulate.html"), scene = read("docs/app/sim-scene.js");
const context = { window: {} };
vm.runInNewContext(read("docs/app/sim-i18n.js"), context);
const I18n = context.window.CalibrexI18n;
const holes = (text) => [...new Set([...text.matchAll(/\{(\w+)\}/g)].map((m) => m[1]))].sort();
const inJapanese = (run) => { I18n.lang = "ja"; try { return run(); } finally { I18n.lang = "en"; } };

function shownTexts() {
  const texts = new Set([page.match(/<title>(.*)<\/title>/)[1]]);
  const squeeze = (text) => text.replace(/\s+/g, " ").trim();
  for (const source of [page, scene]) {
    for (const m of source.matchAll(/<(\w+)(?:\s[^>]*)?\sdata-i18n(?=[\s>])[^>]*>([\s\S]*?)<\/\1>/g)) texts.add(squeeze(m[2]));
    for (const m of source.matchAll(/data-i18n-aria aria-label="([^"]+)"/g)) texts.add(m[1]);
    for (const m of source.matchAll(/\btr\((?:"((?:[^"\\]|\\.)*)"|'((?:[^'\\]|\\.)*)')/g)) texts.add(m[1] ?? m[2]);
  }
  for (const m of page.matchAll(/"(first [^"]+\{error\})"/g)) texts.add(m[1]);
  const data = {};
  vm.runInNewContext(page.match(/const (PAIRS = \{[\s\S]*?\n\};)/)[1] + page.match(/const (TRUTH_WORDS = .*)/)[1], data);
  for (const pair of Object.values(data.PAIRS)) {
    for (const [name, value] of Object.entries(pair)) if (typeof value === "string") texts.add(value); else assert.ok(["fields", "defaults", "duration", "presets", "noise"].includes(name), name);
    for (const preset of Object.keys(pair.presets)) texts.add(preset);
  }
  for (const word of Object.values(data.TRUTH_WORDS)) texts.add(word);
  return texts;
}

test("every text of the page and the 3D view has a Japanese one, and none is left over", () => {
  const shown = [...shownTexts()].sort();
  assert.ok(shown.length > 200);
  assert.deepEqual(shown, Object.keys(I18n.JA).sort());
});

test("a translation has the placeholders and the markup of its English", () => {
  const tags = (text) => (text.match(/<[^>]+>/g) || []).sort();
  for (const [en, ja] of Object.entries(I18n.JA)) {
    assert.deepEqual(holes(ja), holes(en), en); assert.deepEqual(tags(ja), tags(en), en);
  }
  for (const [en, ja] of Object.entries(I18n.CHECK_JA)) {
    assert.deepEqual(holes(ja), holes(en).filter((name) => name !== "axes"), en);
  }
});

test("English is the text itself, and an unknown text stays as it is", () => {
  assert.equal(I18n.tr("{n} runs", { n: 7 }), "7 runs");
  assert.equal(I18n.trText("the estimator produced no rotation"), "the estimator produced no rotation");
  inJapanese(() => {
    assert.equal(I18n.tr("{n} runs", { n: 7 }), "7 回");
    assert.equal(I18n.tr("{axis} measured", { axis: "$&" }), "$& の測った差");
    assert.equal(I18n.trText("a reason nobody has translated"), "a reason nobody has translated");
  });
});

test("what check writes is translated with its numbers", () => {
  inJapanese(() => {
    assert.equal(I18n.trText("not constrained by the data (reported std 0.7493 deg)"), "この記録では値を十分に絞り込めません(推定値の標準偏差 0.7493 deg)");
    assert.equal(I18n.trText("the estimator did not produce an estimate: 3 radar windows of 10 s with ego velocities; at least 5 are needed"),
      "推定値を求められませんでした。レーダーの速度が得られた 10 秒の区間が 3 個しかありません(少なくとも 5 個必要です)");
    const note = I18n.trText("The target's stamps look 49 ms early, and the axes trust them: with that corrected, the x error reads -0.10 cm instead of -0.72. Check the clocks before changing the mounting");
    assert.match(note, /^2台目の時刻は 49 ms 早い.*x の差は -0\.72 ではなく -0\.10 cm になります/);
    assert.equal(I18n.trText("no axis was constrained by the data: roll (…); pitch (…)"), "この記録では、どの軸も判定できませんでした。");
  });
});

test("the sentences are still the ones Python and the worker write", () => {
  // Adjacent string literals joined, so that a sentence broken over lines reads as one.
  const sources = [read("docs/app/check-worker.js"), page];
  const walk = (dir) => { for (const e of readdirSync(new URL(`../${dir}`, import.meta.url), { withFileTypes: true })) {
    if (e.isDirectory()) walk(`${dir}/${e.name}`); else if (e.name.endsWith(".py")) sources.push(read(`${dir}/${e.name}`)); } };
  walk("src/calibrex");
  const written = sources.map((text) => text.replace(/["']\s*\n\s*f?["']/g, "")).join("\n");
  for (const en of Object.keys(I18n.CHECK_JA)) {
    // Python puts some sentences together from pieces, so compare them three words at a time.
    const runs = en.split(/\{\w+\}/).flatMap((part) => {
      const words = part.trim().split(/\s+/).filter(Boolean);
      return words.length < 3 ? [words.join(" ")].filter((w) => w.length > 3) : words.slice(2).map((_, i) => words.slice(i, i + 3).join(" "));
    });
    const found = runs.filter((run) => written.includes(run)).length;
    assert.ok(runs.length && found >= 0.7 * runs.length, `${found} of ${runs.length}: ${en}`);
  }
});
