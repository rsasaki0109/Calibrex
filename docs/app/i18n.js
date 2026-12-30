// The languages of the browser apps. The pages are written in English and the English text itself is
// the key to its Japanese (sim-i18n.js, check-i18n.js, imu-i18n.js, check-sentences-ja.js,
// check-reasons-ja.js), so a text nobody has translated is shown as it was written. The HTML reports
// work the same way: src/calibrex/visualization/japanese.py.
(function () {
  "use strict";
  const JA = {}, CHECK_JA = {}, RULES = [];
  const KEY = "calibrex-sim-lang", LANGS = ["en", "ja"];
  // The language: ?lang= of the link, else the reader's last choice, else the browser's own.
  function firstLanguage() {
    if (typeof location === "undefined") return "en";
    const asked = new URLSearchParams(location.search).get("lang");
    if (LANGS.includes(asked)) return asked;
    let kept = null;
    try { kept = localStorage.getItem(KEY); } catch { /* storage is off */ }
    if (LANGS.includes(kept)) return kept;
    return /^ja\b/i.test(navigator.language || "") ? "ja" : "en";
  }

  const plain = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const squeeze = (text) => text.replace(/\s+/g, " ").trim();
  const NUMBER = "([-−+]?[\\d.,]+(?:e[-+]?\\d+)?|—)";
  function rule(en, ja) {
    const names = [...en.matchAll(/\{(\w+)\}/g)].map((m) => m[1]);
    const parts = en.split(/\{\w+\}/).map(plain);
    const source = parts.reduce((all, part, i) => all + (/^[nmk]$/.test(names[i - 1]) ? NUMBER : "([\\s\\S]+?)") + part);
    return { names, ja, pattern: new RegExp("^" + source + "$") };
  }

  // What several sentences or notes in one text are joined with.
  const JOINTS = ["; ", " · ", /(?<=[.!?]) (?=[A-Z0-9])/];
  const known = new Map();
  function translate(text) {
    if (Object.hasOwn(JA, text)) return JA[text];
    for (const { names, ja, pattern } of RULES) {
      const match = pattern.exec(text);
      if (!match) continue;
      const values = Object.fromEntries(names.map((name, i) => [name, name === "rest" ? translate(match[i + 1]) : match[i + 1]]));
      return ja.replace(/\{(\w+)\}/g, (_, name) => values[name]);
    }
    for (const joint of JOINTS) {
      const parts = text.split(joint);
      if (parts.length < 2) continue;
      const translated = parts.map(translate);
      if (translated.some((part, i) => part !== parts[i])) return typeof joint === "string" ? translated.join(joint)
        : translated.reduce((all, part) => all + (all.endsWith("。") ? "" : " ") + part);
    }
    return text;
  }

  const originals = new WeakMap();  // element -> its English, as written in the page
  // What watch() has replaced: node -> {kind: {en, ja}}. Untouched since only while it still reads `ja`.
  const replaced = new WeakMap();
  const SKIP = "script, style, code, pre, textarea, iframe, [data-i18n], [data-verbatim]";
  const ATTRIBUTES = ["aria-label", "placeholder", "title"];
  let observer = null;

  function put(node, kind, read, write, find) {
    const now = read(), kept = replaced.get(node)?.[kind];
    if (kept && now === kept.ja) {
      if (I18n.lang === "en") { write(kept.en); delete replaced.get(node)[kind]; }
      return true;
    }
    if (I18n.lang === "en" || !now) return false;
    const ja = find(now);
    if (ja === null || ja === now) return false;
    write(ja);
    replaced.set(node, { ...replaced.get(node), [kind]: { en: now, ja: read() } });
    return true;
  }
  function visit(node) {
    if (node.nodeType === 3) {
      if (!node.parentElement || node.parentElement.closest(SKIP)) return;
      put(node, "text", () => node.data, (text) => { node.data = text; }, (text) => {
        const core = squeeze(text);
        return core ? text.match(/^\s*/)[0] + I18n.trText(core) + text.match(/\s*$/)[0] : null;
      });
    } else if (node.nodeType === 1) {
      if (node.closest(SKIP)) return;
      for (const name of ATTRIBUTES) if (node.hasAttribute(name)) label(node, name);
      // Markup inside a sentence: the element's whole HTML is one text.
      const whole = node.childElementCount && put(node, "html", () => node.innerHTML, (html) => { node.innerHTML = html; },
        (html) => { const key = squeeze(html); return Object.hasOwn(JA, key) ? JA[key] : null; });
      if (!whole || I18n.lang === "en") for (const child of [...node.childNodes]) visit(child);
    }
  }
  const label = (node, name) => put(node, name, () => node.getAttribute(name), (text) => node.setAttribute(name, text), (text) => I18n.trText(squeeze(text)));

  const I18n = {
    JA, CHECK_JA,
    lang: firstLanguage(),
    add(texts) { Object.assign(JA, texts); known.clear(); },
    addSentences(sentences) {
      Object.assign(CHECK_JA, sentences);
      for (const [en, ja] of Object.entries(sentences)) RULES.push(rule(en, ja));
      known.clear();
    },
    tr(text, values = {}) {
      const found = I18n.lang === "ja" && Object.hasOwn(JA, text) ? JA[text] : text;
      return found.replace(/\{(\w+)\}/g, (whole, name) => (name in values ? values[name] : whole));
    },
    trText(text) {
      if (I18n.lang !== "ja") return text;
      if (!known.has(text)) {
        if (known.size > 2000) known.clear();  // counts and times of the progress lines
        known.set(text, translate(text));
      }
      return known.get(text);
    },
    // The reader's choice: kept on this device, and in the address so that a copied link has it.
    choose(lang) {
      if (!LANGS.includes(lang)) return;
      I18n.lang = lang;
      try { localStorage.setItem(KEY, lang); } catch { /* storage is off */ }
      const url = new URL(location.href);
      url.searchParams.set("lang", lang);
      history.replaceState(null, "", url);
    },
    // The texts written in the page itself: contents of [data-i18n], labels of [data-i18n-aria].
    page(root = document) {
      document.documentElement.lang = I18n.lang;
      const original = (el, kind, read) => {
        const kept = originals.get(el) || {};
        if (!(kind in kept)) { kept[kind] = squeeze(read()); originals.set(el, kept); }
        return I18n.tr(kept[kind]);
      };
      document.title = original(document.documentElement, "title", () => document.title);
      for (const el of root.querySelectorAll("[data-i18n]")) el.innerHTML = original(el, "html", () => el.innerHTML);
      for (const el of root.querySelectorAll("[data-i18n-aria]")) el.setAttribute("aria-label", original(el, "aria", () => el.getAttribute("aria-label")));
    },
    // The texts scripts write into `root`, now and later, without the scripts knowing: they go on
    // writing English. A text is a text node, a label, or an element whose HTML is a key. Not for
    // elements whose text a script reads back. Call it again after a change of language.
    watch(root) {
      observer?.disconnect();
      visit(root);
      if (I18n.lang === "en") return;
      observer = new MutationObserver((changes) => {
        for (const change of changes) {
          if (change.type === "attributes") { if (!change.target.closest(SKIP)) label(change.target, change.attributeName); }
          else if (change.type === "characterData") visit(change.target);
          else if (change.addedNodes.length && change.target.isConnected) visit(change.target);
        }
      });
      observer.observe(root, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ATTRIBUTES });
    },
  };
  window.CalibrexI18n = I18n;
})();
