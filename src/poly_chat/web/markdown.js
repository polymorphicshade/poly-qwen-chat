"use strict";

/* A small Markdown renderer for model replies. It builds DOM nodes and never parses HTML, so whatever
   the model writes can't inject markup. Unfinished Markdown (a reply still being written) is fine. */

const Markdown = (() => {
  const FENCE = /^(\s*)(`{3,}|~{3,})\s*([\w+#.-]*)[^`]*$/;
  const HEADING = /^ {0,3}(#{1,6})\s+(.*?)\s*#*$/;
  const RULE = /^ {0,3}([-*_])(\s*\1){2,}\s*$/;
  const ITEM = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
  const QUOTE = /^ {0,3}> ?(.*)$/;
  const TABLE_RULE = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;

  const MATH = /^\s*(\$\$|\\\[)/;

  function el(tag, ...children) {
    const node = document.createElement(tag);
    node.append(...children);
    return node;
  }

  // ---------------------------------------------------------------- inside a line

  const INLINE = [
    [/`{2}(.+?)`{2}(?!`)|`([^`\n]+)`/, (m) => el("code", (m[1] ?? m[2]).replace(/^ (.+) $/, "$1"))],
    [/\$\$([^$]+)\$\$|\\\[([^]+?)\\\]/, (m) => math(m[1] ?? m[2], true)],
    [/\\\(([^]+?)\\\)/, (m) => math(m[1], false)],
    // Not prices: nothing like "$5 and $10" or "$HOME/$USER".
    [/(?<![\w$\\])\$(?=[^\s$])((?:\\.|[^\\$`\n])+)(?<!\s)\$(?![\w$])/, (m) => math(m[1], false)],
    [/!?\[((?:[^[\]]|\[[^\]]*\])*)\]\(\s*<?((?:[^\s()<>]|\([^\s()]*\))+)>?(?:\s+["'][^)]*["'])?\s*\)/, (m) => link(m[2], inline(m[1] || m[2]), m[0])],
    [/\*\*\*(?=\S)(.+?)(?<=\S)\*\*\*/, (m) => el("strong", el("em", ...inline(m[1])))],
    [/\*\*(?=\S)(.+?)(?<=\S)\*\*/, (m) => el("strong", ...inline(m[1]))],
    [/(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)/, (m) => el("strong", ...inline(m[1]))],
    [/\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?!\*)/, (m) => el("em", ...inline(m[1]))],
    [/(?<!\w)_(?=[^\s_])(.+?)(?<=[^\s_])_(?!\w)/, (m) => el("em", ...inline(m[1]))],
    [/~~(?=\S)(.+?)(?<=\S)~~/, (m) => el("del", ...inline(m[1]))],
    [/https?:\/\/[^\s<>"'`]*[^\s<>"'`.,;:!?)\]}*_]/, (m) => link(m[0], [m[0]], m[0])],
    [/\\([\\`*_{}[\]()#+\-.!|~>$])/, (m) => document.createTextNode(m[1])],
    [/<br\s*\/?>/i, () => el("br")],
  ];

  function link(url, children, source) {
    if (!/^(https?:|mailto:)/i.test(url)) return document.createTextNode(source);
    const a = el("a", ...children);
    a.href = url;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    return a;
  }

  function inline(text) {
    const out = [];
    while (text) {
      let first = null, make = null;
      for (const [pattern, build] of INLINE) {
        const m = pattern.exec(text);
        if (m && (!first || m.index < first.index)) { first = m; make = build; }
      }
      if (!first) { out.push(text); break; }
      if (first.index) out.push(text.slice(0, first.index));
      out.push(make(first));
      text = text.slice(first.index + first[0].length);
    }
    return out;
  }

  function lines(text) {  // a single line break stays a line break, as chat models expect
    return inline(text).flatMap((part) => typeof part !== "string" ? [part]
      : part.split("\n").flatMap((line, i) => i ? [el("br"), line] : [line]));
  }

  // A reply is rendered again and again while it is written, so formulas and code that are done are kept.
  const cache = new Map();
  function cached(key, make) {
    if (!cache.has(key)) {
      if (cache.size > 500) cache.clear();
      cache.set(key, make());
    }
    return cache.get(key);
  }

  function math(source, display) {
    return cached(`${display ? "$$" : "$"}${source}`, () => {
      const node = el("span");
      if (display) node.className = "formula";
      katex.render(source.trim(), node, { displayMode: display, throwOnError: false, strict: false });
      return node;
    }).cloneNode(true);
  }

  // ---------------------------------------------------------------- blocks

  /** Colors code. highlight.js escapes the code, so its HTML has only its own <span>s. */
  function highlight(code, language, done) {
    const node = el("code", code);
    if (!hljs.getLanguage(language) || code.length > 100000) return node;
    const color = () => hljs.highlight(code, { language, ignoreIllegals: true }).value;
    node.innerHTML = done ? cached(`${language}\n${code}`, color) : color();
    return node;
  }

  function codeBlock(code, language, done) {
    const pre = el("pre", highlight(code, language, done));
    const copy = el("button", "Copy");
    copy.type = "button";
    copy.className = "link copy-code";
    const box = el("div", el("div", el("span", language || "text"), copy), pre);
    box.className = "code";
    return box;
  }

  function cells(row) {
    return row.trim().replace(/^\||(?<!\\)\|$/g, "").split(/(?<!\\)\|/).map((c) => c.trim().replace(/\\\|/g, "|"));
  }

  function table(rows) {
    const align = cells(rows[1]).map((c) => c.endsWith(":") ? (c.startsWith(":") ? "center" : "right") : "");
    const line = (row, tag) => el("tr", ...cells(row).slice(0, align.length).map((c, i) => {
      const cell = el(tag, ...inline(c));
      if (align[i]) cell.style.textAlign = align[i];
      return cell;
    }));
    const box = el("div", el("table", el("thead", line(rows[0], "th")), el("tbody", ...rows.slice(2).map((r) => line(r, "td")))));
    box.className = "table";
    return box;
  }

  const indent = (line) => line.match(/^\s*/)[0].replace(/\t/g, "    ").length;

  function list(source, start) {
    const base = indent(source[start]), ordered = /^\s*\d/.test(source[start]);
    const node = el(ordered ? "ol" : "ul");
    if (ordered) node.start = parseInt(source[start], 10);
    let i = start;
    while (i < source.length) {
      const m = ITEM.exec(source[i]);
      if (!m || Math.abs(indent(source[i]) - base) > 1 || /^\d/.test(m[2]) !== ordered || RULE.test(source[i])) break;
      const content = source[i].length - m[3].length, body = [m[3]];
      let blank = false;
      for (i++; i < source.length; i++) {
        if (!source[i].trim()) { blank = true; body.push(""); continue; }
        if (indent(source[i]) < base + 2 && (blank || ITEM.test(source[i]) || startsBlock(source[i]))) break;
        body.push(source[i].slice(Math.min(content, indent(source[i]))));
        blank = false;
      }
      const item = el("li", ...blocks(body));
      // A lone paragraph would only add space.
      if (item.firstElementChild?.tagName === "P") item.firstElementChild.replaceWith(...item.firstElementChild.childNodes);
      const task = item.firstChild?.nodeType === Node.TEXT_NODE && /^\[([ xX])\]\s/.exec(item.firstChild.data);
      if (task) {
        item.firstChild.data = `${task[1] === " " ? "☐" : "☑"} ${item.firstChild.data.slice(task[0].length)}`;
        item.className = "task";
      }
      node.append(item);
    }
    return [node, i];
  }

  function startsBlock(line) {
    return FENCE.test(line) || HEADING.test(line) || QUOTE.test(line) || RULE.test(line) || MATH.test(line);
  }

  /** The formula that starts on this line and has its own lines: [node, next line]. null: there is none. */
  function formula(source, start) {
    const opening = MATH.exec(source[start]), closing = opening[1] === "$$" ? "$$" : "\\]";
    let text = source[start].slice(opening[0].length);
    for (let i = start + 1; ; i++) {
      const end = text.indexOf(closing);
      if (end >= 0) return /^\s*[.,;:]?\s*$/.test(text.slice(end + 2)) && text.slice(0, end).trim() ? [math(text.slice(0, end), true), i] : null;
      // Not finished yet: as it is, because its _ and * are not Markdown.
      if (i >= source.length || !source[i].trim()) return [el("p", source.slice(start, i).join("\n")), i];
      text += `\n${source[i]}`;
    }
  }

  function blocks(source) {
    const out = [];
    for (let i = 0; i < source.length;) {
      const line = source[i];
      let m;
      if (!line.trim()) { i++; continue; }
      if ((m = FENCE.exec(line))) {
        const [, space, fence, language] = m, body = [];
        const end = new RegExp(`^\\s*${fence[0] === "`" ? "`" : "~"}{${fence.length},}\\s*$`);
        for (i++; i < source.length && !end.test(source[i]); i++) body.push(source[i].slice(Math.min(space.length, indent(source[i]))));
        out.push(codeBlock(body.join("\n"), language, i < source.length));
        i++;
      } else if ((m = HEADING.exec(line))) {
        out.push(el(`h${m[1].length}`, ...inline(m[2])));
        i++;
      } else if (RULE.test(line)) {
        out.push(el("hr"));
        i++;
      } else if (MATH.test(line) && (m = formula(source, i))) {
        out.push(m[0]);
        i = m[1];
      } else if (QUOTE.test(line)) {
        const body = [];
        while (i < source.length && QUOTE.test(source[i])) body.push(QUOTE.exec(source[i++])[1]);
        out.push(el("blockquote", ...blocks(body)));
      } else if (ITEM.test(line)) {
        const [node, next] = list(source, i);
        out.push(node);
        i = next;
      } else if (line.includes("|") && i + 1 < source.length && source[i + 1].includes("-") && TABLE_RULE.test(source[i + 1])
                 && cells(source[i + 1]).length === cells(line).length) {
        const rows = [];
        while (i < source.length && source[i].trim() && source[i].includes("|")) rows.push(source[i++]);
        out.push(table(rows));
      } else {
        const body = [line.trim()];
        for (i++; i < source.length && source[i].trim() && !startsBlock(source[i]) && !ITEM.test(source[i]); i++) body.push(source[i].trim());
        out.push(el("p", ...lines(body.join("\n"))));
      }
    }
    return out;
  }

  return { render: (text) => blocks(text.replace(/\r\n?/g, "\n").split("\n")) };
})();
