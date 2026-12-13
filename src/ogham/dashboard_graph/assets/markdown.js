// A small Markdown renderer for memory text. It builds DOM nodes and never
// parses HTML, so whatever a memory contains is shown as text, not run.
// Covers headings, paragraphs, lists, tables, quotes, rules, code, bold,
// italic and links; anything else stays as written.
window.renderMarkdown = (function () {
  "use strict";

  const INLINE =
    /(`[^`\n]+`)|(\*\*[^*\n]+\*\*)|(\*[^*\s][^*\n]*\*)|(\[[^\]\n]+\]\(https?:\/\/[^)\s]+\))|(https?:\/\/[^\s<>)\]]+)/g;
  const FENCE = /^\s*(```|~~~)/;
  const HEADING = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/;
  const RULE = /^\s{0,3}([-*_])(\s*\1){2,}\s*$/;
  const ITEM = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;
  const QUOTE = /^\s{0,3}>\s?/;
  const TABLE_RULE = /^\s*\|?\s*:?-{1,}:?\s*(\|\s*:?-{1,}:?\s*)*\|?\s*$/;

  const el = (tag, ...children) => {
    const node = document.createElement(tag);
    node.append(...children);
    return node;
  };

  function link(href, text) {
    const a = el("a", text);
    a.href = href;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    return a;
  }

  function inline(text) {
    const out = [];
    let last = 0;
    for (const match of text.matchAll(INLINE)) {
      if (match.index > last) out.push(text.slice(last, match.index));
      const token = match[0];
      if (match[1]) out.push(el("code", token.slice(1, -1)));
      else if (match[2]) out.push(el("strong", ...inline(token.slice(2, -2))));
      else if (match[3]) out.push(el("em", ...inline(token.slice(1, -1))));
      else if (match[4]) {
        const split = token.lastIndexOf("](");
        out.push(link(token.slice(split + 2, -1), token.slice(1, split)));
      } else {
        // Punctuation that ends the sentence is not part of the address.
        const url = token.replace(/[.,;:!?]+$/, "");
        out.push(link(url, url), token.slice(url.length));
      }
      last = match.index + token.length;
    }
    if (last < text.length) out.push(text.slice(last));
    return out;
  }

  const cells = (line) =>
    line
      .trim()
      .replace(/^\||\|$/g, "")
      .split("|")
      .map((cell) => cell.trim());

  const startsBlock = (line, next) =>
    FENCE.test(line) ||
    HEADING.test(line) ||
    RULE.test(line) ||
    ITEM.test(line) ||
    QUOTE.test(line) ||
    (line.includes("|") && next !== undefined && TABLE_RULE.test(next));

  function list(lines, start, out) {
    // Items nest by indentation; a stack holds the open lists.
    const stack = [];
    let i = start;
    let item = null;
    for (; i < lines.length; i++) {
      const match = ITEM.exec(lines[i]);
      if (!match) {
        // An indented line continues the item above it.
        if (item && /^\s+\S/.test(lines[i]) && !FENCE.test(lines[i])) {
          item.append("\n", ...inline(lines[i].trim()));
          continue;
        }
        break;
      }
      const indent = match[1].length;
      while (stack.length > 1 && indent < stack[stack.length - 1].indent) stack.pop();
      const tag = /\d/.test(match[2]) ? "ol" : "ul";
      let top = stack[stack.length - 1];
      if (top && indent <= top.indent && top.tag !== tag) {
        // Bullets followed by numbers (or the reverse) start a new list.
        stack.pop();
        const node = el(tag);
        top.parent.append(node);
        top = { indent: top.indent, tag, node, parent: top.parent };
        stack.push(top);
      } else if (!top || indent > top.indent) {
        const parent = item && top ? item : out;
        const node = el(tag);
        parent.append(node);
        top = { indent, tag, node, parent };
        stack.push(top);
      }
      item = el("li", ...inline(match[3]));
      top.node.append(item);
    }
    return i;
  }

  function blocks(lines, out) {
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) {
        i++;
      } else if (FENCE.test(line)) {
        const fence = FENCE.exec(line)[1];
        const code = [];
        for (i++; i < lines.length && !lines[i].trim().startsWith(fence); i++) code.push(lines[i]);
        i++;
        out.append(el("pre", el("code", code.join("\n"))));
      } else if (HEADING.test(line)) {
        const match = HEADING.exec(line);
        out.append(el("h" + Math.min(match[1].length + 2, 6), ...inline(match[2])));
        i++;
      } else if (RULE.test(line)) {
        out.append(el("hr"));
        i++;
      } else if (QUOTE.test(line)) {
        const quoted = [];
        for (; i < lines.length && QUOTE.test(lines[i]); i++) quoted.push(lines[i].replace(QUOTE, ""));
        const quote = el("blockquote");
        blocks(quoted, quote);
        out.append(quote);
      } else if (ITEM.test(line)) {
        i = list(lines, i, out);
      } else if (line.includes("|") && TABLE_RULE.test(lines[i + 1] || "")) {
        const head = el("tr", ...cells(line).map((cell) => el("th", ...inline(cell))));
        const body = el("tbody");
        for (i += 2; i < lines.length && lines[i].includes("|") && lines[i].trim(); i++) {
          body.append(el("tr", ...cells(lines[i]).map((cell) => el("td", ...inline(cell)))));
        }
        const wrap = el("div", el("table", el("thead", head), body));
        wrap.className = "table";
        out.append(wrap);
      } else {
        const text = [line.trim()];
        for (i++; i < lines.length && lines[i].trim() && !startsBlock(lines[i], lines[i + 1]); i++) {
          text.push(lines[i].trim());
        }
        out.append(el("p", ...inline(text.join("\n"))));
      }
    }
  }

  return function renderMarkdown(text) {
    const out = document.createDocumentFragment();
    blocks(String(text || "").replace(/\r\n?/g, "\n").split("\n"), out);
    return out;
  };
})();
