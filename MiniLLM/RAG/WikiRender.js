#!/usr/bin/env node
/*
 * Wikipedia article markup (from the MediaWiki parse API) to plain text that keeps tables and infoboxes.
 *
 * The plain-text extracts API drops every table, so facts that live only in tables or infoboxes (the order in
 * which astronauts walked on the Moon, a country's area) never reached the passages. This renders:
 *
 *   headings     "== Heading ==" lines, the format Chunker.split_sections cuts at
 *   paragraphs   blank-line separated text; list items become "- item" lines
 *   infoboxes    "Label: value" lines, gathered into a "Key facts" section right after the lead
 *   tables       one line per row with every cell labelled by its column header
 *                ("No.: 2 (second); Name: Buzz Aldrin; Mission: Apollo 11"); rowspans and colspans are
 *                expanded, so each row stands on its own when the chunker cuts the table into passages.
 *                Order columns (No., #, Rank, ...) get the ordinal word, so "the fourth person to walk on
 *                the Moon" can match the row numbered 4 by keyword, embedding and reranker alike
 *
 * Footnote markers, hidden sort keys, navigation boxes, maintenance notices, images and styles are dropped.
 * The tokenizer reproduces Python's html.parser (3.15), which the first renderer used, so pages cached by it
 * render to the same text. No dependencies; Node.js 18 or newer.
 *
 * Usage: node WikiRender.js < article.html > article.txt   (WikiSource.render_page runs it this way)
 */
"use strict";

const KEY_FACTS_HEADING = "Key facts";
const VOID_TAGS = new Set(["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"]);
const SKIPPED_TAGS = new Set(["style", "script", "noscript", "figure", "audio", "video", "map"]);
// Matched against single class names. "noprint" covers [citation needed], [update] and similar inline notes.
const SKIPPED_CLASSES = new Set([
  "reference", "noprint", "mw-editsection", "navbox", "navbox-styles", "reflist", "references", "mw-references-wrap",
  "refbegin", "hatnote", "shortdescription", "metadata", "ambox", "mbox-small", "sistersitebox", "side-box",
  "portalbox", "sidebar", "vertical-navbox", "toc", "mw-empty-elt", "mw-cite-backlink", "thumb", "sortkey", "gallery",
  "catlinks", "printfooter", "mw-jump-link", "infobox-image",
]);
// Block elements end the current paragraph; the text around them becomes separate blocks.
const BLOCK_TAGS = new Set(["p", "div", "blockquote", "pre", "center", "dl", "dt", "dd", "section", "hr", "caption"]);
const HEADING_TAGS = new Map([["h1", 1], ["h2", 2], ["h3", 3], ["h4", 4], ["h5", 5], ["h6", 6]]);
const INVISIBLE_CHARACTERS = /[​‌‍⁠﻿­]/g;
const MAX_SPAN = 100; // a malformed rowspan/colspan must not explode the grid
const ORDER_COLUMN_LABELS = new Set(["no", "no.", "nos.", "#", "number", "order", "rank", "pos", "pos.", "position"]);
const ORDINAL_WORDS = (
  "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth " +
  "fifteenth sixteenth seventeenth eighteenth nineteenth twentieth"
).split(" ");
const MAX_ORDINAL = 200; // beyond this a "No." column is a catalogue number, not an order

// Whitespace as Python's str.isspace defines it: JavaScript's \s also matches U+FEFF and misses U+001C-U+001F
// and U+0085, which would change the text of some cached pages.
const SPACE = "\\t\\n\\v\\f\\r\\x1c-\\x1f \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
const SPACE_RUN = new RegExp(`[${SPACE}]+`, "g");
const EDGE_SPACE = new RegExp(`^[${SPACE}]+|[${SPACE}]+$`, "g");
const DISPLAYSTYLE = new RegExp(`^\\{\\\\displaystyle[${SPACE}]*([\\s\\S]*)\\}$`);

function strip(text) {
  return text.replace(EDGE_SPACE, "");
}

function splitWords(text) {
  return text.split(SPACE_RUN).filter(Boolean);
}

function isDigits(text) {
  return /^[0-9]+$/.test(text);
}

/** Collapse whitespace and tidy the gaps left where footnote markers and hidden spans were removed. */
function cleanInline(text) {
  const collapsed = strip(text.replace(INVISIBLE_CHARACTERS, "").replaceAll("\xa0", " ").replace(/[ \t\r\f\v]+/g, " "));
  return collapsed.replace(/ ([,.;:!?)\]])/g, "$1").replace(/([([]) /g, "$1");
}

/** "{\displaystyle c=299792458}" -> "c=299792458". */
function mathAltText(alt) {
  const stripped = strip(alt);
  const match = DISPLAYSTYLE.exec(stripped);
  return strip(match ? match[1] : stripped);
}

/** 4 -> "fourth", 21 -> "21st", 112 -> "112th". */
function ordinal(number) {
  if (number >= 1 && number <= ORDINAL_WORDS.length) return ORDINAL_WORDS[number - 1];
  const lastTwoDigits = number % 100;
  const suffix = lastTwoDigits >= 10 && lastTwoDigits <= 20 ? "th" : { 1: "st", 2: "nd", 3: "rd" }[number % 10] ?? "th";
  return `${number}${suffix}`;
}

/** "4" in an order column ("No.", "Rank", ...) -> "4 (fourth)"; any other value is returned unchanged. */
function withOrdinal(label, value) {
  const number = strip(value).replace(/\.+$/, "");
  if (ORDER_COLUMN_LABELS.has(strip(label).toLowerCase()) && isDigits(number)) {
    const position = Number(number);
    if (position >= 1 && position <= MAX_ORDINAL) return `${number} (${ordinal(position)})`;
  }
  return value;
}

function parseSpan(value) {
  const digits = /^[0-9]+/.exec(strip(value ?? ""));
  return digits ? Math.min(Math.max(Number(digits[0]), 1), MAX_SPAN) : 1;
}

class Cell {
  constructor(header, rowspan, colspan, hidden) {
    this.header = header;
    this.rowspan = rowspan;
    this.colspan = colspan;
    this.hidden = hidden;
    this.parts = [];
  }

  joined(separator) {
    if (this.hidden) return "";
    const unique = [];
    for (const rawLine of this.parts.join("").split("\n")) {
      const line = cleanInline(rawLine);
      if (line && (unique.length === 0 || unique[unique.length - 1] !== line)) unique.push(line);
    }
    return unique.join(separator);
  }

  get text() {
    return this.joined("; ");
  }

  /** Headers wrap with <br> ("Age at<br>first step"); that is one label, not a list. */
  get headerText() {
    return this.joined(" ");
  }
}

class Table {
  constructor(infobox) {
    this.infobox = infobox;
    this.captionParts = [];
    this.inCaption = false;
    this.rows = [];
    this.cell = null;
  }

  startRow() {
    this.cell = null;
    this.rows.push([]);
  }

  startCell(cell) {
    if (this.rows.length === 0) this.startRow();
    this.rows[this.rows.length - 1].push(cell);
    this.cell = cell;
  }

  get caption() {
    return cleanInline(this.captionParts.join(""));
  }

  /** Rows as column-aligned cell lists; a cell spanning n rows or columns appears in each of them. */
  grid() {
    const grid = [];
    const carried = new Map(); // column -> [cell, rows still to cover]
    const takeCarried = (columns, column) => {
      const [cell, remaining] = carried.get(column);
      carried.delete(column);
      columns.push(cell);
      if (remaining > 1) carried.set(column, [cell, remaining - 1]);
    };
    for (const row of this.rows) {
      const columns = [];
      let nextCell = 0;
      while (true) {
        if (carried.has(columns.length)) {
          takeCarried(columns, columns.length);
          continue;
        }
        if (nextCell >= row.length) break;
        const cell = row[nextCell++];
        for (let copy = 0; copy < cell.colspan; copy++) {
          if (cell.rowspan > 1) carried.set(columns.length, [cell, cell.rowspan - 1]);
          columns.push(cell);
        }
      }
      // Carried cells to the right of this row's last cell.
      for (const column of [...carried.keys()].sort((first, second) => first - second)) {
        if (column >= columns.length) {
          while (columns.length < column) columns.push(null);
          takeCarried(columns, column);
        }
      }
      grid.push(columns);
    }
    return grid;
  }

  render() {
    if (this.infobox) return this.renderInfobox();
    const grid = this.grid().filter((row) => row.some((cell) => cell !== null && cell.text));
    let headerRows = 0;
    for (const row of grid) {
      if (!row.every((cell) => cell === null || cell.header)) break;
      headerRows += 1;
    }
    if (headerRows === grid.length) headerRows = 0; // a table of header cells only is just text
    const width = grid.reduce((widest, row) => Math.max(widest, row.length), 0);
    const headers = [];
    for (let column = 0; column < width; column++) {
      const texts = [];
      for (const row of grid.slice(0, headerRows)) {
        const cell = column < row.length ? row[column] : null;
        if (cell !== null && cell.headerText && !texts.includes(cell.headerText)) texts.push(cell.headerText);
      }
      headers.push(texts.join(" "));
    }

    const lines = this.caption ? [`${this.caption}:`] : [];
    for (const row of grid.slice(headerRows)) {
      const line = Table.renderRow(row, headers);
      if (line) lines.push(line);
    }
    return lines;
  }

  static renderRow(row, headers) {
    const seen = new Set();
    const cells = []; // [label, cell]
    row.forEach((cell, column) => {
      if (cell === null || seen.has(cell) || !cell.text) return;
      seen.add(cell);
      let label = column < headers.length ? headers[column] : "";
      if (!label && column === 0 && isDigits(cell.text)) label = "No.";
      cells.push([label, cell]);
    });
    if (cells.length === 0) return "";
    if (!cells.some(([label]) => label) && cells[0][1].header && cells.length > 1) {
      // Row-header tables: "Area: 160 km²" rather than "Area; 160 km²".
      return `${cells[0][1].text}: ${cells.slice(1).map(([, cell]) => cell.text).join("; ")}`;
    }
    return cells
      .map(([label, cell]) => (label && label !== cell.text ? `${label}: ${withOrdinal(label, cell.text)}` : cell.text))
      .join("; ");
  }

  renderInfobox() {
    const lines = [];
    for (const row of this.rows) {
      const texts = row.map((cell) => cell.text).filter(Boolean);
      if (texts.length === 0) continue;
      if (texts.length === 2 && row[0].header && row[0].text) lines.push(`${texts[0]}: ${texts[1]}`);
      else lines.push(texts.join("; "));
    }
    return lines;
  }
}

class PageRenderer {
  constructor() {
    this.blocks = []; // [kind, text], kind "heading" or "text"
    this.keyFacts = [];
    this.inline = [];
    this.listLines = [];
    this.listDepth = 0;
    this.tables = [];
    this.headingLevel = 0;
    this.headingParts = [];
    this.skipTag = null;
    this.skipDepth = 0;
  }

  static shouldSkip(tag, attributes) {
    if (SKIPPED_TAGS.has(tag)) return true;
    if (splitWords(attributes.get("class") || "").some((name) => SKIPPED_CLASSES.has(name))) return true;
    return (attributes.get("style") || "").replaceAll(" ", "").toLowerCase().includes("display:none");
  }

  get table() {
    return this.tables.length ? this.tables[this.tables.length - 1] : null;
  }

  write(text) {
    const table = this.table;
    if (table !== null) {
      if (table.cell !== null) table.cell.parts.push(text);
      else if (table.inCaption) table.captionParts.push(text);
      return; // stray whitespace between rows and cells
    }
    if (this.headingLevel) this.headingParts.push(text);
    else this.inline.push(text);
  }

  flushInline() {
    const lines = this.inline.join("").split("\n").map(cleanInline).filter(Boolean);
    this.inline = [];
    if (lines.length === 0) return;
    if (this.listDepth) {
      const indent = "  ".repeat(this.listDepth - 1);
      this.listLines.push(`${indent}- ${lines[0]}`);
      for (const line of lines.slice(1)) this.listLines.push(`${indent}  ${line}`);
    } else {
      this.blocks.push(["text", lines.join("\n")]);
    }
  }

  flushList() {
    this.flushInline();
    if (this.listLines.length) {
      this.blocks.push(["text", this.listLines.join("\n")]);
      this.listLines = [];
    }
  }

  startTag(tag, attributes) {
    if (this.skipDepth) {
      if (tag === this.skipTag) this.skipDepth += 1;
      return;
    }
    const table = this.table;
    if ((tag === "td" || tag === "th") && table !== null) {
      // Never skip a cell outright: the table's columns would shift. A hidden cell is kept, empty.
      const hidden = PageRenderer.shouldSkip(tag, attributes);
      table.startCell(new Cell(tag === "th", parseSpan(attributes.get("rowspan")), parseSpan(attributes.get("colspan")), hidden));
      return;
    }
    if (PageRenderer.shouldSkip(tag, attributes)) {
      if (!VOID_TAGS.has(tag)) [this.skipTag, this.skipDepth] = [tag, 1];
      return;
    }

    if (tag === "table") {
      if (table === null) {
        if (this.listDepth === 0) this.flushList();
        else this.flushInline();
      }
      this.tables.push(new Table(splitWords(attributes.get("class") || "").includes("infobox")));
    } else if (tag === "tr" && table !== null) {
      table.startRow();
    } else if (tag === "caption" && table !== null) {
      table.inCaption = true;
    } else if (HEADING_TAGS.has(tag) && table === null) {
      this.flushList();
      this.headingLevel = HEADING_TAGS.get(tag);
      this.headingParts = [];
    } else if ((tag === "ul" || tag === "ol") && table === null) {
      this.flushInline();
      this.listDepth += 1;
    } else if (tag === "li") {
      if (table !== null) this.write("\n");
      else this.flushInline();
    } else if (tag === "br") {
      this.write("\n");
    } else if (tag === "img") {
      const alt = attributes.get("alt");
      if ((attributes.get("class") || "").includes("mwe-math-fallback-image") && alt) this.write(mathAltText(alt));
    } else if (tag === "math") {
      const alttext = attributes.get("alttext");
      if (alttext) this.write(mathAltText(alttext));
      [this.skipTag, this.skipDepth] = [tag, 1]; // the MathML tree would repeat the formula symbol by symbol
    } else if (BLOCK_TAGS.has(tag)) {
      if (table !== null) this.write("\n");
      else if (!this.listDepth) this.flushInline();
    }
  }

  endTag(tag) {
    if (this.skipDepth) {
      if (tag === this.skipTag) this.skipDepth -= 1;
      return;
    }
    if (VOID_TAGS.has(tag)) return;
    const table = this.table;

    if ((tag === "td" || tag === "th") && table !== null) {
      table.cell = null;
    } else if (tag === "caption" && table !== null) {
      table.inCaption = false;
    } else if (tag === "table" && table !== null) {
      this.tables.pop();
      const lines = table.render();
      if (this.tables.length) this.write(`\n${lines.join("\n")}\n`); // a nested table becomes part of the enclosing cell
      else if (table.infobox) this.keyFacts = this.keyFacts.concat(lines);
      else if (lines.length) this.blocks.push(["text", lines.join("\n")]);
    } else if (HEADING_TAGS.has(tag) && this.headingLevel && table === null) {
      const heading = cleanInline(this.headingParts.join(""));
      const marks = "=".repeat(Math.max(this.headingLevel, 2));
      if (heading) this.blocks.push(["heading", `${marks} ${heading} ${marks}`]);
      this.headingLevel = 0;
      this.headingParts = [];
    } else if ((tag === "ul" || tag === "ol") && table === null && this.listDepth) {
      this.flushInline();
      this.listDepth -= 1;
      if (this.listDepth === 0) this.flushList();
    } else if ((tag === "li" && table === null) || (BLOCK_TAGS.has(tag) && table === null && !this.listDepth)) {
      this.flushInline();
    }
  }

  startEndTag(tag, attributes) {
    this.startTag(tag, attributes);
    if (!VOID_TAGS.has(tag)) this.endTag(tag);
  }

  data(text) {
    if (!this.skipDepth) this.write(text.replace(SPACE_RUN, " ")); // source newlines are plain whitespace
  }

  text() {
    this.flushList();
    const blocks = [...this.blocks];
    if (this.keyFacts.length) {
      const firstHeading = blocks.findIndex(([kind]) => kind === "heading");
      blocks.splice(firstHeading < 0 ? blocks.length : firstHeading, 0, ["heading", `== ${KEY_FACTS_HEADING} ==`], [
        "text",
        this.keyFacts.join("\n"),
      ]);
    }
    const pieces = blocks.map(([kind, text]) => (kind === "heading" ? `\n${text}\n` : `${text}\n\n`));
    return strip(pieces.join("").replace(/\n{3,}/g, "\n\n"));
  }
}

// ---- Character references, as Python's html.unescape resolves them ----------------------------------------------
// HTML 4 names plus the HTML5 values Python uses for them; MediaWiki writes every other name as a numeric
// reference. "*" marks names that also resolve without the closing ";".
const NAMED_REFERENCE_TABLE = `
Aacute*:c1 aacute*:e1 Acirc*:c2 acirc*:e2 acute*:b4 AElig*:c6 aelig*:e6 Agrave*:c0 agrave*:e0 alefsym:2135
Alpha:391 alpha:3b1 AMP*:26 amp*:26 and:2227 ang:2220 apos:27 Aring*:c5 aring*:e5 asymp:2248 Atilde*:c3
atilde*:e3 Auml*:c4 auml*:e4 bdquo:201e Beta:392 beta:3b2 brvbar*:a6 bull:2022 cap:2229 Ccedil*:c7 ccedil*:e7
cedil*:b8 cent*:a2 Chi:3a7 chi:3c7 circ:2c6 clubs:2663 cong:2245 COPY*:a9 copy*:a9 crarr:21b5 cup:222a
curren*:a4 Dagger:2021 dagger:2020 dArr:21d3 darr:2193 deg*:b0 Delta:394 delta:3b4 diams:2666 divide*:f7
Eacute*:c9 eacute*:e9 Ecirc*:ca ecirc*:ea Egrave*:c8 egrave*:e8 empty:2205 emsp:2003 ensp:2002 Epsilon:395
epsilon:3b5 equiv:2261 Eta:397 eta:3b7 ETH*:d0 eth*:f0 Euml*:cb euml*:eb euro:20ac exist:2203 fnof:192
forall:2200 frac12*:bd frac14*:bc frac34*:be frasl:2044 Gamma:393 gamma:3b3 ge:2265 GT*:3e gt*:3e hArr:21d4
harr:2194 hearts:2665 hellip:2026 Iacute*:cd iacute*:ed Icirc*:ce icirc*:ee iexcl*:a1 Igrave*:cc igrave*:ec
image:2111 infin:221e int:222b Iota:399 iota:3b9 iquest*:bf isin:2208 Iuml*:cf iuml*:ef Kappa:39a kappa:3ba
Lambda:39b lambda:3bb lang:27e8 laquo*:ab lArr:21d0 larr:2190 lceil:2308 ldquo:201c le:2264 lfloor:230a
lowast:2217 loz:25ca lrm:200e lsaquo:2039 lsquo:2018 LT*:3c lt*:3c macr*:af mdash:2014 micro*:b5 middot*:b7
minus:2212 Mu:39c mu:3bc nabla:2207 nbsp*:a0 ndash:2013 ne:2260 ni:220b not*:ac notin:2209 nsub:2284
Ntilde*:d1 ntilde*:f1 Nu:39d nu:3bd Oacute*:d3 oacute*:f3 Ocirc*:d4 ocirc*:f4 OElig:152 oelig:153 Ograve*:d2
ograve*:f2 oline:203e Omega:3a9 omega:3c9 Omicron:39f omicron:3bf oplus:2295 or:2228 ordf*:aa ordm*:ba
Oslash*:d8 oslash*:f8 Otilde*:d5 otilde*:f5 otimes:2297 Ouml*:d6 ouml*:f6 para*:b6 part:2202 permil:2030
perp:22a5 Phi:3a6 phi:3c6 Pi:3a0 pi:3c0 piv:3d6 plusmn*:b1 pound*:a3 Prime:2033 prime:2032 prod:220f
prop:221d Psi:3a8 psi:3c8 QUOT*:22 quot*:22 radic:221a rang:27e9 raquo*:bb rArr:21d2 rarr:2192 rceil:2309
rdquo:201d real:211c REG*:ae reg*:ae rfloor:230b Rho:3a1 rho:3c1 rlm:200f rsaquo:203a rsquo:2019 sbquo:201a
Scaron:160 scaron:161 sdot:22c5 sect*:a7 shy*:ad Sigma:3a3 sigma:3c3 sigmaf:3c2 sim:223c spades:2660 sub:2282
sube:2286 sum:2211 sup:2283 sup1*:b9 sup2*:b2 sup3*:b3 supe:2287 szlig*:df Tau:3a4 tau:3c4 there4:2234
Theta:398 theta:3b8 thetasym:3d1 thinsp:2009 THORN*:de thorn*:fe tilde:2dc times*:d7 trade:2122 Uacute*:da
uacute*:fa uArr:21d1 uarr:2191 Ucirc*:db ucirc*:fb Ugrave*:d9 ugrave*:f9 uml*:a8 upsih:3d2 Upsilon:3a5
upsilon:3c5 Uuml*:dc uuml*:fc weierp:2118 Xi:39e xi:3be Yacute*:dd yacute*:fd yen*:a5 Yuml:178 yuml*:ff
Zeta:396 zeta:3b6 zwj:200d zwnj:200c`;
const NAMED_REFERENCES = new Map();
for (const entry of NAMED_REFERENCE_TABLE.trim().split(/\s+/)) {
  const [name, codePoint] = entry.split(":");
  const character = String.fromCodePoint(parseInt(codePoint, 16));
  const bareName = name.replace("*", "");
  NAMED_REFERENCES.set(`${bareName};`, character);
  if (name.endsWith("*")) NAMED_REFERENCES.set(bareName, character);
}
// Numeric references to C1 controls mean the Windows-1252 characters, as browsers read them.
const WINDOWS_1252 = [
  "€", "\x81", "‚", "ƒ", "„", "…", "†", "‡", "ˆ", "‰", "Š", "‹",
  "Œ", "\x8d", "Ž", "\x8f", "\x90", "‘", "’", "“", "”", "•", "–", "—",
  "˜", "™", "š", "›", "œ", "\x9d", "ž", "Ÿ",
];
const CHARACTER_REFERENCE = /&(#[0-9]+;?|#[xX][0-9a-fA-F]+;?|[^\t\n\f <&#;]{1,32};?)/gu;
const ATTRIBUTE_CHARACTER_REFERENCE = /&(#[0-9]+|#[xX][0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]*)[;=]?/g;

function isNoncharacterOrControl(codePoint) {
  return (
    (codePoint >= 0x1 && codePoint <= 0x8) ||
    codePoint === 0xb ||
    (codePoint >= 0xe && codePoint <= 0x1f) ||
    (codePoint >= 0x7f && codePoint <= 0x9f) ||
    (codePoint >= 0xfdd0 && codePoint <= 0xfdef) ||
    (codePoint & 0xfffe) === 0xfffe
  );
}

function resolveReference(reference) {
  if (reference[0] === "#") {
    const hex = reference[1] === "x" || reference[1] === "X";
    const codePoint = parseInt(reference.slice(hex ? 2 : 1).replace(/;$/, ""), hex ? 16 : 10);
    if (codePoint === 0) return "�";
    if (codePoint === 0x0d) return "\r";
    if (codePoint >= 0x80 && codePoint <= 0x9f) return WINDOWS_1252[codePoint - 0x80];
    if ((codePoint >= 0xd800 && codePoint <= 0xdfff) || codePoint > 0x10ffff) return "�";
    if (isNoncharacterOrControl(codePoint)) return "";
    return String.fromCodePoint(codePoint);
  }
  if (NAMED_REFERENCES.has(reference)) return NAMED_REFERENCES.get(reference);
  // The longest name the reference starts with ("&copy2024" -> "©2024").
  const characters = [...reference];
  for (let length = characters.length - 1; length > 1; length--) {
    const prefix = characters.slice(0, length).join("");
    if (NAMED_REFERENCES.has(prefix)) return NAMED_REFERENCES.get(prefix) + characters.slice(length).join("");
  }
  return `&${reference}`;
}

function unescape(text) {
  return text.includes("&") ? text.replace(CHARACTER_REFERENCE, (_, reference) => resolveReference(reference)) : text;
}

/** In attribute values a name resolves only as an exact match not followed by "=" (as in a query string). */
function unescapeAttribute(value) {
  return value.replace(ATTRIBUTE_CHARACTER_REFERENCE, (reference) => {
    if (reference.startsWith("&#")) return unescape(reference);
    return !reference.endsWith("=") && NAMED_REFERENCES.has(reference.slice(1)) ? unescape(reference) : reference;
  });
}

// ---- Tokenizer: Python's html.parser with convert_charrefs, fed the whole document and closed --------------------
const START_TAG_OPEN = /<[a-zA-Z]/y;
const END_TAG_OPEN = /<\/[a-zA-Z]/y;
const TAG_NAME = /([a-zA-Z][^\t\n\r\f \/>]*)(?:[\t\n\r\f ]|\/(?!>))*/y;
const ATTRIBUTE =
  /((?<=['"\t\n\r\f \/])[^\t\n\r\f \/>][^\t\n\r\f \/=>]*)([\t\n\r\f ]*=[\t\n\r\f ]*('[^']*'|"[^"]*"|(?!['"])[^>\t\n\r\f ]*))?(?:[\t\n\r\f ]|\/(?!>))*/y;
const TAG_END =
  /[a-zA-Z][^\t\n\r\f \/>]*[\t\n\r\f \/]*(?:(?<=['"\t\n\r\f \/])[^\t\n\r\f \/>][^\t\n\r\f \/=>]*(?:[\t\n\r\f ]*=[\t\n\r\f ]*(?:'[^']*'|"[^"]*"|(?!['"])[^>\t\n\r\f ]*))?[\t\n\r\f \/]*)*>?/y;
const COMMENT_ABRUPT_CLOSE = /-?>/y;
const COMMENT_CLOSE = /--!?>/g;
// Their content is text up to the matching end tag; in the escapable ones character references still resolve.
const RAW_TEXT_TAGS = new Set(["script", "style", "xmp", "iframe", "noembed", "noframes", "plaintext"]);
const ESCAPABLE_RAW_TEXT_TAGS = new Set(["textarea", "title"]);
const NEVER_MATCHES = /[^\s\S]/g;

function matchAt(pattern, text, position) {
  pattern.lastIndex = position;
  return pattern.exec(text);
}

function matchEnd(match) {
  return match.index + match[0].length;
}

function tokenize(markup, handler) {
  const length = markup.length;
  let rawTextEnd = null; // the end-tag pattern while inside <style> and the like
  let escapable = true;

  function parseStartTag(start) {
    const end = matchEnd(matchAt(TAG_END, markup, start + 1));
    if (markup[end - 1] !== ">") return -1;
    const name = matchAt(TAG_NAME, markup, start + 1);
    const tag = name[1].toLowerCase();
    const attributes = new Map(); // a repeated attribute keeps its last value
    let position = matchEnd(name);
    while (position < end) {
      const attribute = matchAt(ATTRIBUTE, markup, position);
      if (!attribute) break;
      let value = attribute[2] ? attribute[3] : null;
      if (value && ((value[0] === "'" && value.endsWith("'")) || (value[0] === '"' && value.endsWith('"')))) {
        value = value.slice(1, -1);
      }
      attributes.set(attribute[1].toLowerCase(), value ? unescapeAttribute(value) : value);
      position = matchEnd(attribute);
    }
    const closing = strip(markup.slice(position, end));
    if (closing !== ">" && closing !== "/>") {
      handler.data(markup.slice(start, end)); // not a tag after all
      return end;
    }
    if (closing === "/>") {
      handler.startEndTag(tag, attributes);
    } else {
      handler.startTag(tag, attributes);
      if (RAW_TEXT_TAGS.has(tag) || ESCAPABLE_RAW_TEXT_TAGS.has(tag)) {
        rawTextEnd = tag === "plaintext" ? NEVER_MATCHES : new RegExp(`</${tag}(?=[\\t\\n\\r\\f />])`, "gi");
        escapable = ESCAPABLE_RAW_TEXT_TAGS.has(tag);
      }
    }
    return end;
  }

  function parseEndTag(start) {
    const nextClose = markup.indexOf(">", start + 2);
    if (nextClose < 0) return -1;
    if (!matchAt(END_TAG_OPEN, markup, start)) return nextClose + 1; // "</>" or a bogus comment, ignored
    const end = matchEnd(matchAt(TAG_END, markup, start + 2));
    if (markup[end - 1] !== ">") return -1;
    handler.endTag(matchAt(TAG_NAME, markup, start + 2)[1].toLowerCase());
    rawTextEnd = null;
    escapable = true;
    return end;
  }

  function parseComment(start) {
    const close = matchAt(COMMENT_ABRUPT_CLOSE, markup, start + 4) || matchAt(COMMENT_CLOSE, markup, start + 4);
    return close ? matchEnd(close) : -1;
  }

  function skipPast(terminator, from) {
    const position = markup.indexOf(terminator, from);
    return position < 0 ? -1 : position + terminator.length;
  }

  let position = 0;
  while (position < length) {
    let next;
    if (rawTextEnd === null) {
      next = markup.indexOf("<", position);
      if (next < 0) next = length;
    } else {
      const close = matchAt(rawTextEnd, markup, position);
      if (!close) break;
      next = close.index;
    }
    if (position < next) {
      const text = markup.slice(position, next);
      handler.data(escapable ? unescape(text) : text);
    }
    position = next;
    if (position === length) break;

    let end;
    if (matchAt(START_TAG_OPEN, markup, position)) end = parseStartTag(position);
    else if (markup.startsWith("</", position)) end = parseEndTag(position);
    else if (markup.startsWith("<!--", position)) end = parseComment(position);
    else if (markup.startsWith("<?", position)) end = skipPast(">", position + 2);
    else if (markup.startsWith("<![CDATA[", position)) end = skipPast("]]>", position + 9);
    else if (markup.slice(position, position + 9).toLowerCase() === "<!doctype") end = skipPast(">", position + 9);
    else if (markup.startsWith("<!", position)) end = skipPast(">", position + 2);
    else {
      handler.data("<");
      end = position + 1;
    }
    if (end < 0) {
      // An unterminated tag, comment or declaration runs to the end of the input and is dropped.
      if (position + 2 === length && markup.startsWith("</", position)) handler.data("</");
      end = length;
    }
    position = end;
  }
  if (position < length) {
    const text = markup.slice(position);
    handler.data(escapable ? unescape(text) : text);
  }
}

function renderPage(markup) {
  const renderer = new PageRenderer();
  tokenize(markup, renderer);
  return renderer.text();
}

module.exports = { KEY_FACTS_HEADING, renderPage };

if (require.main === module) {
  const chunks = [];
  process.stdin.on("data", (chunk) => chunks.push(chunk));
  process.stdin.on("end", () => process.stdout.write(renderPage(Buffer.concat(chunks).toString("utf8"))));
}
