const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const words = t => t.split(/\s+/).filter(Boolean).length;
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;

/* ---------------- prompts (phase2_rag/prompts.py) ---------------- */
const FALLBACK = "Insufficient evidence: the retrieved papers do not answer this question.";
const SYSTEM = "You are a research copilot that answers questions about research papers.\n" +
  "Use ONLY the context excerpts given below. Never use outside knowledge.\n" +
  "Citation rules:\n" +
  "- End every sentence with at least one citation copied exactly from an excerpt header, in the form [PaperID, Section], for example {ex}.\n" +
  "- Cite only excerpts that support the sentence. Never invent paper IDs, sections or numbers.\n" +
  "- Write plain sentences: no headings, lists or markdown.\n" +
  "If the excerpts do not contain the answer, reply exactly: " + FALLBACK;
const TASKS = {
  qa: "Question: {q}\nAnswer in 1-4 sentences and cite every sentence.",
  rw: "Task: write one related-work paragraph (4-6 sentences) about: {q}\nCompare the approaches of the different papers and cite every sentence."
};
const REMINDER = "Format: put the tag of the supporting excerpt at the end of EVERY sentence, before the full stop, copied exactly from the excerpt header (for example {ex}). If the excerpts do not answer it, reply exactly: " + FALLBACK;
const REFUSAL = /insufficient evidence|(do|does|did) not (contain|provide|mention|include|discuss|specify)|(not|no) (information|evidence) (is |was )?(provided|available|given)|cannot be answered|not (mentioned|provided|available|stated) in the (context|excerpts|papers)|unable to answer/i;
const isRefusal = t => REFUSAL.test(t.trim().slice(0, 250)) && words(t) < 60;
const TAU = 0.5;

/* ---------------- text utilities (bm25.py, chunker.py) ---------------- */
const STOP = new Set(`a an the of to in on for and or with by from as is are was were be been being that this these
those it its at which who whom whose what when where how why than then into over under such can could may might
will would should do does did not no we our they their there here also more most less very using use used via
between across each both about paper papers authors propose proposed show shows according`.split(/\s+/));
const TOKEN = /[a-z0-9]+(?:[.\-][a-z0-9]+)*/g;
const toks = t => (t.toLowerCase().match(TOKEN) || []).filter(w => !STOP.has(w));
const stem = w => w.length > 4 ? w.replace(/ies$/, "y").replace(/(es|s|ed|ing|e)$/, "") : w;
const content = t => new Set(toks(t).filter(w => w.length > 2 || /^\d+$/.test(w)).map(stem));
const ABBR = /(?:\bet al|\be\.g|\bi\.e|\bcf|\bvs|\bFigs?|\bEqs?|\bSecs?|\bTab|\bApp|\bRef|\bresp|\bapprox|\bNo|\bal)\.$/i;
function splitSentences(text) {
  const out = [];
  for (const p of text.trim().split(/(?<=[.!?])\s+(?=["'(\[]?[A-Z0-9])/)) {
    if (out.length && ABBR.test(out[out.length - 1])) out[out.length - 1] += " " + p; else out.push(p);
  }
  return out.map(s => s.trim()).filter(Boolean);
}
const NUM = /(?<![\w.])\d+(?:[.,]\d+)?(?:\s?%|x\b|×)?/g;
const nums = t => new Set((t.match(NUM) || []).map(n => n.replace(/[\s,]/g, "").replace(/[%x×]+$/, "")));

/* ---------------- PDF -> sections (pdf_parser.py) ---------------- */
const NOT_INDEXED = new Set(["Front", "References", "Acknowledgments"]);
const NUM_HEADING = /^(?<num>\d{1,2}(?:\.\d{1,2}){0,3}|[A-H](?:\.\d{1,2}){0,3}|[IVX]{1,5})(?:\.?\s+|(?<=\d)(?=[A-Z][a-z]))(?<title>[A-Z][A-Za-z0-9\-–—:,&/()'’?+. ]{1,90})$/;
const UNNUM_HEADING = /^(abstract|introduction|related work|background|conclusions?|references|bibliography|acknowledge?ments?|limitations|discussion|appendix|appendices|broader impacts?|ethics statement|ethical considerations|supplementary materials?)\s*:?$/i;
const SECTION_RULES = [
  ["References", /\breferences\b|bibliograph/], ["Acknowledgments", /acknowledg/],
  ["Appendix", /appendix|appendices|supplementa/], ["Abstract", /^abstract$/],
  ["Introduction", /introduction|^overview$|^motivation$/],
  ["Related Work", /related work|prior work|previous work|background|preliminar|literature/],
  ["Discussion", /limitation|discussion|broader impact|societal|ethic|\brisks?\b|failure mode/],
  ["Conclusion", /conclu|future work|summary|closing remarks/],
  ["Results", /experiment|result|evaluat|benchmark|empirical|ablation|analys|comparison|performance|\bstud(y|ies)\b|findings|human eval|setup/],
  ["Method", /method|approach|model|architecture|framework|algorithm|design|formulation|objective|training|pre-?training|fine-?tuning|\bour\b|proposed|system|implementation|retriev|quantiz|adapt|decod|attention|prompt/]
];
const mapHeading = t => { t = t.toLowerCase().trim(); for (const [l, r] of SECTION_RULES) if (r.test(t)) return l; return null; };
const titleCase = t => t.toLowerCase().replace(/\b[a-z]/g, c => c.toUpperCase());
const clean = s => s.normalize("NFKC").replace(/\(cid:\d+\)/g, " ").replace(/­/g, "").replace(/[ \t ]+/g, " ").trim();

class Tracker {
  constructor() { this.label = "Front"; this.top = "Front"; this.raw = "Front matter"; this.afterRefs = false; this.roman = false; }
  update(num, title) {
    let canon = mapHeading(title);
    const isRoman = !!(num && /^[IVX]{1,5}$/.test(num));
    this.roman ||= isRoman;
    const lettered = !!(num && /^[A-Z]/.test(num) && !isRoman);
    const sub = !!(num && num.includes(".")) || (lettered && this.roman && !this.afterRefs);
    if (canon === "References") this.afterRefs = true;
    if (this.afterRefs && canon !== "References" && canon !== "Acknowledgments") canon = "Appendix";
    else if (lettered && !this.roman && canon == null) canon = "Appendix";
    if (sub) {
      if (["Appendix", "References", "Front"].includes(this.top)) canon = this.top !== "Front" ? this.top : (canon || "Method");
      else if (canon !== "Discussion") canon = this.top;
    } else {
      if (canon == null) canon = ["Front", "Abstract", "Introduction", "Related Work", "Method"].includes(this.top) ? "Method" : this.top;
      this.top = canon;
    }
    this.label = canon;
    this.raw = num ? `${num} ${title}` : title;
    return canon;
  }
}

function detectHeading(l, body, requireStyle) {
  const t = l.text;
  if (!t || t.length > 100 || words(t) > 14) return null;
  const styled = l.size >= body + 0.9;
  const m = t.match(NUM_HEADING);
  if (m && (styled || !requireStyle)) {
    const title = m.groups.title.trim();
    if ((title.match(/[A-Za-z]/g) || []).length < 3 || /[.,;]$/.test(title)) return null;
    if (/^\d+$/.test(m.groups.num) && +m.groups.num > 20) return null;
    if (!requireStyle && words(title) > 7) return null;
    return [m.groups.num, title];
  }
  if (UNNUM_HEADING.test(t)) return [null, titleCase(t.replace(/:\s*$/, "").trim())];
  return null;
}

async function extract(file, prog) {
  prog("Starting the PDF reader", 0);
  const pdfjsLib = await pdfLib();
  const data = new Uint8Array(await file.arrayBuffer());
  let doc;
  try { doc = await pdfjsLib.getDocument({ data, isEvalSupported: false, disableFontFace: true, useSystemFonts: false }).promise; }
  catch (e) {
    console.error("[copilot] PDF open failed", e);
    const m = e?.message || String(e);
    throw new Error(/password/i.test(m) ? "this PDF is password-protected" : /invalid pdf/i.test(m) ? "this file isn't a valid PDF" : "PDF reader error: " + m.slice(0, 120));
  }
  const pages = [], sizes = new Map();
  let side = "";
  for (let p = 1; p <= doc.numPages; p++) {
    prog(`Reading page ${p} of ${doc.numPages}`, p / doc.numPages);
    const page = await doc.getPage(p);
    const H = page.getViewport({ scale: 1 }).height;
    const tc = await page.getTextContent();
    const lines = [];
    let L = null;
    for (const it of tc.items) {
      if (typeof it.str !== "string") continue;
      const [a, b, c, d, x, y] = it.transform;
      if (Math.abs(b) > 0.01 || Math.abs(c) > 0.01) { side += it.str + " "; continue; }
      const sz = Math.abs(d) || Math.abs(a) || 10;
      if (!it.str.trim()) {
        if (L && !L.t.endsWith(" ")) L.t += " ";
        if (L && it.hasEOL) L.eol = true;
        continue;
      }
      if (!L || L.eol || Math.abs(y - L.y) > Math.max(2.5, sz * 0.6) || x < L.x1 - sz * 2 || x > L.x1 + sz * 5) {
        L = { t: "", y, x1: x, size: 0, page: p, top: y / H };
        lines.push(L);
      } else if (x - L.x1 > sz * 0.12 && !L.t.endsWith(" ") && !it.str.startsWith(" ")) L.t += " ";
      L.t += it.str;
      L.x1 = x + (it.width || 0);
      L.size = Math.max(L.size, sz);
      const k = Math.round(sz * 10) / 10;
      sizes.set(k, (sizes.get(k) || 0) + it.str.length);
      if (it.hasEOL) L.eol = true;
    }
    pages.push(lines.map(l => ({ text: clean(l.t), size: l.size, page: l.page, top: l.top })).filter(l => l.text));
    page.cleanup();
  }
  await doc.destroy();
  return { pages, sizes, side };
}

function structure(pages, body, repeated, requireStyle) {
  const tr = new Tracker();
  const secs = [{ section: "Front", raw: "Front matter", paras: [] }];
  let nHead = 0;
  for (const lines of pages) {
    let buf = [], bp = 0;
    const flush = () => { if (buf.length) { secs[secs.length - 1].paras.push([buf.join(" "), bp]); buf = []; } };
    for (const l of lines) {
      const t = l.text;
      if (repeated.has(t.replace(/\d+/g, "#")) || /^\d{1,3}$/.test(t) || /^arXiv:\d{4}\.\d{4,5}/i.test(t)) continue;
      if (tr.label === "Front") {
        const m = t.match(/^abstract\s*[—–\-:.]\s*(.*)$/i);
        if (m) {
          flush();
          tr.label = tr.top = "Abstract"; tr.raw = "Abstract";
          secs.push({ section: "Abstract", raw: "Abstract", paras: [] });
          if (m[1]) { buf.push(m[1]); bp = l.page; }
          continue;
        }
      }
      const h = detectHeading(l, body, requireStyle);
      if (h) {
        flush();
        const label = tr.update(h[0], h[1]);
        secs.push({ section: label, raw: tr.raw, paras: [] });
        if (!["Abstract", "References", "Acknowledgments"].includes(label)) nHead++;
        continue;
      }
      const letters = (t.match(/[A-Za-z]/g) || []).length;
      if (t.length > 3 && letters / t.length < 0.25) continue;
      if (buf.length && /-$/.test(buf[buf.length - 1]) && /^[a-z]/.test(t)) buf[buf.length - 1] = buf[buf.length - 1].slice(0, -1) + t;
      else { if (!buf.length) bp = l.page; buf.push(t); }
    }
    flush();
  }
  const S = secs.filter(s => s.paras.length);
  const per = {};
  for (const s of S) per[s.section] = (per[s.section] || 0) + s.paras.reduce((a, [t]) => a + words(t), 0);
  const total = Object.values(per).reduce((a, b) => a + b, 0) || 1;
  const indexed = Object.entries(per).filter(([k]) => !NOT_INDEXED.has(k)).reduce((a, [, v]) => a + v, 0);
  return { S, per, nHead, ok: nHead >= 3 && indexed / total > 0.4, total };
}

function paperInfo(file, pages, side) {
  const first = pages[0] || [];
  const p1 = first.map(l => l.text).join(" ");
  const arxiv = ((side + " " + p1).match(/arXiv:\s*(\d{4}\.\d{4,5})/i) || file.name.match(/(\d{4}\.\d{4,5})/) || [])[1] || null;
  const cands = first.filter(l => l.top > 0.5 && (l.text.match(/[A-Za-z]/g) || []).length >= 4 && !/arxiv|preprint|under review|proceedings|conference/i.test(l.text));
  let title = "";
  if (cands.length) {
    const max = Math.max(...cands.map(l => l.size));
    const i0 = first.indexOf(cands.find(l => l.size >= max - 0.3));
    const parts = [];
    for (let i = i0; i < first.length && parts.length < 3 && first[i].size >= max - 0.6; i++) parts.push(first[i].text);
    title = parts.join(" ").replace(/\s+/g, " ").replace(/[∗*†‡]+$/, "").trim();
  }
  if (!title || title.length > 220) title = file.name.replace(/\.pdf$/i, "").replace(/[_]+/g, " ");
  const year = arxiv ? "20" + arxiv.slice(0, 2) : ((p1.match(/\b(19[89]\d|20[0-4]\d)\b/) || [])[1] || "");
  let short = "";
  const colon = title.match(/^([^:]{2,32}):\s/);
  if (colon && words(colon[1]) <= 4) short = colon[1].trim();
  else {
    const acr = title.match(/\(([A-Z][A-Za-z0-9\-]{1,15})\)/);
    short = acr ? acr[1] : title.replace(/[^\w\s\-]/g, "").split(/\s+/).slice(0, 3).join(" ");
  }
  return { arxiv, title, year, short: short || "Paper" };
}

function chunkSections(pid, secs) {
  const out = [];
  secs.forEach((sec, si) => {
    if (NOT_INDEXED.has(sec.section)) return;
    const sents = [];
    for (const [text, page] of sec.paras) for (const s of splitSentences(text)) {
      const w = s.split(/\s+/);
      for (let i = 0; i < w.length; i += 200) sents.push([w.slice(i, i + 200).join(" "), page]);
    }
    let cur = [], cw = 0;
    const pieces = [];
    for (const [s, p] of sents) {
      const n = words(s);
      if (cur.length && cw + n > 200) {
        pieces.push(cur);
        const carry = []; let c = 0;
        for (let j = cur.length - 1; j >= 0 && c < 40; j--) { carry.unshift(cur[j]); c += words(cur[j][0]); }
        [cur, cw] = c < 120 ? [carry, c] : [[], 0];
      }
      cur.push([s, p]); cw += n;
    }
    if (cur.length) {
      let nw = cw;
      if (pieces.length) {
        const prev = new Set(pieces[pieces.length - 1].map(x => x[0]));
        const fresh = cur.filter(x => !prev.has(x[0]));
        nw = fresh.reduce((a, x) => a + words(x[0]), 0);
        if (nw < 40) { pieces[pieces.length - 1].push(...fresh); nw = 0; }
      }
      if (nw > 0) pieces.push(cur);
    }
    for (const pc of pieces) {
      const text = pc.map(x => x[0]).join(" "), pg = pc.map(x => x[1]);
      out.push({ cid: `${pid}_c${String(out.length).padStart(3, "0")}`, section: sec.section, raw: sec.raw, p0: Math.min(...pg), p1: Math.max(...pg), text });
    }
  });
  return out;
}

async function ingest(file, prog) {
  const { pages, sizes, side } = await extract(file, prog);
  prog("Finding sections", 1);
  const body = [...sizes].sort((a, b) => b[1] - a[1])[0]?.[0] || 10;
  const n = pages.length, seen = new Map();
  for (const lines of pages) for (const t of new Set(lines.filter(l => l.text.length < 120).map(l => l.text.replace(/\d+/g, "#")))) seen.set(t, (seen.get(t) || 0) + 1);
  const repeated = new Set([...seen].filter(([, c]) => n >= 4 && c >= Math.max(3, 0.3 * n)).map(([t]) => t));
  let r = structure(pages, body, repeated, true), mode = "headings";
  if (!r.ok) {
    const r2 = structure(pages, body, repeated, false);
    if (r2.ok) { r = r2; mode = "text headings"; }
    else { mode = "no headings"; for (const s of r.S) if (s.section === "Front") { s.section = "Body"; s.raw = "Body text"; } }
  }
  if (r.total < 150) throw new Error("Almost no text found. This PDF may be scanned images; upload one with selectable text.");
  if (!r.S.some(s => s.section === "Abstract")) {
    const f = r.S.find(s => s.section === "Front");
    if (f && f.paras.reduce((a, [t]) => a + words(t), 0) >= 60) { f.section = "Abstract"; f.raw = "Front matter and abstract"; }
  }
  const info = paperInfo(file, pages, side);
  let pid = info.arxiv || info.short.replace(/[^\w\-]+/g, "-").replace(/^-|-$/g, "") || "Paper";
  if (lib.some(P => P.pid === pid) && !info.arxiv) { let k = 2; while (lib.some(P => P.pid === `${pid}-${k}`)) k++; pid = `${pid}-${k}`; }
  const chunks = chunkSections(pid, r.S);
  if (!chunks.length) throw new Error("No readable passages found in this PDF.");
  return { pid, ...info, pages: n, mode, file: file.name, added: Date.now(), chunks };
}

/* ---------------- library store (this device only) ---------------- */
const DB = (() => {
  let dbp = null;
  const open = () => dbp ??= new Promise((res, rej) => {
    setTimeout(() => rej(new Error("storage timed out")), 4000);
    const r = indexedDB.open("research-copilot", 1);
    r.onupgradeneeded = () => r.result.createObjectStore("papers", { keyPath: "pid" });
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
  const run = async (mode, fn) => {
    const db = await open();
    return new Promise((res, rej) => {
      setTimeout(() => rej(new Error("storage timed out")), 4000);
      const t = db.transaction("papers", mode), req = fn(t.objectStore("papers"));
      t.oncomplete = () => res(req.result);
      t.onerror = () => rej(t.error);
    });
  };
  return {
    all: () => run("readonly", s => s.getAll()),
    put: P => run("readwrite", s => s.put(P)),
    del: id => run("readwrite", s => s.delete(id))
  };
})();

/* ---------------- index + retrieval (bm25.py, retriever.py) ---------------- */
let lib = [], ALL = [], BM = null, STEMS = [], LIBSTEMS = new Set(), ALIASES = [];
class BM25 {
  constructor(docs, k1 = 1.5, b = 0.75) {
    this.k1 = k1; this.b = b;
    const T = docs.map(toks);
    this.N = T.length;
    this.len = T.map(t => t.length);
    this.avg = this.len.reduce((a, c) => a + c, 0) / Math.max(1, this.N);
    this.post = new Map();
    T.forEach((t, i) => {
      const tf = new Map();
      for (const w of t) tf.set(w, (tf.get(w) || 0) + 1);
      for (const [w, f] of tf) { let l = this.post.get(w); if (!l) this.post.set(w, l = []); l.push([i, f]); }
    });
    this.idf = new Map([...this.post].map(([w, l]) => [w, Math.log(1 + (this.N - l.length + 0.5) / (l.length + 0.5))]));
  }
  idfOf(w) { return this.idf.get(w) ?? Math.log(1 + (this.N + 0.5) / 0.5); }
  scores(q) {
    const s = new Float64Array(this.N);
    for (const w of new Set(toks(q))) {
      const l = this.post.get(w);
      if (!l) continue;
      const idf = this.idf.get(w);
      for (const [i, f] of l) s[i] += idf * f * (this.k1 + 1) / (f + this.k1 * (1 - this.b + this.b * this.len[i] / this.avg));
    }
    return s;
  }
}
const indexText = (P, c) => `${P.short}: ${P.title} | ${c.section} - ${c.raw}\n${c.text}`;
function rebuild() {
  ALL = [];
  for (const P of lib) for (const c of P.chunks) ALL.push({ P, c });
  BM = new BM25(ALL.map(({ P, c }) => indexText(P, c)));
  STEMS = ALL.map(({ P, c }) => new Set(toks(indexText(P, c)).map(stem)));
  LIBSTEMS = new Set(STEMS.flatMap(s => [...s]));
  ALIASES = lib.flatMap(P => [...new Set([P.short, P.arxiv].filter(a => a && a.length >= 2))].map(a => [a, P.pid])).sort((a, b) => b[0].length - a[0].length);
}
const reEsc = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
function detectPapers(q) {
  const found = [], taken = [];
  for (const [alias, pid] of ALIASES) {
    const acr = alias.length <= 6 && /[A-Z]/.test(alias);
    const re = new RegExp(`(?<![\\w-])${reEsc(alias)}(?![\\w-])`, "gi");
    for (const m of q.matchAll(re)) {
      if (acr && !/[A-Z]/.test(m[0])) continue;
      if (taken.some(([s, e]) => m.index >= s && m.index < e)) continue;
      taken.push([m.index, m.index + m[0].length]);
      if (!found.includes(pid)) found.push(pid);
    }
  }
  return found;
}
const SECTION_INTENTS = [
  [/\bbaselines?\b|outperform|state[- ]of[- ]the[- ]art|accuracy|\bscores?\b|\bresults?\b|benchmark|\bf1\b|bleu|rouge|perplexity|how (well|much|many)|speed-?up|faster/, ["Results", "Abstract"]],
  [/limitation|drawback|weakness|shortcoming|\bfail|future work|downside|caveat|\brisks?\b/, ["Discussion", "Conclusion"]],
  [/\bmethod|architecture|algorithm|objective|loss function|mechanism|parameteri[sz]|formulat/, ["Method", "Abstract"]],
  [/main contribution|summar|\btl;?dr\b|overview|key idea|in short/, ["Abstract", "Introduction", "Conclusion"]]
];
function sectionIntent(q) {
  q = q.toLowerCase();
  const out = [];
  for (const [re, labels] of SECTION_INTENTS) if (re.test(q)) for (const l of labels) if (!out.includes(l)) out.push(l);
  return out;
}
function coverage(qt, set) {
  let tot = 0, hit = 0;
  for (const w of qt) { const idf = BM.idfOf(w); tot += idf; if (set.has(stem(w))) hit += idf; }
  return tot ? hit / tot : 0;
}
function search(q, k, task) {
  const papers = detectPapers(q), secs = sectionIntent(q), bm = BM.scores(q);
  let cand = ALL.map((_, i) => i);
  if (papers.length) cand = cand.filter(i => papers.includes(ALL[i].P.pid));
  const sc = i => bm[i] * (secs.includes(ALL[i].c.section) ? 1.25 : 1);
  const order = cand.sort((a, b) => sc(b) - sc(a));
  const picked = [];
  if (papers.length > 1) {
    const qs = new Map(papers.map(p => [p, order.filter(i => ALL[i].P.pid === p)]));
    while (picked.length < k && [...qs.values()].some(v => v.length))
      for (const p of papers) { const v = qs.get(p); if (v.length && picked.length < k) picked.push(v.shift()); }
  } else {
    const cap = task === "rw" && lib.length > 1 ? 3 : Infinity, cnt = {};
    for (const i of order) {
      const p = ALL[i].P.pid;
      if ((cnt[p] || 0) >= cap) continue;
      cnt[p] = (cnt[p] || 0) + 1;
      picked.push(i);
      if (picked.length >= k) break;
    }
  }
  const qt = [...new Set(toks(q))];
  const hits = picked.map((i, r) => ({ r, P: ALL[i].P, c: ALL[i].c, bm: bm[i], cov: coverage(qt, STEMS[i]) }));
  const best = Math.max(0, ...hits.map(h => h.cov));
  const conf = qt.length ? 0.5 * coverage(qt, LIBSTEMS) + 0.5 * best : 0;
  return { hits, papers, secs, conf };
}

/* ---------------- citations (citations.py, verifier.py) ---------------- */
const BRACKET = /\[([^\[\]]{1,300})\]/g;
const SECTIONS = ["Abstract", "Introduction", "Related Work", "Method", "Results", "Discussion", "Conclusion", "Appendix", "Body"];
const SYN = Object.fromEntries(SECTIONS.map(s => [s.toLowerCase(), s]));
Object.assign(SYN, { methods: "Method", methodology: "Method", approach: "Method", model: "Method", experiments: "Results", experiment: "Results", evaluation: "Results", result: "Results", "related works": "Related Work", background: "Related Work", conclusions: "Conclusion", limitations: "Discussion", limitation: "Discussion", intro: "Introduction", appendices: "Appendix" });
const normSec = s => { s = s.trim().replace(/\.$/, "").toLowerCase(); return SYN[s] || titleCase(s); };
function normId(s) {
  s = s.trim().replace(/^arxiv:\s*/i, "").replace(/v\d+$/, "");
  const lo = s.toLowerCase();
  const P = lib.find(P => P.pid.toLowerCase() === lo || (P.arxiv && P.arxiv === s) || P.short.toLowerCase() === lo);
  return P ? P.pid : s;
}
function items(body) {
  const out = [];
  for (const part of body.split(";")) {
    const m = part.match(/^\s*([^,]{1,80}?)\s*,\s*([A-Za-z][A-Za-z .\-]{1,40}?)\s*$/);
    if (m) out.push([normId(m[1]), normSec(m[2])]);
  }
  return out;
}
const citeLike = body => /\d{4}\.\d{4,5}|excerpt|^\s*\d{1,2}\s*$/i.test(body) || lib.some(P => body.includes(P.pid));
const cites = t => [...t.matchAll(BRACKET)].flatMap(m => items(m[1]));
const strip = t => t.replace(BRACKET, (m, b) => (items(b).length || citeLike(b)) ? "" : m).replace(/\s+([.,;:])/g, "$1").trim();
const normPlace = t => t.replace(/([.!?])\s*((?:\[[^\[\]]+,[^\[\]]+\]\s*)+)/g, (m, p, c) => ` ${c.trim()}${p} `).trim();
function attribute(sentence, hits) {
  const cw = content(strip(sentence));
  if (cw.size < 4) return null;
  let best = null, br = 0;
  for (const h of hits) {
    const cs = content(h.c.text);
    const r = [...cw].filter(w => cs.has(w)).length / cw.size;
    if (r > br) { br = r; best = [h.P.pid, h.c.section]; }
  }
  return br >= 0.6 ? best : null;
}
function enforce(ans, hits) {
  ans = ans.replace(/\*\*|__/g, "").replace(/^\s*[-*•]\s+/gm, "").trim();
  if (isRefusal(ans)) return { text: FALLBACK, reason: "model_refusal" };
  const allowed = new Set(hits.map(h => h.P.pid + "|" + h.c.section));
  const kept = [];
  let repaired = 0;
  for (const s of splitSentences(normPlace(ans))) {
    const cleaned = s.replace(BRACKET, (m, body) => {
      const its = items(body);
      if (!its.length && !citeLike(body)) return m;
      const good = its.filter(([p, sec]) => allowed.has(p + "|" + sec));
      return good.length ? `[${good.map(([p, sec]) => `${p}, ${sec}`).join("; ")}]` : "";
    }).replace(/\s+([.,;:])/g, "$1").trim();
    if (cites(cleaned).length) kept.push(cleaned);
    else if (words(strip(cleaned)) >= 3) {
      const tag = attribute(cleaned, hits);
      if (tag) {
        const end = /[.!?]$/.test(cleaned) ? cleaned.slice(-1) : ".";
        kept.push(`${cleaned.replace(/[.!?]+$/, "").trim()} [${tag[0]}, ${tag[1]}]${end}`);
        repaired++;
      }
    }
  }
  if (!kept.length) return { text: FALLBACK, reason: "no_valid_citations" };
  return { text: kept.join(" "), reason: repaired ? "repaired" : null, repaired };
}
function verify(text, hits) {
  return splitSentences(normPlace(text)).filter(s => words(strip(s)) >= 3).map(s => {
    const cited = cites(s), claim = strip(s), cw = content(claim), cn = nums(claim);
    const per = hits.map(h => {
      const cs = content(h.c.text), hn = nums(h.c.text);
      const lex = cw.size ? [...cw].filter(w => cs.has(w)).length / cw.size : 0;
      const numsOk = [...cn].every(n => hn.has(n));
      return { lex, numsOk, ok: lex >= 0.6 && numsOk };
    });
    const ci = hits.map((_, i) => i).filter(i => cited.some(([p, sec]) => hits[i].P.pid === p && hits[i].c.section === sec));
    const ok = ci.some(i => per[i].ok);
    const cp = new Set(ci.map(i => hits[i].P.pid));
    const other = hits.some((h, i) => per[i].ok && !cp.has(h.P.pid));
    return { claim, cited, ok, lex: Math.max(0, ...ci.map(i => per[i].lex)), numsOk: ci.some(i => per[i].numsOk), conflation: ci.length > 0 && !ok && other };
  });
}

