/* ---------------- PDF reader: loaded on demand, robust to page loaders ---------------- */
const PDFJS = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/";
const loadScript = src => new Promise((res, rej) => {
  const s = document.createElement("script");
  s.src = src;
  s.onload = res;
  s.onerror = () => rej(new Error("couldn't load the PDF reader; check your connection and try again"));
  document.head.append(s);
});
let pdfP = null;
function pdfLib() {
  return pdfP ??= (async () => {
    const amd = window.define;
    let hid = false;
    try { if (typeof amd === "function") { window.define = undefined; hid = true; } } catch {}
    try {
      await loadScript(PDFJS + "pdf.min.js");
      const lib = window.pdfjsLib || window["pdfjs-dist/build/pdf"];
      if (!lib?.getDocument) throw new Error("the PDF reader loaded but didn't start");
      lib.GlobalWorkerOptions.workerSrc = PDFJS + "pdf.worker.min.js";
      try { await loadScript(PDFJS + "pdf.worker.min.js"); } catch {}
      return lib;
    } finally { if (hid) window.define = amd; }
  })().catch(e => { pdfP = null; throw e; });
}

/* ---------------- 3D paper galaxy ---------------- */
const G = (() => {
  const noop = { setLibrary() {}, highlight() {}, thinking() {}, focus() {} };
  if (!window.THREE) return noop;
  let renderer;
  try { renderer = new THREE.WebGLRenderer({ canvas: $("#bg"), antialias: true, alpha: true }); } catch { return noop; }
  const pr = Math.min(2, window.devicePixelRatio || 1);
  renderer.setPixelRatio(pr);
  renderer.setClearColor(0x000000, 0);
  const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(55, 1, 0.1, 400), world = new THREE.Group();
  scene.add(world);
  cam.position.set(0, 3, 30);
  const VS = `attribute float aSize; attribute float aAlpha; attribute vec3 aColor; varying vec3 vC; varying float vA; uniform float uPR;
    void main(){ vC=aColor; vA=aAlpha; vec4 mv=modelViewMatrix*vec4(position,1.0); gl_Position=projectionMatrix*mv; gl_PointSize=aSize*uPR*(60.0/-mv.z); }`;
  const FS = `varying vec3 vC; varying float vA; void main(){ float d=length(gl_PointCoord-0.5); float a=smoothstep(0.5,0.0,d); gl_FragColor=vec4(vC,a*a*vA); }`;
  const cloud = n => {
    const g = new THREE.BufferGeometry(), P = new Float32Array(n * 3), C = new Float32Array(n * 3), S = new Float32Array(n), A = new Float32Array(n);
    g.setAttribute("position", new THREE.BufferAttribute(P, 3));
    g.setAttribute("aColor", new THREE.BufferAttribute(C, 3));
    g.setAttribute("aSize", new THREE.BufferAttribute(S, 1));
    g.setAttribute("aAlpha", new THREE.BufferAttribute(A, 1));
    const m = new THREE.ShaderMaterial({ uniforms: { uPR: { value: pr } }, vertexShader: VS, fragmentShader: FS, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending });
    return { g, P, C, S, A, pts: new THREE.Points(g, m) };
  };
  const rng = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const hash = s => { let h = 2166136261; for (const ch of s) h = Math.imul(h ^ ch.charCodeAt(0), 16777619); return h >>> 0; };
  const SKY = [0.56, 0.83, 1], PINK = [1, 0.36, 0.54], WHITE = [1, 1, 1];

  const r0 = rng(11), ND = 2200, dust = cloud(ND);
  for (let i = 0; i < ND; i++) {
    const r = 12 + r0() * 60, th = r0() * Math.PI * 2, ph = Math.acos(2 * r0() - 1);
    dust.P.set([r * Math.sin(ph) * Math.cos(th), r * Math.cos(ph) * 0.55, r * Math.sin(ph) * Math.sin(th)], i * 3);
    dust.C.set(r0() < 0.12 ? PINK : r0() < 0.5 ? WHITE : SKY, i * 3);
    dust.S[i] = 0.8 + r0() * 2.2;
    dust.A[i] = 0.12 + r0() * 0.4;
  }
  scene.add(dust.pts);
  const core = cloud(3);
  core.C.set([...PINK, ...WHITE, ...SKY]);
  core.S.set([30, 10, 60]);
  core.A.set([0.5, 0.95, 0.1]);
  world.add(core.pts);

  let pc = null, base = null, tgt = null, form = null, beams = null, beamT = 0, think = false, idxOf = new Map(), anchors = [];
  const posOf = new Map(), labelsEl = $("#labels");
  function setBeams(points) {
    if (beams) { world.remove(beams); beams.geometry.dispose(); beams = null; }
    if (!points.length) return;
    const arr = new Float32Array(points.length * 6);
    points.forEach((p, i) => arr.set([0, 0, 0, p[0], p[1], p[2]], i * 6));
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(arr, 3));
    beams = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0xff5c8a, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }));
    world.add(beams);
    beamT = performance.now();
  }
  let lastPapers = [];
  function setLibrary(papers) {
    lastPapers = papers;
    const HALO = 110, n = papers.reduce((a, P) => a + P.chunks.length + HALO, 0);
    if (pc) { world.remove(pc.pts); pc.g.dispose(); pc = null; }
    labelsEl.innerHTML = "";
    anchors = [];
    idxOf = new Map();
    setBeams([]);
    if (!n) return;
    pc = cloud(n);
    const from = new Float32Array(n * 3);
    tgt = new Float32Array(n * 3);
    let k = 0;
    const N = papers.length;
    papers.forEach((P, pi) => {
      const rr = rng(hash(P.pid)), ang = (pi / N) * Math.PI * 2, R = ringR();
      const c = [Math.cos(ang) * R, N > 1 ? (pi % 2 ? 1.6 : -1.6) : -0.6, Math.sin(ang) * R];
      const tilt = rr() * 0.9 - 0.45, arm = rr() * Math.PI * 2, ct = Math.cos(tilt), st = Math.sin(tilt), m = P.chunks.length;
      P.chunks.forEach((ch, j) => {
        const t = m > 1 ? j / (m - 1) : 0, a = arm + t * Math.PI * 3.2 + (j % 2) * Math.PI, rad = 0.5 + 4.4 * Math.sqrt(t);
        const x = Math.cos(a) * rad + (rr() - 0.5) * 0.5, z = Math.sin(a) * rad + (rr() - 0.5) * 0.5, y = (rr() - 0.5) * 0.5;
        const p = [c[0] + x, c[1] + y * ct - z * st, c[2] + y * st + z * ct];
        tgt.set(p, k * 3);
        from.set(posOf.get(ch.cid) || [c[0] + (rr() - 0.5) * 50, c[1] + (rr() - 0.5) * 30, c[2] + (rr() - 0.5) * 50], k * 3);
        posOf.set(ch.cid, p);
        const w = 1 - t;
        pc.C.set([SKY[0] + (1 - SKY[0]) * w * 0.6, SKY[1] + (1 - SKY[1]) * w * 0.6, 1], k * 3);
        pc.S[k] = 5 + w * 3;
        pc.A[k] = 0.95;
        idxOf.set(ch.cid, k++);
      });
      for (let h = 0; h < HALO; h++) {
        const g = () => (rr() + rr() + rr() - 1.5) * 1.6, p = [c[0] + g() * 2.6, c[1] + g() * 0.9, c[2] + g() * 2.6], key = "h" + P.pid + h;
        tgt.set(p, k * 3);
        from.set(posOf.get(key) || [p[0] * 3, p[1] * 3, p[2] * 3], k * 3);
        posOf.set(key, p);
        pc.C.set(rr() < 0.2 ? PINK : SKY, k * 3);
        pc.S[k] = 1.2 + rr() * 2;
        pc.A[k++] = 0.16 + rr() * 0.25;
      }
      const el = document.createElement("div");
      el.textContent = P.short;
      labelsEl.append(el);
      anchors.push({ el, v: new THREE.Vector3(c[0], c[1] + 4.8, c[2]) });
    });
    pc.P.set(from);
    base = { C: pc.C.slice(), S: pc.S.slice(), A: pc.A.slice() };
    form = { from, t0: reduced ? -1e9 : performance.now(), done: false };
    world.add(pc.pts);
  }
  function highlight(hits) {
    if (!pc) return;
    pc.C.set(base.C); pc.S.set(base.S); pc.A.set(base.A);
    const pts = [], on = new Set();
    for (const h of hits || []) {
      const i = idxOf.get(h.c.cid);
      if (i == null) continue;
      on.add(i);
      pc.C.set(PINK, i * 3);
      pc.S[i] = 16 - h.r;
      pc.A[i] = 1;
      pts.push([tgt[i * 3], tgt[i * 3 + 1], tgt[i * 3 + 2]]);
    }
    if (on.size) for (let i = 0; i < pc.A.length; i++) if (!on.has(i)) pc.A[i] = base.A[i] * 0.5;
    pc.g.attributes.aColor.needsUpdate = pc.g.attributes.aSize.needsUpdate = pc.g.attributes.aAlpha.needsUpdate = true;
    setBeams(pts);
  }
  function focus(cids) {
    if (!pc) return;
    for (const cid of cids) {
      const i = idxOf.get(cid);
      if (i == null) continue;
      pc.C.set(WHITE, i * 3);
      pc.S[i] = 26;
      setTimeout(() => { if (!pc) return; pc.C.set(PINK, i * 3); pc.S[i] = 15; pc.g.attributes.aColor.needsUpdate = pc.g.attributes.aSize.needsUpdate = true; }, 900);
    }
    pc.g.attributes.aColor.needsUpdate = pc.g.attributes.aSize.needsUpdate = true;
  }
  let mx = 0, my = 0, W = 1, H = 1, last = performance.now();
  addEventListener("pointermove", e => { mx = e.clientX / innerWidth - 0.5; my = e.clientY / innerHeight - 0.5; }, { passive: true });
  const ringR = () => Math.max(8, Math.min(22, cam.position.z * Math.tan(cam.fov * Math.PI / 360) * cam.aspect * 0.72));
  let rT = 0;
  const resize = () => {
    W = innerWidth; H = innerHeight; renderer.setSize(W, H, false); cam.aspect = W / H; cam.fov = W < 700 ? 72 : 55; cam.updateProjectionMatrix();
    clearTimeout(rT); rT = setTimeout(() => { if (lastPapers.length) setLibrary(lastPapers); }, 300);
  };
  addEventListener("resize", resize);
  resize();
  const v = new THREE.Vector3();
  function frame(now) {
    requestAnimationFrame(frame);
    if (document.hidden) return;
    const dt = Math.min(50, now - last);
    last = now;
    if (!reduced) { world.rotation.y += dt * 0.00009; dust.pts.rotation.y -= dt * 0.00002; }
    cam.position.x += (mx * 7 - cam.position.x) * 0.04;
    cam.position.y += (3 - my * 5 - cam.position.y) * 0.04;
    cam.lookAt(0, 0, 0);
    const pulse = Math.sin(now * (think ? 0.012 : 0.0025));
    core.S[0] = 30 + pulse * (think ? 14 : 5);
    core.S[2] = 60 + pulse * 12;
    core.g.attributes.aSize.needsUpdate = true;
    if (pc && form && !form.done) {
      const k = Math.min(1, (now - form.t0) / 1800), e = 1 - Math.pow(1 - k, 3);
      for (let i = 0; i < tgt.length; i++) pc.P[i] = form.from[i] + (tgt[i] - form.from[i]) * e;
      pc.g.attributes.position.needsUpdate = true;
      if (k >= 1) form.done = true;
    }
    if (beams) beams.material.opacity = Math.min(0.6, (now - beamT) / 900) * (0.75 + 0.25 * Math.sin(now * 0.004));
    world.updateMatrixWorld();
    for (const a of anchors) {
      v.copy(a.v).applyMatrix4(world.matrixWorld).project(cam);
      a.el.style.opacity = v.z < 1 ? 1 : 0;
      a.el.style.transform = `translate(${(v.x * 0.5 + 0.5) * W}px,${(-v.y * 0.5 + 0.5) * H}px) translate(-50%,-100%)`;
    }
    renderer.render(scene, cam);
  }
  requestAnimationFrame(frame);
  return { setLibrary, highlight, thinking: b => { think = b; }, focus };
})();

/* ---------------- cursor ---------------- */
if (matchMedia("(pointer: fine)").matches && !reduced) {
  const dot = $("#cdot"), ring = $("#cring");
  document.documentElement.classList.add("cc");
  let x = -100, y = -100, rx = -100, ry = -100;
  addEventListener("pointermove", e => {
    if (e.pointerType !== "mouse") return;
    x = e.clientX; y = e.clientY;
    dot.style.transform = `translate(${x}px,${y}px)`;
    dot.style.opacity = ring.style.opacity = 1;
    const t = e.target.closest?.("button,a,.cite,.drop,textarea,input");
    const txt = !!t && t.matches("textarea,input");
    ring.classList.toggle("text", txt);
    ring.classList.toggle("hover", !!t && !txt);
  }, { passive: true });
  document.documentElement.addEventListener("pointerleave", () => { dot.style.opacity = ring.style.opacity = 0; });
  addEventListener("pointerdown", e => {
    ring.classList.add("down");
    const r = document.createElement("i");
    r.className = "ripple";
    r.style.left = e.clientX + "px";
    r.style.top = e.clientY + "px";
    document.body.append(r);
    setTimeout(() => r.remove(), 650);
  });
  addEventListener("pointerup", () => ring.classList.remove("down"));
  (function loop() { rx += (x - rx) * 0.2; ry += (y - ry) * 0.2; ring.style.transform = `translate(${rx}px,${ry}px)`; requestAnimationFrame(loop); })();
}

/* ---------------- papers ---------------- */
const byId = pid => lib.find(P => P.pid === pid);
const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
const mode = () => $("#mode").getAttribute("aria-pressed") === "true" ? "rw" : "qa";
const pending = [];
let pendN = 0, busy = false, ctrl = null, sampler;
function renderPapers(libChanged) {
  const has = lib.length > 0;
  $("#drop").hidden = has;
  const box = $("#papers");
  box.hidden = !has && !pending.length;
  box.innerHTML = lib.map(P => `<span class="pchip" data-pid="${esc(P.pid)}"><button type="button" class="pname" title="${esc(P.title)} · ${plural(P.chunks.length, "passage")} · double-click to rename">${esc(P.short)}</button><button type="button" class="px" aria-label="Remove ${esc(P.short)}">×</button></span>`).join("")
    + pending.map(p => p.err
      ? `<span class="pchip err" data-pend="${p.id}">${esc(p.name)}: ${esc(p.err)}<button type="button" class="px" aria-label="Dismiss">×</button></span>`
      : `<span class="pchip busy" data-pend="${p.id}"><i class="spin"></i><span>${esc(p.name)} · ${esc(p.msg)}</span></span>`).join("")
    + (has || pending.length ? `<button type="button" class="add" data-upload>+ Add PDF</button>` : "");
  $("#q").placeholder = has ? (mode() === "rw" ? "Topic for a related-work paragraph…" : "Ask anything about your papers…") : "Add a paper first";
  $("#go").disabled = !has && !busy;
  renderSugg();
  if (libChanged) G.setLibrary(lib);
}
function renderSugg() {
  if (!lib.length) { $("#sugg").innerHTML = ""; return; }
  const a = lib[0].short, b = lib[1]?.short;
  const ex = mode() === "rw"
    ? [b ? `${a} and ${b}` : `${a} and related approaches`]
    : [`What problem does ${a} solve?`, b ? `How does ${a} differ from ${b}?` : `What are the limitations of ${a}?`];
  $("#sugg").innerHTML = ex.map(q => `<button type="button" data-q="${esc(q)}">${esc(q)}</button>`).join("");
}
async function addFiles(files) {
  const items = files.map(f => ({ f, id: ++pendN, name: f.name.replace(/\.pdf$/i, "").slice(0, 40), msg: "waiting" }));
  pending.push(...items);
  renderPapers(false);
  for (const it of items) {
    if (!/\.pdf$/i.test(it.f.name) && it.f.type !== "application/pdf") { it.err = "not a PDF"; renderPapers(false); continue; }
    try {
      const P = await ingest(it.f, t => {
        it.msg = t.replace(/^Reading page/, "page");
        const el = document.querySelector(`[data-pend="${it.id}"] span`);
        if (el) el.textContent = `${it.name} · ${it.msg}`;
      });
      if (lib.some(x => x.pid === P.pid)) { it.err = "already added"; renderPapers(false); continue; }
      pending.splice(pending.indexOf(it), 1);
      lib.push(P);
      try { await DB.put(P); } catch {}
      rebuild();
      renderPapers(true);
    } catch (e) {
      it.err = e?.message || "couldn't read this PDF";
      renderPapers(false);
    }
  }
}
const fileIn = $("#file");
fileIn.addEventListener("change", () => { const fs = [...fileIn.files]; fileIn.value = ""; if (fs.length) addFiles(fs); });
document.addEventListener("click", e => { if (e.target.closest("[data-upload]")) fileIn.click(); });
document.addEventListener("dragover", e => { if ([...(e.dataTransfer?.types || [])].includes("Files")) { e.preventDefault(); document.body.classList.add("over"); } });
document.addEventListener("dragleave", e => { if (!e.relatedTarget) document.body.classList.remove("over"); });
document.addEventListener("drop", e => {
  document.body.classList.remove("over");
  const fs = [...(e.dataTransfer?.files || [])];
  if (fs.length) { e.preventDefault(); addFiles(fs); }
});
document.addEventListener("paste", e => {
  const fs = [...(e.clipboardData?.files || [])];
  if (fs.length) { e.preventDefault(); addFiles(fs); }
});
$("#papers").addEventListener("click", async e => {
  const x = e.target.closest(".px");
  if (x) {
    const chip = x.closest(".pchip");
    if (chip.dataset.pend) { pending.splice(pending.findIndex(p => String(p.id) === chip.dataset.pend), 1); renderPapers(false); return; }
    const pid = chip.dataset.pid;
    lib = lib.filter(P => P.pid !== pid);
    try { await DB.del(pid); } catch {}
    rebuild();
    renderPapers(true);
    return;
  }
});
$("#papers").addEventListener("dblclick", e => {
  const nm = e.target.closest(".pname");
  if (!nm) return;
  const P = byId(nm.closest(".pchip").dataset.pid), inp = document.createElement("input");
  inp.value = P.short;
  inp.setAttribute("aria-label", "Short name for " + P.title);
  nm.replaceWith(inp);
  inp.focus();
  inp.select();
  let fin = false;
  const done = async ok => {
    if (fin) return;
    fin = true;
    const v = inp.value.trim().slice(0, 40);
    if (ok && v && v !== P.short) { P.short = v; try { await DB.put(P); } catch {} rebuild(); renderPapers(true); }
    else renderPapers(false);
  };
  inp.addEventListener("keydown", ev => { if (ev.key === "Enter") { ev.preventDefault(); done(true); } else if (ev.key === "Escape") done(false); });
  inp.addEventListener("blur", () => done(true));
});

/* ---------------- asking ---------------- */
const chip = ([pid, sec]) => { const P = byId(pid); return `<button type="button" class="cite" data-k="${esc(pid + "|" + sec)}" title="[${esc(pid)}, ${esc(sec)}]">${esc(P ? P.short : pid)} · ${esc(sec)}</button>`; };
function rich(text) {
  let out = "", last = 0;
  for (const m of text.matchAll(BRACKET)) {
    out += esc(text.slice(last, m.index));
    const its = items(m[1]);
    out += its.length ? its.map(chip).join("") : esc(m[0]);
    last = m.index + m[0].length;
  }
  return out + esc(text.slice(last));
}
async function getSampler() {
  if (sampler) return sampler;
  try { sampler = (await window.claude?.use?.("sample")) || null; } catch { sampler = null; }
  return sampler;
}
function setBusy(b) {
  busy = b;
  const g = $("#go");
  g.classList.toggle("stop", b);
  g.querySelector("span").textContent = b ? "Stop" : "Ask";
  g.setAttribute("aria-label", b ? "Stop" : "Ask");
  g.disabled = !b && !lib.length;
  G.thinking(b);
}
const pipe = (node, s, state, title) => { const li = node.querySelector(`.pipe [data-s="${s}"]`); li.className = state; if (title) li.title = title; };
function refuse(node, text, why) {
  const at = node.querySelector(".atext");
  at.className = "atext refused";
  at.textContent = text;
  node.querySelector(".anote").textContent = why;
}
function renderSources(node, hits) {
  node.querySelector(".ev").innerHTML = hits.map(h => `<li class="evi" data-k="${esc(h.P.pid + "|" + h.c.section)}" data-c="${esc(h.c.cid)}"><div class="eh"><b>${h.r + 1}</b><code>${esc(h.P.short)} · ${esc(h.c.section)}</code><span>${esc(h.c.raw)} · p. ${h.c.p0}${h.c.p1 > h.c.p0 ? "–" + h.c.p1 : ""}</span></div><p>${esc(h.c.text)}</p><button type="button" class="more" aria-expanded="false">Show more</button></li>`).join("");
  const b = node.querySelector(".tsrc");
  b.hidden = !hits.length;
  b.querySelector("b").textContent = hits.length;
}
async function ask(q, task) {
  if (!q || !lib.length || busy) return;
  const node = $("#tpl").content.firstElementChild.cloneNode(true);
  node.querySelector(".you").textContent = (task === "rw" ? "Related work: " : "") + q;
  $("#thread").append(node);
  document.body.classList.add("chat");
  node.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "start" });
  const at = node.querySelector(".atext"), note = node.querySelector(".anote");
  const { hits, papers, conf } = search(q, task === "rw" ? 8 : 5, task);
  node._hits = hits;
  pipe(node, "search", "done", papers.length ? "Searched only " + papers.map(p => byId(p).short).join(" + ") : "Searched all papers");
  G.highlight(hits);
  renderSources(node, hits);
  const pass = conf >= TAU && hits.length > 0;
  pipe(node, "check", pass ? "done" : "stop", `Evidence score ${conf.toFixed(2)}, needs ${TAU.toFixed(2)}`);
  if (!pass) {
    refuse(node, FALLBACK, "Your papers don't seem to cover this, so no answer was written.");
    node.querySelector(".tsrc").hidden = true;
    pipe(node, "write", "stop"); pipe(node, "verify", "stop");
    return;
  }
  pipe(node, "write", "run");
  at.textContent = "Writing…";
  const s = await getSampler();
  if (!s) return quoted(node, q, hits, task, "The most relevant sentences, quoted directly from your papers.");
  const ex = `[${hits[0].P.pid}, ${hits[0].c.section}]`;
  const ctx = hits.map((h, i) => `Excerpt ${i + 1} [${h.P.pid}, ${h.c.section}]\nPaper: ${h.P.title} (${h.P.short}${h.P.year ? ", " + h.P.year : ""}) | ${h.c.raw}\n${h.c.text}`).join("\n\n");
  const prompt = SYSTEM.replace("{ex}", ex) + "\n\nContext excerpts:\n\n" + ctx + "\n\n" + TASKS[task].replace("{q}", q) + "\n" + REMINDER.replace("{ex}", ex);
  setBusy(true);
  ctrl = new AbortController();
  let raw = "";
  try {
    const res = await s(prompt, { modelTier: "default", signal: ctrl.signal, onText: ({ text }) => { raw = text; at.className = "atext draft"; at.textContent = text; } });
    raw = res.text || raw;
  } catch (e) {
    setBusy(false);
    if (e?.name === "AbortError" || ctrl.signal.aborted) {
      refuse(node, "Stopped.", "");
      pipe(node, "write", "stop"); pipe(node, "verify", "stop");
      return;
    }
    console.warn("[copilot] Claude call failed", e);
    return quoted(node, q, hits, task, e?.code === "not_granted"
      ? "Claude access wasn't allowed for this page, so these sentences are quoted from your papers."
      : e?.code === "rate_limited"
        ? "Claude is busy right now, so these sentences are quoted from your papers. Ask again in a minute for a written answer."
        : "Claude couldn't answer this time, so these sentences are quoted from your papers.");
  }
  setBusy(false);
  const fin = enforce(raw, hits);
  if (fin.text === FALLBACK) {
    refuse(node, FALLBACK, fin.reason === "model_refusal" ? "The sources were read, but none of them answers this." : "The draft had no citation to a found source, so it was withheld.");
    pipe(node, "write", "stop", fin.reason); pipe(node, "verify", "stop");
    return;
  }
  pipe(node, "write", "done");
  showAnswer(node, fin.text, hits, fin.reason === "repaired" ? `${plural(fin.repaired, "sentence")} had no citation, so its supporting source was added.` : "");
}
function showAnswer(node, text, hits, why) {
  const at = node.querySelector(".atext");
  node._text = text;
  node.querySelector(".tcopy").hidden = false;
  at.className = "atext";
  at.innerHTML = rich(text);
  node.querySelector(".anote").textContent = why || "";
  const rows = verify(text, hits), okN = rows.filter(r => r.ok).length;
  node.querySelector(".chk tbody").innerHTML = rows.map(r => `<tr><td>${esc(r.claim)}</td><td>${r.cited.map(chip).join(" ")}</td><td class="n">${Math.round(r.lex * 100)}%${r.numsOk ? "" : " · number missing"}</td><td>${r.ok ? '<span class="ok">Supported</span>' : r.conflation ? '<span class="warn">Other paper?</span>' : '<span class="warn">Not matched</span>'}</td></tr>`).join("");
  const cb = node.querySelector(".tchk");
  cb.hidden = !rows.length;
  cb.querySelector("b").textContent = `${okN}/${rows.length}`;
  pipe(node, "verify", okN === rows.length ? "done" : "warn", `${okN} of ${plural(rows.length, "claim")} matched word-for-word; open Citation check to see which`);
}
/* Without Claude: answer with the most relevant whole sentences from the found passages, each cited. */
function quoteAnswer(q, hits, task) {
  const qs = content(q), multi = new Set(hits.map(h => h.P.pid)).size > 1;
  const cands = [];
  hits.forEach((h, hi) => splitSentences(h.c.text).forEach((raw, si) => {
    const s = raw.replace(/\s*\[[^\[\]]{0,60}\]/g, "").replace(/\s+/g, " ").trim();
    if (!/^["'(]?[A-Z0-9]/.test(s) || !/[.!]["')]?$/.test(s)) return;
    if (/^(?:[A-H]|\d{1,2})(?:\.\d{1,2})+\s|^\d{1,2}\s+[A-Z]|\b(?:Table|Figure|Fig\.)\s*\d+\s*:/.test(s)) return;
    const letters = s.replace(/[^A-Za-z]/g, ""), caps = s.replace(/[^A-Z]/g, "").length;
    if (letters.length < 0.65 * s.replace(/\s/g, "").length || caps > 0.3 * letters.length) return;
    const w = words(s);
    if (w < 7 || w > 55) return;
    const cs = content(s);
    let ov = 0;
    for (const t of qs) if (cs.has(t)) ov++;
    if (ov) cands.push({ s, h, hi, si, score: ov / Math.sqrt(qs.size || 1) - hi * 0.06 - Math.max(0, w - 35) * 0.01 - (h.c.section === "Appendix" ? 0.2 : 0) });
  }));
  cands.sort((a, b) => b.score - a.score);
  const n = task === "rw" ? 5 : multi ? 4 : 3, cap = multi ? 2 : 3, per = {}, seen = new Set(), out = [];
  for (const c of cands) {
    if (out.length >= n) break;
    const k = c.s.slice(0, 50).toLowerCase();
    if (seen.has(k) || (per[c.h.P.pid] || 0) >= cap) continue;
    seen.add(k);
    per[c.h.P.pid] = (per[c.h.P.pid] || 0) + 1;
    out.push(c);
  }
  out.sort((a, b) => a.hi - b.hi || a.si - b.si);
  return out.map(c => c.s.replace(/([.!?])(["')]?)$/, ` [${c.h.P.pid}, ${c.h.c.section}]$1$2`)).join(" ");
}
function quoted(node, q, hits, task, why) {
  const text = quoteAnswer(q, hits, task);
  if (!text) {
    refuse(node, FALLBACK, "No single sentence in the sources answers this directly. Open Sources to read them.");
    pipe(node, "write", "stop"); pipe(node, "verify", "stop");
    return;
  }
  const w = node.querySelector('.pipe [data-s="write"]');
  w.textContent = "Quote";
  pipe(node, "write", "done", "Quoted from the sources");
  showAnswer(node, text, hits, why);
}

/* ---------------- events ---------------- */
const qEl = $("#q");
const grow = () => { qEl.style.height = "auto"; qEl.style.height = Math.min(160, qEl.scrollHeight) + "px"; };
qEl.addEventListener("input", grow);
qEl.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("#askf").requestSubmit(); } });
$("#askf").addEventListener("submit", e => {
  e.preventDefault();
  if (busy) { ctrl?.abort(); return; }
  const q = qEl.value.trim();
  if (!q || !lib.length) return;
  qEl.value = "";
  grow();
  ask(q, mode());
});
$("#mode").addEventListener("click", () => {
  const b = $("#mode");
  b.setAttribute("aria-pressed", String(b.getAttribute("aria-pressed") !== "true"));
  renderPapers(false);
  qEl.focus();
});
$("#sugg").addEventListener("click", e => {
  const b = e.target.closest("button");
  if (b && !busy) ask(b.dataset.q, mode());
});
const thread = $("#thread");
let shown = null;
thread.addEventListener("mouseover", e => {
  const t = e.target.closest(".turn");
  if (t && t !== shown && t._hits) { shown = t; G.highlight(t._hits); }
});
thread.addEventListener("click", async e => {
  const turn = e.target.closest(".turn");
  if (!turn) return;
  const toggle = (btn, panel) => { const open = panel.hidden; panel.hidden = !open; btn.setAttribute("aria-expanded", open); };
  const c = e.target.closest(".cite");
  if (c) {
    const ev = turn.querySelector(".ev");
    ev.hidden = false;
    turn.querySelector(".tsrc").setAttribute("aria-expanded", "true");
    turn.querySelectorAll(".cite.on,.evi.on").forEach(x => x.classList.remove("on"));
    turn.querySelectorAll(`.cite[data-k="${CSS.escape(c.dataset.k)}"]`).forEach(x => x.classList.add("on"));
    const evs = [...turn.querySelectorAll(`.evi[data-k="${CSS.escape(c.dataset.k)}"]`)];
    evs.forEach(x => x.classList.add("on"));
    G.focus(evs.map(x => x.dataset.c));
    evs[0]?.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "center" });
    return;
  }
  if (e.target.closest(".tsrc")) return toggle(e.target.closest(".tsrc"), turn.querySelector(".ev"));
  if (e.target.closest(".tchk")) return toggle(e.target.closest(".tchk"), turn.querySelector(".chk"));
  const m = e.target.closest(".more");
  if (m) { const li = m.closest(".evi"), open = li.classList.toggle("open"); m.textContent = open ? "Show less" : "Show more"; m.setAttribute("aria-expanded", open); return; }
  const cp = e.target.closest(".tcopy");
  if (cp) {
    try { await navigator.clipboard.writeText(turn._text || turn.querySelector(".atext").textContent); cp.textContent = "Copied"; }
    catch { cp.textContent = "Select the text to copy"; }
    setTimeout(() => { cp.textContent = "Copy"; }, 1800);
  }
});

renderPapers(true);
DB.all().then(ps => { if (ps?.length) { lib = ps.sort((a, b) => a.added - b.added); rebuild(); renderPapers(true); } }).catch(() => {});
setTimeout(() => pdfLib().catch(() => {}), 1200);
