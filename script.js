// ====== EDIT THESE LINKS ======
const LINKS = [
  ["💻", "GitHub Repository", "https://github.com/itzsaad54/TweetsenseAI"],
  ["📄", "Project Report (Word)", "docs/TweetSenseAI_Report.docx"],
  ["📊", "Presentation (PPT)", "docs/TweetSenseAI_Presentation.pptx"],
  ["▶️", "YouTube Video", "https://www.youtube.com/shorts/6LB_uYwg8kw"],
  ["💼", "LinkedIn Post", "#"],
  ["🐾", "Part A · Cat vs Dog", "https://pawprint-cat-dog-ai.vercel.app/"]
];
const YOUTUBE_ID = "6LB_uYwg8kw"; // video id; embedded under the links ("" to hide)
const YOUTUBE_SHORT = true;        // true = vertical YouTube Short, false = normal 16:9 video
const EXAMPLES = [
  ["😍 Positive", "I love Pakistan cricket team! What a brilliant win, so proud"],
  ["😡 Negative", "Worst customer service ever. Waited two hours and nobody helped me. So disappointed"],
  ["😐 Neutral", "Government to announce budget on Tuesday, officials said"]
];
const BULK_SAMPLE = [
  "I love Pakistan cricket team!",
  "This phone is amazing, best purchase I have made this year",
  "I hate this, this is terrible and awful",
  "Worst customer service ever. Waited two hours and nobody helped me. So disappointed",
  "Government to announce budget on Tuesday, officials said",
  "Johnson says the team will play on Saturday at the stadium",
  "Can't wait for the weekend, going to be fun with friends"
].join("\n");
const PHRASES = ["Tweets in, <b>mood out</b>.", "A <b>Bidirectional LSTM</b> reads every tweet both ways.", "<b>Negative · Neutral · Positive</b> in milliseconds.", "Predictions run <b>live in your browser</b>."];
const CLS = ["neg", "neu", "pos"], EMO = ["😞", "😐", "😊"];
const $ = id => document.getElementById(id);
const esc = s => s.replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 1) => (x * 100).toFixed(d) + "%";
let W = {}, VOCAB, MJ, METRICS, READY = false;

/* ---------- text -> token ids (mirrors the Python app + Keras Tokenizer exactly) ---------- */
function clean(t) {
  return String(t).toLowerCase()
    .replace(/http\S+|www\S+/g, "")
    .replace(/@\w+|#\w+/g, "")
    .replace(/[^a-z\s]/g, "")
    .replace(/\s+/g, " ").trim();
}
function encode(text) {
  const words = clean(text).split(" ").filter(Boolean);
  const used = words.slice(0, MJ.max_len);                       // truncating = "post"
  let unk = 0;
  const ids = used.map(w => { const i = VOCAB.get(w); if (i === undefined) unk++; return i === undefined ? MJ.oov_index : i; });
  while (ids.length < MJ.max_len) ids.push(0);                   // padding = "post"
  return { ids, n: used.length, total: words.length, unk };
}

/* ---------- Embedding -> BiLSTM(concat) -> Dense(relu) -> Dense(softmax), pure JS ---------- */
const sig = x => 1 / (1 + Math.exp(-x));
function lstm(ids, K, R, b, reverse) {            // Keras gate order: i, f, c, o
  const n = MJ.lstm_units, E = MJ.embedding_dim, G = 4 * n;
  const h = new Float64Array(n), c = new Float64Array(n), z = new Float64Array(G), emb = W.embedding;
  for (let t = 0; t < ids.length; t++) {
    const id = ids[reverse ? ids.length - 1 - t : t], eo = id * E;
    for (let g = 0; g < G; g++) z[g] = b[g];
    for (let i = 0; i < E; i++) { const x = emb[eo + i], ro = i * G; for (let g = 0; g < G; g++) z[g] += x * K[ro + g]; }
    for (let i = 0; i < n; i++) { const x = h[i], ro = i * G; for (let g = 0; g < G; g++) z[g] += x * R[ro + g]; }
    for (let j = 0; j < n; j++) {
      const ig = sig(z[j]), fg = sig(z[n + j]), gg = Math.tanh(z[2 * n + j]), og = sig(z[3 * n + j]);
      c[j] = fg * c[j] + ig * gg; h[j] = og * Math.tanh(c[j]);
    }
  }
  return h;
}
function dense(x, w, b, relu) {
  const m = b.length, o = new Float64Array(m);
  for (let j = 0; j < m; j++) o[j] = b[j];
  for (let i = 0; i < x.length; i++) { const v = x[i], ro = i * m; for (let j = 0; j < m; j++) o[j] += v * w[ro + j]; }
  if (relu) for (let j = 0; j < m; j++) if (o[j] < 0) o[j] = 0;
  return o;
}
function predict(text) {
  const t0 = performance.now(), e = encode(text);
  if (!e.n) return { empty: true, ...e };
  const f = lstm(e.ids, W.fwd_K, W.fwd_R, W.fwd_b, false), r = lstm(e.ids, W.bwd_K, W.bwd_R, W.bwd_b, true);
  const x = new Float64Array(f.length + r.length); x.set(f); x.set(r, f.length);
  const z = dense(dense(x, W.dense1_w, W.dense1_b, true), W.dense2_w, W.dense2_b, false);
  const mx = Math.max(...z), ex = Array.from(z, v => Math.exp(v - mx)), s = ex.reduce((a, b) => a + b, 0);
  const probs = ex.map(v => v / s), k = probs.indexOf(Math.max(...probs));
  return { empty: false, probs, k, conf: probs[k], ms: performance.now() - t0, ...e };
}

/* ---------- single-tweet UI ---------- */
function buildProbBars() {
  const labels = MJ ? MJ.labels : ["Negative", "Neutral", "Positive"];
  $("pb").innerHTML = labels.map((l, i) => `<div class="bw ${CLS[i]}"><div class="l"><span>${EMO[i]} ${l}</span><span id="pt${i}">–</span></div><div class="tr"><i id="pf${i}"></i></div></div>`).join("");
}
function resetSingle() {
  $("rl").textContent = "Waiting…"; $("rp").textContent = "–"; $("rr").style.strokeDashoffset = 276.5; $("rr").style.stroke = "";
  $("rm").textContent = "confidence –"; $("ag").textContent = "";
  [0, 1, 2].forEach(i => { $("pt" + i).textContent = "–"; $("pf" + i).style.width = "0"; });
}
async function analyze() {
  const t = $("txt").value.trim();
  if (!t) { $("txt").focus(); return; }
  if (!(await ensureReady($("st")))) return;
  const r = predict(t);
  if (r.empty) { resetSingle(); $("ag").textContent = "⚠️ No recognizable words. Links, @mentions, #hashtags, emojis and numbers are ignored by the model."; return; }
  $("rl").textContent = `${MJ.labels[r.k]} ${EMO[r.k]}`; $("rp").textContent = pct(r.conf, 0);
  $("rr").style.stroke = `var(--${CLS[r.k]})`; $("rr").style.strokeDashoffset = 276.5 * (1 - r.conf);
  $("rm").textContent = `${r.n} token${r.n === 1 ? "" : "s"} · ${r.unk} unknown · ${r.ms.toFixed(1)} ms`;
  r.probs.forEach((p, i) => { $("pt" + i).textContent = pct(p); $("pf" + i).style.width = p * 100 + "%"; });
  const c = $("rc"); c.classList.remove("pop"); void c.offsetWidth; c.classList.add("pop");
  const o = [...r.probs.keys()].sort((a, b) => r.probs[b] - r.probs[a]);
  let note = r.conf < 0.5 ? `🤔 Low confidence: torn between ${MJ.labels[o[0]]} and ${MJ.labels[o[1]]}.` : r.conf > 0.9 ? "✅ Very confident prediction." : "";
  if (r.total > MJ.max_len) note += ` ✂️ Only the first ${MJ.max_len} words are used.`;
  $("ag").textContent = note.trim();
}
function words() { const n = ($("txt").value.match(/[a-z']+/gi) || []).length; $("wc").textContent = n + " word" + (n === 1 ? "" : "s"); }

/* ---------- bulk UI ---------- */
async function bulk() {
  const all = $("bulk").value.split("\n").map(s => s.trim()).filter(Boolean), lines = all.slice(0, 500);
  if (!lines.length) { $("bulk").focus(); return; }
  if (!(await ensureReady($("bst")))) return;
  const rows = [], cnt = [0, 0, 0]; let skipped = 0;
  for (let i = 0; i < lines.length; i++) {
    const r = predict(lines[i]);
    if (r.empty) skipped++; else cnt[r.k]++;
    rows.push([lines[i], r]);
    if (i % 15 === 14) { $("bst").textContent = `Analyzing ${i + 1} / ${lines.length}…`; await new Promise(f => setTimeout(f)); }
  }
  const done = lines.length - skipped;
  $("bst").textContent = `Analyzed ${done} tweet${done === 1 ? "" : "s"}` + (skipped ? ` · ${skipped} skipped (no words)` : "") + (all.length > 500 ? " · first 500 lines only" : "");
  $("bsum").innerHTML = MJ.labels.map((l, i) => `<div class="bw ${CLS[i]}"><div class="l"><span>${EMO[i]} ${l}</span><span>${cnt[i]} · ${done ? pct(cnt[i] / done, 0) : "–"}</span></div><div class="tr"><i style="width:${done ? cnt[i] / done * 100 : 0}%"></i></div></div>`).join("");
  $("btbl").innerHTML = "<tr><th>#</th><th>Tweet</th><th>Sentiment</th><th>Conf.</th></tr>" + rows.map(([t, r], i) =>
    `<tr><td>${i + 1}</td><td>${esc(t.length > 140 ? t.slice(0, 140) + "…" : t)}</td>` +
    (r.empty ? `<td colspan="2" class="mut">no words</td>` : `<td><span class="tag ${CLS[r.k]}">${MJ.labels[r.k]}</span></td><td>${pct(r.conf, 0)}</td>`) + "</tr>").join("");
  $("bout").style.display = "block";
}

/* ---------- results ---------- */
function bar(label, key) {
  const v = METRICS.labels.map(l => METRICS.per_class[l][key]);
  return `<div class="bw"><div class="l"><span>${label}</span><span>${v.map((x, i) => `${METRICS.labels[i].slice(0, 3)} ${(x * 100).toFixed(1)}`).join(" · ")}</span></div>` +
    v.map((x, i) => `<div class="tr ${CLS[i]}"><i data-w="${x * 100}"></i></div>`).join("") + "</div>";
}
function render() {
  const L = METRICS.labels, P = METRICS.per_class, Mc = METRICS.macro;
  $("bars").innerHTML = [["Precision", "precision"], ["Recall", "recall"], ["F1-score", "f1"]].map(([n, k]) => bar(n, k)).join("");
  const best = k => Math.max(...L.map(l => P[l][k]));
  $("tbl").innerHTML = "<tr><th>Class</th><th>Prec.</th><th>Recall</th><th>F1</th><th>Support</th></tr>" +
    L.map((l, i) => `<tr><td><span class="dot" style="background:var(--${CLS[i]})"></span>${l}</td>` +
      ["precision", "recall", "f1"].map(k => `<td class="${P[l][k] === best(k) ? "best" : ""}">${P[l][k].toFixed(3)}</td>`).join("") + `<td>${P[l].support.toLocaleString()}</td></tr>`).join("") +
    `<tr class="avg"><td>Macro avg</td><td>${Mc.precision.toFixed(3)}</td><td>${Mc.recall.toFixed(3)}</td><td>${Mc.f1.toFixed(3)}</td><td>${METRICS.test_samples.toLocaleString()}</td></tr>`;
  const w = $("wn"); w.style.display = "inline-block";
  w.textContent = `🏆 ${pct(METRICS.accuracy, 2)} accuracy on ${METRICS.test_samples.toLocaleString()} held-out validation tweets`;
  $("k1").dataset.count = (METRICS.accuracy * 100).toFixed(1); $("k2").dataset.count = (Mc.f1 * 100).toFixed(1);
  $("k3").textContent = METRICS.test_samples.toLocaleString(); $("k4").textContent = MJ.params.toLocaleString();
  document.querySelectorAll(".tr i").forEach(i => { if (i.closest(".in") && i.dataset.w) i.style.width = i.dataset.w + "%"; });
  counters();
}
function info() {
  const m = MJ || { max_len: 50, vocab_size: 10000, embedding_dim: 64, lstm_units: 48, dense_units: 32, params: 686595, tokenizer_docs: 46318 };
  $("info").innerHTML = `
  <div class="card ex rv tilt"><div class="ic">🐦</div><h3>Dataset &amp; tokenizer</h3><p>Twitter Entity Sentiment Analysis (<code>twitter_training.csv</code> + <code>twitter_validation.csv</code>). The “Irrelevant” class and 4,455 duplicate tweets were removed, leaving 54,492 tweets split 85/15 (${m.tokenizer_docs.toLocaleString()} train / 8,174 validation, zero overlap). The tokenizer keeps the ${m.vocab_size.toLocaleString()} most frequent words plus <code>&lt;OOV&gt;</code>; tweets are padded or truncated to ${m.max_len} tokens.</p></div>
  <div class="card ex rv tilt"><div class="ic">🏗️</div><h3>Architecture</h3><p><code>Embedding(${m.embedding_dim})</code> → <code>BiLSTM(${m.lstm_units}×2)</code> → <code>Dropout(0.6)</code> → <code>Dense(${m.dense_units}, ReLU)</code> → <code>Dropout(0.6)</code> → <code>Dense(3, softmax)</code>. L2 regularization on LSTM kernels. ${m.params.toLocaleString()} parameters.</p></div>
  <div class="card ex rv tilt"><div class="ic">🧹</div><h3>Preprocessing</h3><p>Lowercase, then strip links, <code>@mentions</code>, <code>#hashtags</code> and every non-letter character before tokenizing. The browser uses the same rules as the Python app, so both give identical answers.</p></div>
  <div class="card ex rv tilt"><div class="ic">⚙️</div><h3>Inference</h3><p>The trained Keras model (<code>tweetsense_lstm.h5</code>, built in <code>TweetSenseAI_Training.ipynb</code>) is exported as lossless float32 weights, bundled in <code>model/model-data.js</code>. <code>script.js</code> re-implements the BiLSTM in plain JavaScript, so predictions run fully client-side with no server.</p></div>`;
  observe();
}

/* ---------- effects ---------- */
function counters() {
  document.querySelectorAll("[data-count]").forEach(el => {
    const to = parseFloat(el.dataset.count); if (!to) return;
    const t0 = performance.now();
    (function s(t) { const p = Math.min(1, (t - t0) / 1400); el.textContent = (to * (1 - Math.pow(1 - p, 3))).toFixed(1) + (el.dataset.sfx || ""); if (p < 1) requestAnimationFrame(s); })(t0);
  });
}
let io;
function observe() {
  io = io || new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) { e.target.classList.add("in"); e.target.querySelectorAll(".tr i").forEach(i => i.style.width = i.dataset.w + "%"); io.unobserve(e.target); }
  }), { threshold: .15 });
  document.querySelectorAll(".rv:not(.in)").forEach(el => io.observe(el));
}
function tilt() {
  document.addEventListener("mousemove", e => {
    const el = e.target.closest && e.target.closest(".tilt"); if (!el) return;
    const r = el.getBoundingClientRect(), x = (e.clientX - r.left) / r.width - .5, y = (e.clientY - r.top) / r.height - .5;
    el.style.transform = `perspective(700px) rotateY(${x * 7}deg) rotateX(${-y * 7}deg) translateY(-3px)`;
  });
  document.addEventListener("mouseout", e => { const el = e.target.closest && e.target.closest(".tilt"); if (el) el.style.transform = ""; });
}
function typing() {
  let i = 0, j = 0, del = false; const el = $("typ");
  (function tick() {
    const full = PHRASES[i], plain = full.replace(/<[^>]+>/g, "");
    j += del ? -1 : 1;
    // keep markup intact: reveal by plain-text length
    let out = "", n = 0, tag = false;
    for (const ch of full) { if (ch === "<") tag = true; out += ch; if (ch === ">") tag = false; else if (!tag && ++n >= j) break; }
    el.innerHTML = out + '<span class="cur"></span>';
    let d = del ? 28 : 55;
    if (!del && j >= plain.length) { del = true; d = 1700; } else if (del && j <= 0) { del = false; i = (i + 1) % PHRASES.length; d = 350; }
    setTimeout(tick, d);
  })();
}
function network() {
  const cv = $("net"), cx = cv.getContext("2d"); let W, H, P = [];
  const size = () => { W = cv.width = innerWidth; H = cv.height = innerHeight; P = Array.from({ length: Math.min(70, W / 18) }, () => ({ x: Math.random() * W, y: Math.random() * H, vx: (Math.random() - .5) * .35, vy: (Math.random() - .5) * .35 })); };
  size(); addEventListener("resize", size);
  let mx = -999, my = -999; addEventListener("mousemove", e => { mx = e.clientX; my = e.clientY; });
  (function d() {
    cx.clearRect(0, 0, W, H);
    const col = getComputedStyle(document.documentElement).getPropertyValue("--acc").trim() || "#a78bfa";
    cx.fillStyle = cx.strokeStyle = col;
    for (const p of P) {
      p.x += p.vx; p.y += p.vy; if (p.x < 0 || p.x > W) p.vx *= -1; if (p.y < 0 || p.y > H) p.vy *= -1;
      const dm = Math.hypot(p.x - mx, p.y - my); if (dm < 140) { p.x += (p.x - mx) / dm * 1.2; p.y += (p.y - my) / dm * 1.2; }
      cx.globalAlpha = .55; cx.beginPath(); cx.arc(p.x, p.y, 1.8, 0, 7); cx.fill();
    }
    for (let a = 0; a < P.length; a++) for (let b = a + 1; b < P.length; b++) {
      const dd = Math.hypot(P[a].x - P[b].x, P[a].y - P[b].y);
      if (dd < 130) { cx.globalAlpha = (1 - dd / 130) * .25; cx.beginPath(); cx.moveTo(P[a].x, P[a].y); cx.lineTo(P[b].x, P[b].y); cx.stroke(); }
    }
    requestAnimationFrame(d);
  })();
}
function theme() {
  const root = document.documentElement;
  try { const s = localStorage.getItem("theme"); if (s) root.dataset.theme = s; } catch (e) {}
  $("inv").onclick = () => {
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("theme", root.dataset.theme); } catch (e) {}
  };
}

/* ---------- model loading (embedded bundle first, fetch as fallback) ---------- */
const b64buf = b => { const s = atob(b), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return u.buffer; };
async function loadModel() {
  try {
    let mj, vocab, metrics, buf; const D = window.TWEETSENSE_DATA;
    if (D) { mj = D.model; vocab = D.vocab; metrics = D.metrics; buf = b64buf(D.weights); }
    else {
      const j = u => fetch(u).then(r => { if (!r.ok) throw new Error(u + " (" + r.status + ")"); return r.json(); });
      [mj, vocab, metrics] = await Promise.all([j("model/model.json"), j("model/vocab.json"), j("model/metrics.json")]);
      buf = await fetch("model/weights.bin").then(r => { if (!r.ok) throw new Error("weights.bin (" + r.status + ")"); return r.arrayBuffer(); });
    }
    if (buf.byteLength !== mj.bytes) throw new Error("weights size mismatch");
    MJ = mj; METRICS = metrics; VOCAB = new Map(Object.entries(vocab));   // Map: avoids clashes with Object.prototype ("constructor"…)
    for (const t of mj.tensors) W[t.name] = new Float32Array(buf, t.offset, t.shape.reduce((a, b) => a * b, 1));
    buildProbBars(); info(); render(); READY = true; $("st").textContent = "Model ready ✓"; $("bst").textContent = "";
  } catch (e) {
    console.error(e);
    $("st").textContent = "⚠️ Could not load the model: " + e.message + ". Keep the model/ folder next to index.html.";
    $("bars").innerHTML = `<p class="mut">Model files could not be loaded, so metrics are unavailable.</p>`;
  }
}
async function ensureReady(el) {
  if (READY) return true;
  el.textContent = "Loading model…"; await LOAD;
  if (!READY) el.textContent = "⚠️ Model failed to load. Check that the model/ folder is next to index.html.";
  return READY;
}

/* ---------- init ---------- */
let LOAD;
(() => {
  theme(); network(); typing(); tilt();
  $("lk").innerHTML = LINKS.map(([i, n, u]) => `<a href="${u}" target="_blank" rel="noopener"${/^docs\//.test(u) ? " download" : ""}><em>${i}</em>${n}</a>`).join("");
  if (YOUTUBE_ID) {
    const v = $("vid"); v.style.display = "block"; v.classList.toggle("short", YOUTUBE_SHORT);
    v.innerHTML = `<iframe src="https://www.youtube.com/embed/${YOUTUBE_ID}" title="TweetSenseAI project video" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" allowfullscreen loading="lazy"></iframe>`;
  }
  $("ex").innerHTML = EXAMPLES.map(([n], i) => `<button class="chip" data-i="${i}">${n}</button>`).join("");
  $("ex").onclick = e => { const i = e.target.dataset.i; if (i !== undefined) { $("txt").value = EXAMPLES[i][1]; words(); analyze(); } };
  $("go").onclick = analyze; $("txt").oninput = words;
  $("txt").onkeydown = e => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); analyze(); } };
  $("clr").onclick = () => { $("txt").value = ""; words(); resetSingle(); };
  $("bgo").onclick = bulk; $("bsm").onclick = () => { $("bulk").value = BULK_SAMPLE; };
  $("bcl").onclick = () => { $("bulk").value = ""; $("bout").style.display = "none"; $("bst").textContent = ""; };
  document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => {
    document.querySelectorAll(".tabs button").forEach(x => x.classList.toggle("on", x === b));
    document.querySelectorAll(".pane").forEach(p => p.classList.toggle("on", p.id === b.dataset.p));
  });
  buildProbBars(); info(); observe();
  LOAD = loadModel();
})();
