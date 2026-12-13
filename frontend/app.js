// Voice Agent client.
//
//  * Chats      – sidebar history stored in localStorage (New chat / switch / delete).
//  * Capture    – webcam (JPEG frames) + microphone (16 kHz int16 via AudioWorklet).
//  * Transport  – one WebSocket; binary media frames + JSON events (see backend/streaming/protocol.py).
//  * Presence   – a tiny second socket held open while the page is open, so the
//                 launcher (run.py) can stop the server when the last tab closes.
//
// Binary frame layout: [kind u8][seq u32 LE][client_ts f64 LE][payload]  kind: 1 = audio, 2 = video

const KIND_AUDIO = 1;
const KIND_VIDEO = 2;
const KIND_VOICE = 3; // server -> browser: assistant speech, seq = turn id
const HEADER_BYTES = 13;

const CONFIG = {
  sampleRate: 16000,
  chunkSamples: 512, // 32 ms, matches Silero VAD frame size
  videoFps: 8, // initial capture rate; the server then adjusts it (Phase 2 dynamic sampling)
  videoMaxWidth: 640,
  jpegQuality: 0.7,
  maxBufferedBytes: 256 * 1024, // skip video frames while this much is unsent
  pingIntervalMs: 2000,
  clientStatsIntervalMs: 2000,
  reconnectMaxDelayMs: 8000,
  keepAudioSeconds: 90, // local copy of sent audio, used for the play button
  // Must match the server's VAD_PRE_ROLL_MS and tail so playback = exactly what the server kept.
  preRollMs: 300,
  tailMs: 160,
};
const CHUNK_MS = (1000 * CONFIG.chunkSamples) / CONFIG.sampleRate;
const STORE_KEY = "voice-agent.chats.v1";

const $ = (id) => document.getElementById(id);
const ui = {
  app: $("app"), chatList: $("chat-list"), newChat: $("new-chat"), chatTitle: $("chat-title"),
  thread: $("thread"), messages: $("messages"), welcome: $("welcome"), tplUser: $("tpl-user-msg"),
  tplAssistant: $("tpl-assistant-msg"), ttfab: $("m-ttfab"), audible: $("m-audible"),
  asStatus: $("as-status"), asCount: $("as-count"), asTtfab: $("as-ttfab"), asAudible: $("as-audible"),
  asLlm: $("as-llm"), asSpec: $("as-spec"), asAsr: $("as-asr"), asModel: $("as-model"), asVoice: $("as-voice"),
  bargein: $("m-bargein"), asBarge: $("as-barge"), asBargeMs: $("as-barge-ms"), asCancelMs: $("as-cancel-ms"),
  serverDot: $("server-dot"), serverLabel: $("server-label"),
  ws: $("ws-status"), pipeline: $("pipeline-status"), cam: $("cam-status"), mic: $("mic-status"),
  liveBadge: $("live-badge"), video: $("preview"), videoEmpty: $("video-empty"),
  composer: document.querySelector(".composer"), statusMain: $("status-main"), statusSub: $("status-sub"),
  bars: [...document.querySelectorAll("#bars i")], startBtn: $("start-btn"), recDot: $("rec-dot"), startLabel: $("start-label"),
  togglePanel: $("toggle-panel"), toggleSidebar: $("toggle-sidebar"),
  visStatus: $("vis-status"), fCaptured: $("f-captured"), fSent: $("f-sent"), fSkipped: $("f-skipped"),
  fDropped: $("f-dropped"), fRes: $("f-res"), fDecode: $("f-decode"),
  fAnalyzed: $("f-analyzed"), fKeyframes: $("f-keyframes"), fFiltered: $("f-filtered"), fFps: $("f-fps"),
  fAnalyze: $("f-analyze"), fVlm: $("f-vlm"), fVlmMs: $("f-vlm-ms"), fTokens: $("f-tokens"),
  filterFill: $("filter-fill"), filterLabel: $("filter-label"),
  sceneSummary: $("scene-summary"), sceneObjects: $("scene-objects"), sceneAge: $("scene-age"),
  kfStrip: $("kf-strip"), showContext: $("show-context"), contextBox: $("context-box"),
  aSecs: $("a-secs"), aSpeech: $("a-speech"), aSegs: $("a-segs"), aDrop: $("a-drop"),
  aInfer: $("a-infer"), aQueue: $("a-queue"), vadDot: $("vad-dot"), vadMeter: $("vad-meter"),
  vadThresh: $("vad-thresh"), vadProb: $("vad-prob"), rtt: $("m-rtt"), vadLat: $("m-vadlat"), eos: $("m-eos"),
};

const state = {
  running: false,
  ws: null,
  reconnectDelay: 500,
  reconnectTimer: null,
  stream: null,
  audioCtx: null,
  workletNode: null,
  timers: [],
  canvas: document.createElement("canvas"),
  encoding: false,
  audioSeq: 0,
  videoSeq: 0,
  // Local copy of the audio chunks the server has received on the current socket.
  // Index i here == chunk index i on the server, so VAD timestamps map directly to it.
  sentChunks: [],
  sentBase: 0,
  counters: { audioChunksSent: 0, audioChunksNotSent: 0, framesCaptured: 0, framesSent: 0, framesSkipped: 0 },
  liveMsg: null,
  videoTimer: null,
  videoFps: 0,
  visionModel: null,
  sceneTs: 0,
  audioUrls: new Map(), // message id -> blob URL (memory only, not persisted)
  turns: new Map(), // turn id -> { m, el, utt, ttfab, audible, ... } (Phase 3 answers)
  speechEnds: new Map(), // utterance id -> vad.speech_end message (start point for TTFAB)
  barges: new Map(), // turn id -> { stale } for interrupted answers (Phase 4)
  sceneCardShown: false, // one scene card per session; later changes are reported with the next answer
};

// ================================================================== chat store
const store = {
  chats: [],
  currentId: null,
  load() {
    try {
      const saved = JSON.parse(localStorage.getItem(STORE_KEY) || "{}");
      this.chats = Array.isArray(saved.chats) ? saved.chats : [];
      this.currentId = saved.currentId;
    } catch {
      this.chats = [];
    }
    if (!this.current()) this.create();
  },
  save() { localStorage.setItem(STORE_KEY, JSON.stringify({ chats: this.chats, currentId: this.currentId })); },
  current() { return this.chats.find((c) => c.id === this.currentId); },
  create() {
    const now = new Date();
    const chat = {
      id: `c${now.getTime().toString(36)}${Math.random().toString(36).slice(2, 6)}`,
      title: "New chat",
      created: now.getTime(),
      messages: [],
    };
    this.chats.unshift(chat);
    this.currentId = chat.id;
    this.save();
    return chat;
  },
  addMessage(msg) {
    const chat = this.current();
    chat.messages.push(msg);
    if (chat.title === "New chat") {
      const d = new Date(chat.created);
      chat.title = `Voice chat · ${d.toLocaleDateString([], { month: "short", day: "numeric" })}, ${d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`;
    }
    // Most recently used chat goes to the top.
    this.chats = [chat, ...this.chats.filter((c) => c !== chat)];
    this.save();
  },
  remove(id) {
    this.chats = this.chats.filter((c) => c.id !== id);
    if (this.currentId === id) this.currentId = this.chats[0]?.id;
    if (!this.current()) this.create();
    this.save();
  },
};

function renderChatList() {
  ui.chatList.replaceChildren();
  const chats = store.chats.filter((c) => c.messages.length || c.id === store.currentId);
  for (const chat of chats) {
    const item = document.createElement("button");
    item.className = `chat-item${chat.id === store.currentId ? " active" : ""}`;
    item.innerHTML = `<svg viewBox="0 0 24 24"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12Z"/></svg>
      <span class="t"></span>
      <span class="del" title="Delete chat"><svg viewBox="0 0 24 24"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/></svg></span>`;
    item.querySelector(".t").textContent = chat.title;
    item.addEventListener("click", (e) => {
      if (e.target.closest(".del")) { deleteChat(chat.id); return; }
      selectChat(chat.id);
    });
    ui.chatList.appendChild(item);
  }
}

function renderThread() {
  const chat = store.current();
  ui.chatTitle.textContent = chat.title;
  ui.thread.replaceChildren();
  for (const m of chat.messages) ui.thread.appendChild(renderMessage(m));
  ui.welcome.hidden = chat.messages.length > 0;
  scrollToBottom();
}

function selectChat(id) {
  if (state.liveMsg) return; // don't switch while the user is mid-sentence
  store.currentId = id;
  store.save();
  renderChatList();
  renderThread();
  announceChat();
  ui.app.classList.remove("sidebar-open");
}

function newChat() {
  const cur = store.current();
  if (cur && cur.messages.length === 0) { renderThread(); return; } // already on an empty chat
  store.create();
  renderChatList();
  renderThread();
  announceChat();
}

function deleteChat(id) {
  store.remove(id);
  renderChatList();
  renderThread();
  announceChat();
}

function announceChat() { send({ type: "chat", chat_id: store.currentId }); }

function renderMessage(m) {
  if (m.role === "vision") {
    const el = document.createElement("div");
    el.className = "msg vision";
    el.innerHTML = `<div class="scene-card"><img alt="" /><div><b></b><span class="ch"></span></div></div>`;
    const img = el.querySelector("img");
    if (m.thumb) img.src = m.thumb; else img.remove();
    el.querySelector("b").textContent = m.text;
    el.querySelector(".ch").textContent = m.meta || "";
    return el;
  }
  if (m.role === "assistant") {
    const el = ui.tplAssistant.content.firstElementChild.cloneNode(true);
    el.dataset.id = m.id;
    fillAssistant(el, m);
    return el;
  }
  if (m.role === "system" || m.role === "error") {
    const el = document.createElement("div");
    el.className = `msg ${m.role}`;
    el.innerHTML = `<div class="bubble"></div>`;
    el.firstChild.textContent = m.text;
    return el;
  }
  const el = ui.tplUser.content.firstElementChild.cloneNode(true);
  el.dataset.id = m.id;
  fillVoice(el, m);
  return el;
}

function fillVoice(el, m) {
  const wave = el.querySelector(".wave");
  wave.replaceChildren(...(m.wave || Array(28).fill(0.3)).map((v) => {
    const i = document.createElement("i");
    i.style.height = `${Math.max(12, Math.round(v * 100))}%`;
    return i;
  }));
  el.querySelector(".voice-len").textContent = m.durationMs ? fmtDuration(m.durationMs) : "…";
  el.querySelector(".msg-text").textContent = m.text || "";
  el.querySelector(".msg-meta").textContent = m.meta || "";
  const play = el.querySelector(".play");
  const url = state.audioUrls.get(m.id);
  play.hidden = !url;
  play.onclick = url ? () => new Audio(url).play() : null;
}

function fillAssistant(el, m) {
  el.querySelector(".answer").textContent = m.text || "";
  el.querySelector(".changed").textContent = m.changed ? `Changed since your last question: ${m.changed}` : "";
  el.querySelector(".msg-meta").textContent = m.meta || "";
  el.classList.toggle("cancelled", !!m.cancelled);
  const play = el.querySelector(".play");
  const url = state.audioUrls.get(m.id);
  play.hidden = !url;
  play.onclick = url ? () => new Audio(url).play() : null;
}

function showLiveMessage() {
  ui.welcome.hidden = true;
  const el = ui.tplUser.content.firstElementChild.cloneNode(true);
  el.classList.add("live");
  fillVoice(el, { id: "live", meta: "Listening…" });
  ui.thread.appendChild(el);
  scrollToBottom();
  return el;
}

function addSystem(text, role = "system") {
  const m = { id: `m${Date.now()}`, role, text, ts: Date.now() };
  ui.welcome.hidden = true;
  ui.thread.appendChild(renderMessage(m));
  scrollToBottom();
}

function scrollToBottom() { ui.messages.scrollTop = ui.messages.scrollHeight; }

// ================================================================== helpers
function setPill(el, text, s) { el.textContent = text; el.dataset.state = s; }
const fmtMs = (v) => (v == null ? "–" : `${v < 10 ? v.toFixed(1) : Math.round(v)} ms`);
const fmtPair = (t) => (t ? `${fmtMs(t.p50)} / ${fmtMs(t.p95)}` : "–");
const fmtDuration = (ms) => { const s = ms / 1000; return s < 60 ? `0:${String(Math.round(s)).padStart(2, "0")}` : `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`; };

function setStatus(main, sub, mode = "") {
  ui.statusMain.textContent = main;
  ui.statusSub.textContent = sub;
  ui.composer.classList.toggle("listening", mode === "listening");
  ui.composer.classList.toggle("speaking", mode === "speaking");
}

function packMedia(kind, seq, payload) {
  const out = new Uint8Array(HEADER_BYTES + payload.byteLength);
  const dv = new DataView(out.buffer);
  dv.setUint8(0, kind);
  dv.setUint32(1, seq >>> 0, true);
  dv.setFloat64(5, Date.now(), true);
  out.set(new Uint8Array(payload), HEADER_BYTES);
  return out.buffer;
}

function wsOpen() { return state.ws && state.ws.readyState === WebSocket.OPEN; }
function send(obj) { if (wsOpen()) state.ws.send(JSON.stringify(obj)); }

// Build a playable WAV + a small waveform from the locally kept chunks [from, to).
function extractSegment(fromChunk, toChunk) {
  const parts = [];
  for (let i = Math.max(fromChunk, state.sentBase); i < toChunk; i++) {
    const c = state.sentChunks[i - state.sentBase];
    if (c) parts.push(c);
  }
  if (!parts.length) return null;
  const pcm = new Int16Array(parts.length * CONFIG.chunkSamples);
  parts.forEach((p, k) => pcm.set(p, k * CONFIG.chunkSamples));

  const bins = 28, per = Math.floor(pcm.length / bins) || 1, wave = [];
  let peak = 1e-6;
  for (let b = 0; b < bins; b++) {
    let sum = 0;
    for (let j = b * per; j < (b + 1) * per && j < pcm.length; j++) sum += (pcm[j] / 32768) ** 2;
    const rms = Math.sqrt(sum / per);
    wave.push(rms);
    peak = Math.max(peak, rms);
  }

  return { url: wavUrl(pcm, CONFIG.sampleRate), wave: wave.map((v) => +(v / peak).toFixed(2)) };
}

function wavUrl(pcm, rate) {
  const header = new DataView(new ArrayBuffer(44));
  const w = (o, s) => [...s].forEach((ch, i) => header.setUint8(o + i, ch.charCodeAt(0)));
  w(0, "RIFF"); header.setUint32(4, 36 + pcm.byteLength, true); w(8, "WAVE"); w(12, "fmt ");
  header.setUint32(16, 16, true); header.setUint16(20, 1, true); header.setUint16(22, 1, true);
  header.setUint32(24, rate, true); header.setUint32(28, rate * 2, true);
  header.setUint16(32, 2, true); header.setUint16(34, 16, true); w(36, "data"); header.setUint32(40, pcm.byteLength, true);
  return URL.createObjectURL(new Blob([header, pcm], { type: "audio/wav" }));
}

// ================================================================== answer playback (Phase 3)
// Voice chunks arrive while the answer is still being generated. Each chunk is scheduled
// right after the previous one, so playback is gap-free and starts with the first chunk.
// Audio whose turn id is not the current turn is ignored (a cancelled/replaced answer).
const player = {
  ctx: null,
  turn: null,
  rate: 22050,
  nextTime: 0,
  sources: new Set(),
  chunks: [],
  onIdle: null,
  init() {
    if (!this.ctx) this.ctx = new AudioContext({ latencyHint: "interactive" });
    this.ctx.resume().catch(() => {});
  },
  reported: false, // told the server "playing" for the current stretch of audio
  begin(turn, rate) {
    this.stopAll();
    this.turn = turn;
    this.rate = rate || 22050;
    this.chunks = [];
  },
  // Barge-in: silence immediately and refuse any further audio of this turn.
  interrupt() {
    this.stopAll();
    this.turn = null;
  },
  // Returns timing info for the first chunk of a turn, else null.
  push(turn, buf, arrivedAt) {
    if (!this.ctx || turn !== this.turn) return null;
    const pcm = new Int16Array(buf);
    this.chunks.push(pcm);
    const f = new Float32Array(pcm.length);
    for (let i = 0; i < pcm.length; i++) f[i] = pcm[i] / 32768;
    const audio = this.ctx.createBuffer(1, f.length, this.rate);
    audio.copyToChannel(f, 0);
    const src = this.ctx.createBufferSource();
    src.buffer = audio;
    src.connect(this.ctx.destination);
    const now = this.ctx.currentTime;
    const first = this.chunks.length === 1;
    const at = Math.max(now + 0.005, this.nextTime);
    src.start(at);
    this.nextTime = at + audio.duration;
    this.sources.add(src);
    if (!this.reported) {
      this.reported = true;
      send({ type: "playback", turn, state: "playing" });
    }
    src.onended = () => {
      this.sources.delete(src);
      if (!this.sources.size) {
        this.reported = false;
        send({ type: "playback", turn, state: "ended" });
        this.onIdle?.(this.turn);
      }
    };
    if (!first) return null;
    const out = this.ctx.outputLatency || this.ctx.baseLatency || 0;
    return { audibleAt: arrivedAt + (at - now + out) * 1000, outputLatencyMs: out * 1000 };
  },
  stopAll() {
    for (const s of this.sources) { try { s.onended = null; s.stop(); } catch { /* already stopped */ } }
    if (this.sources.size && this.turn != null) send({ type: "playback", turn: this.turn, state: "ended" });
    this.sources.clear();
    this.nextTime = 0;
    this.reported = false;
  },
  wav() {
    const n = this.chunks.reduce((a, c) => a + c.length, 0);
    if (!n) return null;
    const pcm = new Int16Array(n);
    let o = 0;
    for (const c of this.chunks) { pcm.set(c, o); o += c.length; }
    return wavUrl(pcm, this.rate);
  },
  async close() {
    this.stopAll();
    await this.ctx?.close().catch(() => {});
    this.ctx = null;
  },
};

// ================================================================== presence (auto-shutdown + server status)
function connectPresence() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const p = new WebSocket(`${proto}://${location.host}/presence`);
  let keepAlive;
  p.onopen = () => {
    ui.serverDot.className = "dot ok";
    ui.serverLabel.textContent = "Server connected";
    keepAlive = setInterval(() => p.readyState === 1 && p.send("ping"), 20000);
  };
  p.onclose = () => {
    clearInterval(keepAlive);
    ui.serverDot.className = "dot err";
    ui.serverLabel.textContent = "Server offline – run start.command";
    setTimeout(connectPresence, 1500);
  };
}

// ================================================================== media capture
async function openMedia() {
  const audio = { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true };
  const video = { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } };
  try {
    return await navigator.mediaDevices.getUserMedia({ audio, video });
  } catch (err) {
    console.warn("camera unavailable, retrying audio-only:", err);
    ui.cam.textContent = `camera error: ${err.name}`;
    ui.cam.dataset.state = "err";
    return await navigator.mediaDevices.getUserMedia({ audio });
  }
}

async function startAudio(stream) {
  let ctx;
  try {
    ctx = new AudioContext({ sampleRate: CONFIG.sampleRate, latencyHint: "interactive" });
  } catch {
    ctx = new AudioContext({ latencyHint: "interactive" }); // worklet downsamples instead
  }
  await ctx.audioWorklet.addModule("audio-processor.js");
  const source = ctx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(ctx, "pcm-capture", {
    processorOptions: { targetRate: CONFIG.sampleRate, chunkSamples: CONFIG.chunkSamples },
  });
  node.port.onmessage = (e) => {
    if (!wsOpen()) { state.counters.audioChunksNotSent++; return; }
    state.ws.send(packMedia(KIND_AUDIO, state.audioSeq++, e.data));
    state.counters.audioChunksSent++;
    state.sentChunks.push(new Int16Array(e.data));
    const max = Math.ceil((CONFIG.keepAudioSeconds * 1000) / CHUNK_MS);
    if (state.sentChunks.length > max) {
      state.sentChunks.splice(0, state.sentChunks.length - max);
      state.sentBase = state.audioSeq - state.sentChunks.length;
    }
  };
  const sink = ctx.createGain(); // silent sink keeps the graph pulling audio in every browser
  sink.gain.value = 0;
  source.connect(node).connect(sink).connect(ctx.destination);
  await ensureAudioRunning(ctx);
  state.audioCtx = ctx;
  state.workletNode = node;
  ui.mic.textContent = `${ctx.sampleRate / 1000} kHz`;
  stream.getAudioTracks()[0].onended = () => { ui.mic.textContent = "lost"; addSystem("Microphone disconnected.", "error"); };
}

// When the conversation auto-starts (no click yet), Chrome may keep the AudioContext
// suspended and `resume()` never settles. Don't hang: ask for one click anywhere instead.
async function ensureAudioRunning(ctx) {
  if (ctx.state === "running") return;
  await Promise.race([ctx.resume().catch(() => {}), new Promise((r) => setTimeout(r, 400))]);
  if (ctx.state === "running") return;
  setStatus("Click anywhere to turn on the microphone", "Your browser needs one click before it lets the page use audio");
  const unlock = () => {
    ctx.resume().then(() => {
      if (state.running && wsOpen()) setStatus("Listening…", "Speak any time – I detect when you start and stop", "listening");
    });
  };
  document.addEventListener("pointerdown", unlock, { once: true, capture: true });
  document.addEventListener("keydown", unlock, { once: true, capture: true });
}

function startVideo(stream) {
  const track = stream.getVideoTracks()[0];
  if (!track) { ui.visStatus.textContent = "no camera – audio only"; return; }
  ui.video.srcObject = stream;
  ui.videoEmpty.hidden = true;
  ui.liveBadge.hidden = false;
  const s = track.getSettings();
  ui.cam.textContent = `${s.width}×${s.height}`;
  ui.cam.dataset.state = "ok";
  track.onended = () => { ui.cam.textContent = "camera disconnected"; ui.cam.dataset.state = "err"; ui.liveBadge.hidden = true; };
  setVideoFps(CONFIG.videoFps);
}

// Dynamic sampling: the server tells us how often to capture (fast while the scene
// changes, slow when it is static), so idle scenes cost little bandwidth or CPU.
function setVideoFps(fps) {
  if (!state.stream?.getVideoTracks().length || fps === state.videoFps) return;
  clearInterval(state.videoTimer);
  state.videoFps = fps;
  state.videoTimer = setInterval(captureFrame, 1000 / fps);
  ui.fFps.textContent = `${fps} fps`;
}

function captureFrame() {
  const v = ui.video;
  if (!v.videoWidth) return;
  state.counters.framesCaptured++;
  if (!wsOpen() || state.encoding || state.ws.bufferedAmount > CONFIG.maxBufferedBytes) {
    state.counters.framesSkipped++;
    return;
  }
  const scale = Math.min(1, CONFIG.videoMaxWidth / v.videoWidth);
  const w = Math.round(v.videoWidth * scale), h = Math.round(v.videoHeight * scale);
  const c = state.canvas;
  if (c.width !== w) c.width = w;
  if (c.height !== h) c.height = h;
  c.getContext("2d").drawImage(v, 0, 0, w, h);
  const seq = state.videoSeq++;
  state.encoding = true;
  c.toBlob(async (blob) => {
    try {
      if (blob && wsOpen()) {
        state.ws.send(packMedia(KIND_VIDEO, seq, await blob.arrayBuffer()));
        state.counters.framesSent++;
      }
    } finally {
      state.encoding = false;
    }
  }, "image/jpeg", CONFIG.jpegQuality);
}

// ================================================================== websocket
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  state.ws = ws;
  setPill(ui.ws, "Connecting", "warn");

  ws.onopen = () => {
    // New socket = new server-side stream: chunk indices restart at 0.
    state.audioSeq = 0;
    state.sentChunks = [];
    state.sentBase = 0;
    state.reconnectDelay = 500;
    setPill(ui.ws, "Connected", "ok");
    send({
      type: "hello",
      audio: { sample_rate: CONFIG.sampleRate, chunk_samples: CONFIG.chunkSamples, encoding: "pcm_s16le" },
      video: { fps: CONFIG.videoFps, max_width: CONFIG.videoMaxWidth, codec: "jpeg" },
      user_agent: navigator.userAgent,
    });
    announceChat();
  };
  ws.onmessage = (e) => {
    if (typeof e.data === "string") handleMessage(JSON.parse(e.data));
    else onVoice(e.data);
  };
  ws.onerror = () => setPill(ui.ws, "Error", "err");
  ws.onclose = () => {
    if (state.ws !== ws) return;
    state.ws = null;
    if (state.liveMsg) { state.liveMsg.remove(); state.liveMsg = null; }
    if (!state.running) { setPill(ui.ws, "Not started", "off"); return; }
    setPill(ui.ws, "Reconnecting", "warn");
    setPill(ui.pipeline, "Waiting for server", "warn");
    setStatus("Connection lost – reconnecting…", "Your camera and mic stay on; nothing is sent until the server is back");
    state.reconnectTimer = setTimeout(connect, state.reconnectDelay);
    state.reconnectDelay = Math.min(state.reconnectDelay * 2, CONFIG.reconnectMaxDelayMs);
  };
}

function handleMessage(msg) {
  switch (msg.type) {
    case "ready":
      setPill(ui.pipeline, "Listening", "ok");
      ui.vadThresh.style.left = `${msg.vad.threshold * 100}%`;
      setStatus("Listening…", "Speak any time – I detect when you start and stop", "listening");
      break;
    case "level": {
      ui.vadMeter.style.width = `${Math.round(msg.vad_prob * 100)}%`;
      ui.vadProb.textContent = msg.vad_prob.toFixed(2);
      ui.vadDot.classList.toggle("on", msg.in_speech);
      const lvl = Math.min(1, Math.sqrt(msg.rms) * 4);
      ui.bars.forEach((b, i) => {
        const shape = 1 - Math.abs(i - 3) / 4;
        b.style.height = `${Math.round(4 + 24 * lvl * shape * (0.7 + 0.3 * Math.random()))}px`;
      });
      if (state.running) ui.recDot.style.transform = `scale(${1 + msg.vad_prob * 0.5})`;
      break;
    }
    case "vad.speech_start": {
      ui.vadLat.textContent = fmtMs(Date.now() - msg.trigger_client_ts);
      setPill(ui.pipeline, "You're speaking", "speech");
      setStatus("Hearing you…", "Pause when you're done", "speaking");
      state.liveMsg = showLiveMessage();
      break;
    }
    case "vad.speech_end":
      onSpeechEnd(msg);
      break;
    case "stats":
      renderStats(msg);
      break;
    case "video.config":
      setVideoFps(msg.fps);
      ui.visStatus.textContent = msg.state === "changing" ? "scene changing…" : "watching";
      break;
    case "vision.status":
      state.visionModel = msg.model;
      if (!msg.model) {
        ui.sceneSummary.textContent = msg.message;
        ui.sceneSummary.classList.add("muted");
      }
      break;
    case "vision.keyframe":
      addKeyframeThumb(msg.keyframe);
      if (!state.visionModel) {
        ui.sceneSummary.textContent = `Scene change detected (keyframe #${msg.keyframe.id}, ${msg.keyframe.reason}). Add an API key to get a description.`;
      } else if (msg.keyframe.status === "pending") {
        ui.sceneAge.textContent = "updating…";
      }
      break;
    case "vision.scene":
      onScene(msg);
      break;
    case "vision.error":
      ui.sceneAge.textContent = "vision model error";
      markKeyframe(msg.keyframe_id, "failed");
      addSystem(`Vision model: ${msg.message}`, "error");
      break;
    case "vision.context":
      ui.contextBox.textContent = msg.text;
      ui.contextBox.hidden = false;
      break;
    case "pong":
      ui.rtt.textContent = fmtMs(Date.now() - msg.client_ts);
      break;
    case "asr.partial":
      if (state.liveMsg) {
        const t = state.liveMsg.querySelector(".msg-text");
        t.textContent = `${msg.text}…`;
        t.classList.add("partial");
      }
      break;
    case "turn.start":
      onTurnStart(msg);
      break;
    case "turn.text": {
      const t = state.turns.get(msg.turn);
      if (!t) break;
      t.m.text += msg.delta;
      t.el.querySelector(".answer").textContent = t.m.text;
      scrollToBottom();
      break;
    }
    case "turn.done":
      onTurnDone(msg);
      break;
    case "turn.empty":
      onTurnEmpty(msg);
      break;
    case "turn.error": {
      const t = state.turns.get(msg.turn);
      if (t) {
        t.m.text = `Sorry – ${msg.message}`;
        t.el.classList.remove("streaming");
        fillAssistant(t.el, t.m);
        store.save();
      } else addSystem(msg.message, "error");
      setStatus("Listening…", "Ask again any time", "listening");
      break;
    }
    case "barge_in":
      onBargeIn(msg);
      break;
    case "barge_in.done": {
      const t = state.turns.get(msg.turn);
      if (t) {
        t.m.meta = `${t.m.meta ? `${t.m.meta} · ` : ""}generation stopped in ${fmtMs(msg.generation_cancel_ms)}`;
        fillAssistant(t.el, t.m);
        store.save();
      }
      break;
    }
    case "turn.cancelled": {
      const t = state.turns.get(msg.turn);
      if (player.turn === msg.turn) player.stopAll();
      if (t) {
        t.m.cancelled = true;
        const why = { superseded: "you asked something new", interrupted: "interrupted by you" }[msg.reason] || msg.reason;
        if (!(t.m.meta || "").includes(why)) t.m.meta = `${t.m.meta ? `${t.m.meta} · ` : ""}stopped – ${why}`;
        t.el.classList.remove("streaming", "speaking");
        fillAssistant(t.el, t.m);
        store.save();
      }
      break;
    }
    case "error":
      addSystem(`Server: ${msg.message}`, "error");
      break;
  }
}

function onSpeechEnd(msg) {
  const latency = Date.now() - msg.trigger_client_ts;
  ui.vadLat.textContent = fmtMs(latency);
  ui.eos.textContent = fmtMs(msg.detection_delay_ms);
  setPill(ui.pipeline, "Thinking", "warn");
  setStatus("Thinking…", "Working on your answer", "listening");
  state.speechEnds.set(msg.utterance_id, msg);

  const startMs = msg.boundary_ms - msg.duration_ms;
  const from = Math.floor((startMs - CONFIG.preRollMs) / CHUNK_MS);
  const to = Math.ceil((msg.boundary_ms + CONFIG.tailMs) / CHUNK_MS);
  const seg = extractSegment(from, to);

  const m = {
    id: `m${Date.now().toString(36)}`,
    role: "user",
    kind: "voice",
    utteranceId: msg.utterance_id,
    durationMs: msg.duration_ms,
    ts: Date.now(),
    wave: seg?.wave,
    text: "",
    meta: `${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })} · end detected after ${Math.round(msg.detection_delay_ms)} ms silence · pipeline ${fmtMs(latency)}${msg.forced ? " · split (max length)" : ""}`,
  };
  if (seg) state.audioUrls.set(m.id, seg.url);

  store.addMessage(m);
  if (state.liveMsg) {
    state.liveMsg.replaceWith(renderMessage(m));
    state.liveMsg = null;
  } else {
    ui.thread.appendChild(renderMessage(m));
  }
  ui.chatTitle.textContent = store.current().title;
  renderChatList();
  scrollToBottom();
}

function findUserMessage(utteranceId) {
  const m = store.current().messages.findLast?.((x) => x.role === "user" && x.utteranceId === utteranceId);
  const el = m && ui.thread.querySelector(`.msg[data-id="${m.id}"]`);
  return { m, el };
}

function onTurnStart(msg) {
  // Show what speech recognition heard on the user's voice bubble.
  const u = findUserMessage(msg.utterance_id);
  if (u.m) {
    u.m.text = msg.question;
    if (u.el) {
      const t = u.el.querySelector(".msg-text");
      t.textContent = msg.question;
      t.classList.remove("partial");
    }
  }
  const m = {
    id: `a${msg.turn}-${Date.now().toString(36)}`,
    role: "assistant",
    ts: Date.now(),
    text: "",
    changed: (msg.changes_since_last || []).join(" · "),
    meta: "",
  };
  store.addMessage(m);
  const el = renderMessage(m);
  el.classList.add("streaming");
  ui.welcome.hidden = true;
  ui.thread.appendChild(el);
  state.turns.set(msg.turn, { m, el, utt: msg.utterance_id, image: msg.image_attached, speculative: msg.speculative });
  player.begin(msg.turn, msg.sample_rate);
  ui.asStatus.textContent = "answering";
  renderChatList();
  scrollToBottom();
}

function onVoice(buf) {
  const dv = new DataView(buf);
  if (buf.byteLength <= HEADER_BYTES || dv.getUint8(0) !== KIND_VOICE) return;
  const turnId = dv.getUint32(1, true);
  const arrived = Date.now();
  const barged = state.barges.get(turnId);
  if (barged) { barged.stale++; return; } // audio of an interrupted answer: never played
  const first = player.push(turnId, buf.slice(HEADER_BYTES), arrived);
  const t = state.turns.get(turnId);
  if (!t || !first) return;
  // TTFAB: the browser's own clock for both ends – the capture time of the audio chunk that
  // confirmed the end of the question, and the arrival of the first answer audio byte.
  const end = state.speechEnds.get(t.utt);
  if (end) {
    t.ttfab = arrived - end.trigger_client_ts;
    t.audible = first.audibleAt - end.trigger_client_ts;
    t.fromSpeech = t.ttfab + end.detection_delay_ms;
    ui.ttfab.textContent = fmtMs(t.ttfab);
    ui.audible.textContent = fmtMs(t.audible);
  }
  t.outputLatency = first.outputLatencyMs;
  t.el.classList.add("speaking");
  setPill(ui.pipeline, "Speaking", "ok");
  setStatus("Speaking…", "You can ask the next question when I'm done", "speaking");
}

function onTurnDone(msg) {
  const t = state.turns.get(msg.turn);
  if (!t) return;
  t.el.classList.remove("streaming");
  if (msg.answer && !t.m.text) t.m.text = msg.answer;
  const parts = [new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })];
  if (t.ttfab != null) parts.push(`first audio ${fmtMs(t.ttfab)}`, `heard ${fmtMs(t.audible)}`);
  if (t.image) parts.push("used camera image");
  t.m.meta = parts.join(" · ");
  if (player.turn === msg.turn) {
    const url = player.wav();
    if (url) state.audioUrls.set(t.m.id, url);
  }
  fillAssistant(t.el, t.m);
  store.save();
  if (t.ttfab != null) {
    send({
      type: "turn.client",
      turn: msg.turn,
      ttfab_ms: t.ttfab,
      first_audible_ms: t.audible,
      ttfab_from_speech_ms: t.fromSpeech,
      output_latency_ms: t.outputLatency,
    });
  }
  if (!player.sources.size) onPlaybackIdle(msg.turn);
}

// Phase 4 – barge-in: the server heard you speak while I was answering.
// Stop the sound at once (before anything else) and measure how fast that was.
function onBargeIn(msg) {
  const wasPlaying = player.turn === msg.turn && player.sources.size > 0;
  player.interrupt();
  const stoppedAt = Date.now();
  state.barges.set(msg.turn, { stale: 0 });
  // Confirmed speech (capture time of the audio chunk that confirmed it) → sound stopped.
  const stopMs = msg.trigger_client_ts ? stoppedAt - msg.trigger_client_ts : null;
  const outMs = (player.ctx?.outputLatency || player.ctx?.baseLatency || 0) * 1000;
  if (stopMs != null) ui.bargein.textContent = fmtMs(stopMs);
  const t = state.turns.get(msg.turn);
  if (t) {
    t.el.classList.remove("streaming", "speaking");
    t.el.classList.add("cancelled");
    t.m.cancelled = true;
    t.m.meta = `${t.m.meta ? `${t.m.meta} · ` : ""}stopped – interrupted by you${stopMs != null ? ` in ${fmtMs(stopMs)}` : ""}`;
    fillAssistant(t.el, t.m);
    store.save();
  }
  setPill(ui.pipeline, "You're speaking", "speech");
  setStatus("Go ahead…", wasPlaying ? "I stopped talking – I'm listening" : "I stopped – I'm listening", "speaking");
  // Report after a moment, so late (ignored) chunks of the old answer are counted too.
  setTimeout(() => send({
    type: "barge_in.client",
    turn: msg.turn,
    stop_ms: stopMs,
    audible_stop_ms: stopMs != null ? stopMs + outMs : null,
    stale_chunks_ignored: state.barges.get(msg.turn)?.stale ?? 0,
    was_playing: wasPlaying,
  }), 800);
}

function onPlaybackIdle(turnId) {
  const t = state.turns.get(turnId);
  t?.el.classList.remove("speaking");
  ui.asStatus.textContent = "idle";
  if (state.running && wsOpen()) {
    setPill(ui.pipeline, "Listening", "ok");
    setStatus("Listening…", "Ask anything about what you show me", "listening");
  }
}
player.onIdle = onPlaybackIdle;

function onTurnEmpty(msg) {
  const u = findUserMessage(msg.utterance_id);
  if (u.m) {
    u.m.text = msg.reason === "echo" ? "(ignored – that was my own voice from the speakers)" : "(no words recognised)";
    if (u.el) u.el.querySelector(".msg-text").textContent = u.m.text;
    store.save();
  }
  setPill(ui.pipeline, "Listening", "ok");
  setStatus("Listening…", "I couldn't make out any words – try again", "listening");
}

function renderStats(s) {
  const a = s.audio, v = s.video, t = s.timings || {};
  ui.aSecs.textContent = `${a.seconds_received} s`;
  ui.aSpeech.textContent = `${a.speech_seconds} s`;
  ui.aSegs.textContent = a.segments;
  ui.aDrop.textContent = a.chunks_dropped;
  ui.aQueue.textContent = a.queue_depth;
  ui.aInfer.textContent = fmtPair(t.vad_infer_ms);
  ui.fDropped.textContent = v.dropped;
  ui.fRes.textContent = v.resolution || "–";
  ui.fDecode.textContent = fmtPair(t.frame_decode_ms);
  if (v.seconds_since_last_frame != null && v.seconds_since_last_frame > 3 && state.stream?.getVideoTracks().length) {
    ui.visStatus.textContent = `no frame for ${v.seconds_since_last_frame.toFixed(0)} s`;
  }
  const vi = s.vision;
  if (vi) {
    ui.fAnalyzed.textContent = vi.analyzed;
    ui.fKeyframes.textContent = vi.keyframes;
    const sk = vi.skipped || {};
    ui.fFiltered.textContent = `${(sk.redundant || 0) + (sk.verified || 0) + (sk.reverted || 0)} / ${(sk.motion || 0) + (sk.settling || 0)} / ${sk.dark || 0}`;
    ui.fAnalyze.textContent = fmtPair(t.frame_analyze_ms);
    ui.fVlm.textContent = vi.model ? `${vi.vlm_calls} (${vi.vlm_failures})` : "off – no API key";
    ui.fVlmMs.textContent = t.vlm_describe_ms ? fmtMs(t.vlm_describe_ms.p50) : "–";
    ui.fTokens.textContent = vi.raw_image_tokens ? `${vi.raw_image_tokens.toLocaleString()} → ${vi.vlm_image_tokens.toLocaleString()}` : "–";
    if (vi.filter_rate != null) {
      const pct = vi.filter_rate * 100;
      ui.filterFill.style.width = `${pct}%`;
      ui.filterLabel.textContent = `${pct.toFixed(1)} % of frames filtered · ${vi.keyframes} keyframes / ${vi.analyzed}`;
    }
  }
  const as = s.assistant;
  if (as) {
    ui.asCount.textContent = as.answered;
    ui.asTtfab.textContent = fmtPair(t.ttfab_ms);
    ui.asAudible.textContent = fmtPair(t.first_audible_ms);
    ui.asLlm.textContent = t.turn_llm_first_token_ms ? fmtMs(t.turn_llm_first_token_ms.p50) : "–";
    ui.asSpec.textContent = `${as.speculative_used} / ${as.speculative_discarded}`;
    ui.asBarge.textContent = as.barge_ins ?? 0;
    ui.asBargeMs.textContent = fmtPair(t.barge_in_stop_ms);
    ui.asCancelMs.textContent = t.barge_in_generation_cancel_ms ? fmtMs(t.barge_in_generation_cancel_ms.p50) : "–";
    ui.asAsr.textContent = as.asr ? "on (local)" : "off";
    ui.asModel.textContent = as.llm ? as.llm.replace("gemini:", "") : "off – no API key";
    ui.asVoice.textContent = as.tts ? as.tts.replace("piper:", "") : "off";
  }
  if (state.sceneTs) ui.sceneAge.textContent = `updated ${Math.round((Date.now() - state.sceneTs) / 1000)} s ago`;
}

// ================================================================== vision UI
function addKeyframeThumb(kf) {
  const el = document.createElement("div");
  el.className = "kf";
  el.dataset.id = kf.id;
  el.dataset.status = kf.status;
  el.title = `Keyframe #${kf.id} – ${kf.reason} (pixel change ${kf.pixel_change}, colour change ${kf.hist_change})`;
  el.innerHTML = `<img alt="" /><span></span>`;
  el.querySelector("img").src = kf.thumb;
  el.querySelector("span").textContent = `#${kf.id} ${kf.reason.replace("_", " ")}`;
  ui.kfStrip.prepend(el);
  while (ui.kfStrip.children.length > 6) ui.kfStrip.lastChild.remove();
  ui.showContext.disabled = false;
}

function markKeyframe(id, status) {
  const el = ui.kfStrip.querySelector(`.kf[data-id="${id}"]`);
  if (el) el.dataset.status = status;
}

function onScene(msg) {
  const kf = msg.keyframe, d = kf.description;
  markKeyframe(kf.id, "described");
  state.sceneTs = Date.now();
  ui.sceneAge.textContent = `updated just now · ${fmtMs(kf.vlm_ms)}`;
  ui.sceneSummary.classList.remove("muted");
  ui.sceneSummary.textContent = d.summary;
  ui.sceneObjects.replaceChildren(...d.objects.map((o) => {
    const c = document.createElement("span");
    c.className = `chip-obj${o === d.main_object ? " main" : ""}`;
    c.textContent = o;
    return c;
  }));
  if (!ui.contextBox.hidden) ui.contextBox.textContent = msg.context;
  // One scene card when the session starts ("this is what I see"). Later changes only
  // update the panel; they are reported in the chat with the next answer instead
  // ("Changed since your last question: …"), so nothing appears until you ask.
  if (state.sceneCardShown || !(msg.changes || []).length) return;
  state.sceneCardShown = true;
  const m = {
    id: `v${kf.id}-${Date.now().toString(36)}`,
    role: "vision",
    ts: Date.now(),
    text: d.main_object ? `Sees: ${d.main_object} — ${d.summary}` : `Sees: ${d.summary}`,
    meta: (msg.changes || []).join(" · "),
    thumb: kf.thumb,
  };
  store.addMessage(m);
  ui.welcome.hidden = true;
  ui.thread.appendChild(renderMessage(m));
  renderChatList();
  scrollToBottom();
}

function resetVisionPanel() {
  ui.kfStrip.replaceChildren();
  ui.sceneObjects.replaceChildren();
  ui.sceneSummary.textContent = "Nothing yet – press Start.";
  ui.sceneSummary.classList.add("muted");
  ui.sceneAge.textContent = "";
  ui.contextBox.hidden = true;
  ui.showContext.disabled = true;
  state.sceneTs = 0;
}

function renderClientCounters() {
  const c = state.counters;
  ui.fCaptured.textContent = c.framesCaptured;
  ui.fSent.textContent = c.framesSent;
  ui.fSkipped.textContent = c.framesSkipped;
}

// ================================================================== start / stop
async function start() {
  ui.startBtn.disabled = true;
  resetVisionPanel();
  player.init(); // created inside the click, so the browser allows sound
  state.sceneCardShown = false;
  ui.startLabel.textContent = "Starting…";
  setStatus("Starting camera and microphone…", "Allow access if your browser asks");
  try {
    state.stream = await openMedia();
    state.running = true;
    connect();
    await startAudio(state.stream);
    startVideo(state.stream);
    state.timers.push(
      setInterval(() => send({ type: "ping", client_ts: Date.now() }), CONFIG.pingIntervalMs),
      setInterval(() => send({ type: "client_stats", stats: state.counters }), CONFIG.clientStatsIntervalMs),
      setInterval(renderClientCounters, 250),
    );
    ui.startBtn.classList.add("on");
    ui.startLabel.textContent = "Stop";
    ui.startBtn.title = "Turn off camera and microphone";
  } catch (err) {
    console.error(err);
    const hint = err.name === "NotAllowedError"
      ? "Permission denied – click the camera icon in the address bar and allow camera & microphone."
      : `Could not start: ${err.message || err}`;
    addSystem(hint, "error");
    await stop();
    setStatus("Couldn't start", hint);
  } finally {
    ui.startBtn.disabled = false;
  }
}

async function stop() {
  state.running = false;
  state.timers.forEach(clearInterval);
  state.timers = [];
  clearInterval(state.videoTimer);
  state.videoTimer = null;
  state.videoFps = 0;
  clearTimeout(state.reconnectTimer);
  if (wsOpen()) send({ type: "stop" });
  state.ws?.close();
  state.ws = null;
  state.workletNode?.port.close();
  await state.audioCtx?.close().catch(() => {});
  state.stream?.getTracks().forEach((t) => t.stop());
  state.stream = state.audioCtx = state.workletNode = null;
  if (state.liveMsg) { state.liveMsg.remove(); state.liveMsg = null; }
  await player.close();
  for (const t of state.turns.values()) t.el.classList.remove("streaming", "speaking");
  state.turns.clear();
  state.barges.clear();
  ui.asStatus.textContent = "idle";
  ui.video.srcObject = null;
  ui.videoEmpty.hidden = false;
  ui.liveBadge.hidden = true;
  ui.cam.textContent = "camera off";
  ui.cam.dataset.state = "off";
  ui.mic.textContent = "off";
  setPill(ui.ws, "Not started", "off");
  setPill(ui.pipeline, "Idle", "off");
  ui.vadDot.classList.remove("on");
  ui.vadMeter.style.width = "0";
  ui.bars.forEach((b) => (b.style.height = "4px"));
  ui.recDot.style.transform = "";
  ui.visStatus.textContent = "idle";
  ui.fFps.textContent = "–";
  ui.startBtn.classList.remove("on");
  ui.startLabel.textContent = "Start";
  ui.startBtn.title = "Start camera and microphone";
  setStatus("Press Start to begin", "Camera and microphone stay off until you press Start");
}

// ================================================================== wire up
ui.startBtn.addEventListener("click", () => (state.running ? stop() : start()));
ui.newChat.addEventListener("click", newChat);
ui.showContext.addEventListener("click", () => {
  if (!ui.contextBox.hidden) { ui.contextBox.hidden = true; return; }
  send({ type: "vision.context" });
});
ui.togglePanel.addEventListener("click", () => ui.app.classList.toggle("panel-hidden"));
ui.toggleSidebar.addEventListener("click", () => ui.app.classList.toggle("sidebar-open"));
window.addEventListener("beforeunload", () => { if (wsOpen()) send({ type: "stop" }); });
if (window.matchMedia("(max-width: 1100px)").matches) ui.app.classList.add("panel-hidden");

store.load();
// Opened by the launcher (run.py adds ?new=1): begin a fresh chat for this run.
// The flag is removed from the address bar so a page reload does not create another chat.
// Camera and microphone are NOT started here – only when the user presses Start.
const params = new URLSearchParams(location.search);
if (params.has("new")) {
  if (store.current()?.messages.length) store.create();
  history.replaceState(null, "", location.pathname);
}
renderChatList();
renderThread();
connectPresence();
