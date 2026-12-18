// tinyllm.js: the same 230K-parameter Llama model, running in the browser.
// A line-by-line port of tinyllm/runtime.py (NumPy) and tinyllm/dsl.py.
(function () {
  const BOS = 1, EOS = 2;

  function b64ToFloat32(b64) {
    const bin = atob(b64);
    const buf = new ArrayBuffer(bin.length);
    const u8 = new Uint8Array(buf);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return new Float32Array(buf);
  }

  class TinyLM {
    constructor(pack) {
      const cfg = pack.config;
      this.cfg = cfg;
      this.dim = cfg.dim; this.L = cfg.n_layers; this.H = cfg.n_heads; this.KV = cfg.n_kv_heads;
      this.hd = this.dim / this.H;
      const all = b64ToFloat32(pack.b64);
      this.W = {};
      let n = 0;
      for (const t of pack.tensors) {
        const size = t.shape.reduce((a, b) => a * b, 1);
        this.W[t.name] = { data: all.subarray(t.offset, t.offset + size), shape: t.shape };
        n += size;
      }
      this.nParams = n;
      this.chars = cfg.tokenizer.chars;
      this.stoi = {};
      [...this.chars].forEach((c, i) => (this.stoi[c] = i + 3));
      const half = this.hd / 2;
      this.cos = []; this.sin = [];
      for (let p = 0; p < cfg.max_seq_len; p++) {
        const c = new Float32Array(half), s = new Float32Array(half);
        for (let j = 0; j < half; j++) {
          const f = p / Math.pow(10000, (2 * j) / this.hd);
          c[j] = Math.cos(f); s[j] = Math.sin(f);
        }
        this.cos.push(c); this.sin.push(s);
      }
    }
    encode(s) { return [...s].map((c) => this.stoi[c] ?? this.stoi[" "]); }
    decode(ids) { const ch = [...this.chars]; return ids.map((i) => ch[i - 3] ?? "").join(""); }

    matvec(name, x) {
      const { data, shape } = this.W[name];
      const [o, n] = shape, y = new Float32Array(o);
      for (let r = 0; r < o; r++) {
        let s = 0; const off = r * n;
        for (let k = 0; k < n; k++) s += data[off + k] * x[k];
        y[r] = s;
      }
      return y;
    }
    rmsnorm(x, name) {
      const w = this.W[name].data; let ss = 0;
      for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
      const inv = 1 / Math.sqrt(ss / x.length + 1e-5);
      const y = new Float32Array(x.length);
      for (let i = 0; i < x.length; i++) y[i] = x[i] * inv * w[i];
      return y;
    }
    rope(v, heads, pos) {
      const c = this.cos[pos], s = this.sin[pos], hd = this.hd;
      for (let h = 0; h < heads; h++)
        for (let j = 0; j < hd / 2; j++) {
          const a = v[h * hd + 2 * j], b = v[h * hd + 2 * j + 1];
          v[h * hd + 2 * j] = a * c[j] - b * s[j];
          v[h * hd + 2 * j + 1] = a * s[j] + b * c[j];
        }
    }
    step(token, pos, cache) {
      const D = this.dim, hd = this.hd, rep = this.H / this.KV;
      const emb = this.W["tok_embeddings.weight"].data;
      let x = emb.slice(token * D, token * D + D);
      for (let l = 0; l < this.L; l++) {
        const p = `layers.${l}.`;
        const h = this.rmsnorm(x, p + "attention_norm.weight");
        const q = this.matvec(p + "attention.wq.weight", h);
        const k = this.matvec(p + "attention.wk.weight", h);
        const v = this.matvec(p + "attention.wv.weight", h);
        this.rope(q, this.H, pos); this.rope(k, this.KV, pos);
        cache[l].k.push(k); cache[l].v.push(v);
        const T = cache[l].k.length, o = new Float32Array(D);
        for (let hh = 0; hh < this.H; hh++) {
          const kvh = Math.floor(hh / rep), att = new Float32Array(T);
          let mx = -Infinity;
          for (let t = 0; t < T; t++) {
            let s = 0; const kk = cache[l].k[t];
            for (let d = 0; d < hd; d++) s += q[hh * hd + d] * kk[kvh * hd + d];
            att[t] = s / Math.sqrt(hd); if (att[t] > mx) mx = att[t];
          }
          let sum = 0;
          for (let t = 0; t < T; t++) { att[t] = Math.exp(att[t] - mx); sum += att[t]; }
          for (let t = 0; t < T; t++) {
            const a = att[t] / sum, vv = cache[l].v[t];
            for (let d = 0; d < hd; d++) o[hh * hd + d] += a * vv[kvh * hd + d];
          }
        }
        const ao = this.matvec(p + "attention.wo.weight", o);
        for (let i = 0; i < D; i++) x[i] += ao[i];
        const h2 = this.rmsnorm(x, p + "ffn_norm.weight");
        const a1 = this.matvec(p + "feed_forward.w1.weight", h2);
        const a3 = this.matvec(p + "feed_forward.w3.weight", h2);
        for (let i = 0; i < a1.length; i++) a1[i] = (a1[i] / (1 + Math.exp(-a1[i]))) * a3[i];
        const f = this.matvec(p + "feed_forward.w2.weight", a1);
        for (let i = 0; i < D; i++) x[i] += f[i];
      }
      x = this.rmsnorm(x, "norm.weight");
      return this.matvec("tok_embeddings.weight", x);
    }
    probs(prompt) {  // probabilities of the first answer character (maze: sample a direction)
      const ids = [BOS, ...this.encode(prompt)];
      const cache = Array.from({ length: this.L }, () => ({ k: [], v: [] }));
      let logits;
      ids.forEach((t, p) => (logits = this.step(t, p, cache)));
      let mx = -Infinity; for (const v of logits) if (v > mx) mx = v;
      const out = {}; let sum = 0;
      logits.forEach((v, i) => { const e = Math.exp(v - mx); sum += e; const ch = this.decode([i]); if (ch) out[ch] = (out[ch] || 0) + e; });
      for (const k in out) out[k] /= sum;
      return out;
    }
    complete(prompt, maxNew = 120) {
      const ids = [BOS, ...this.encode(prompt)];
      const cache = Array.from({ length: this.L }, () => ({ k: [], v: [] }));
      let logits;
      ids.forEach((t, p) => (logits = this.step(t, p, cache)));
      const out = []; let pos = ids.length;
      for (let i = 0; i < maxNew; i++) {
        let best = 0;
        for (let j = 1; j < logits.length; j++) if (logits[j] > logits[best]) best = j;
        if (best === EOS || pos >= this.cfg.max_seq_len - 1) break;
        out.push(best); logits = this.step(best, pos, cache); pos++;
      }
      return this.decode(out);
    }
  }

  // ---------------------------------------------------------------- DSL (port of tinyllm/dsl.py)
  const NUM = "-?\\d+(?:\\.\\d+)?";
  const STEP = new RegExp(
    `^(?:(takeoff) (${NUM})|(land)|(hover) (${NUM})|(forward|back|left|right|up|down) (${NUM})` +
    `|(goto) (${NUM}) (${NUM})|(rect) (${NUM}) (${NUM})(?: x(\\d+))?|(square|triangle|circle) (${NUM})(?: x(\\d+))?)$`);

  // safety limits, the same as LIMITS in tinyllm/dsl.py
  const LIMITS = { size: [0.2, 50], alt: [0.3, 30], move: [0.1, 50], hover: [0, 30], goto: 50 };
  class LimitError extends Error {}

  function checkLimits(acts) {
    const inR = (v, [lo, hi]) => v >= lo && v <= hi;
    for (const a of acts) {
      if (a.type === "takeoff" && !inR(a.z, LIMITS.alt)) throw new LimitError(`altitude ${a.z} m is outside 0.3 to 30 m`);
      if (a.type === "hover" && !inR(a.seconds, LIMITS.hover)) throw new LimitError("hover longer than 30 s");
      if (a.type === "move" && !inR(a.dist, LIMITS.move)) throw new LimitError(`move of ${a.dist} m is outside 0.1 to 50 m`);
      if (a.type === "goto" && Math.max(Math.abs(a.x), Math.abs(a.y)) > LIMITS.goto) throw new LimitError("go-to point farther than 50 m");
      if (a.type === "shape") for (const k of ["size", "radius", "w", "h"]) if (k in a && !inR(a[k], LIMITS.size)) throw new LimitError(`${k} ${a[k]} m is outside 0.2 to 50 m`);
    }
  }

  function parseDSL(text) {
    const acts = [];
    if (text.trim() === "reject") return [{ type: "reject" }];
    for (const raw of text.trim().split(";")) {
      if (raw.trim() === "stay") { acts.push({ type: "stay" }); continue; }
      const m = raw.trim().match(STEP);
      if (!m) throw new Error(`bad step: "${raw.trim()}"`);
      if (m[1]) acts.push({ type: "takeoff", z: +m[2] });
      else if (m[3]) acts.push({ type: "land" });
      else if (m[4]) acts.push({ type: "hover", seconds: +m[5] });
      else if (m[6]) acts.push({ type: "move", dir: m[6], dist: +m[7] });
      else if (m[8]) acts.push({ type: "goto", x: +m[9], y: +m[10] });
      else if (m[11]) acts.push({ type: "shape", name: "rect", w: +m[12], h: +m[13], repeat: +(m[14] || 1) });
      else acts.push({ type: "shape", name: m[15], [m[15] === "circle" ? "radius" : "size"]: +m[16], repeat: +(m[17] || 1) });
    }
    checkLimits(acts);
    return acts;
  }

  function toWaypoints(actions, defaultAlt = 1.0) {
    let x = 0, y = 0, z = defaultAlt;
    const wps = [[0, 0, 0]];
    if (!actions.length || actions[0].type !== "takeoff") actions = [{ type: "takeoff", z: defaultAlt }, ...actions];
    const go = (nx, ny, nz) => { wps.push([nx, ny, nz]); x = nx; y = ny; z = nz; };
    for (const a of actions) {
      if (a.type === "takeoff") go(x, y, a.z);
      else if (a.type === "land") go(x, y, 0);
      else if (a.type === "goto") go(a.x, a.y, z);
      else if (a.type === "move") {
        const d = a.dist, m = { forward: [d, 0, 0], back: [-d, 0, 0], left: [0, d, 0], right: [0, -d, 0], up: [0, 0, d], down: [0, 0, -d] }[a.dir];
        go(x + m[0], y + m[1], Math.max(0.3, z + m[2]));
      } else if (a.type === "shape") {
        for (let r = 0; r < a.repeat; r++) {
          const sx = x, sy = y;
          let pts;
          if (a.name === "square") pts = [[a.size, 0], [a.size, a.size], [0, a.size], [0, 0]];
          else if (a.name === "rect") pts = [[a.w, 0], [a.w, a.h], [0, a.h], [0, 0]];
          else if (a.name === "triangle") pts = [[a.size, 0], [a.size / 2, a.size * Math.sqrt(3) / 2], [0, 0]];
          else {
            const R = a.radius, n = Math.max(12, Math.floor(2 * Math.PI * R / 0.4)); pts = [];
            for (let k = 1; k <= n; k++) pts.push([R * Math.sin(2 * Math.PI * k / n), R - R * Math.cos(2 * Math.PI * k / n)]);
          }
          for (const [px, py] of pts) go(sx + px, sy + py, z);
        }
      }
    }
    return wps;
  }

  window.TinyLMLib = { TinyLM, parseDSL, toWaypoints };
})();
